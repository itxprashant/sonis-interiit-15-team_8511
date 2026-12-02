"""The final tagger at run time (schema v7, variants A / B), promoted from ``tagger/experiments/final_v7/train.py``: the same
layers and the same decode (``tagger/experiments/final_v7/tests/test_runtime.py`` checks both give the same output).

    tg = V7Tagger("runs/C3/ckpt_8000.pt")          # or tagger.load(path); meta.json + tokenizer files beside the checkpoint
    tg.decode(words_list, pairs)                  # -> per reply dict(labels, attrs, attr_p, conf): the tag seam (tagger/__init__.py)
    tg.tag([["kal", "₹500", "do"]], ["hi-en"])   # -> [["HI", "B-MONEY.hi", "HI"]]: the labels alone

Model: MuRIL + level-1 CRF (A: 18 labels with the reading language; B: 9 labels + a language head) + a leaf head per family +
the context subheads of ``shared/tags_v7.py``. Labels out are v16 strings (``HI/EN/TA`` plain, ``B-/I-<leaf>.<lang>``) as
``labels_tagger.json`` holds them; ``attrs`` is a span's non-default context value when its probability is >= tau, ``attr_p``
that probability (also below tau). Replies longer than MAX_WORDS words are cut at a sentence end after the half.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from shared import tags_v7 as T
from tagger.crf import CRF
from tagger.muril import MAX_LEN

MAX_WORDS = 60
CTX_W = 3
REL = T.REL_LANGS                                    # ["native", "en"]
NEG = float("-inf")


def label_set(variant):
    if variant == "A":
        return [f"O.{l}" for l in REL] + [f"{b}-{p}.{l}" for p in T.PARENTS for b in "BI" for l in REL]
    return ["O"] + [f"{b}-{p}" for p in T.PARENTS for b in "BI"]


def label_info(lab):
    """CRF label -> (bio, family, rel or None)"""
    if lab.startswith("O"):
        return "O", None, (lab.split(".", 1)[1] if "." in lab else None)
    bio, rest = lab.split("-", 1)
    fam, _, rel = rest.partition(".")
    return bio, fam, (rel or None)


def mlp(h4, n):
    return nn.Sequential(nn.Linear(h4, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n))


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A dropout(x): W frozen, A and B trained (B starts at zero, so a new adapter is the base model)"""
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.1):
        super().__init__()
        self.base, self.scale = base, alpha / r
        for p in self.base.parameters(): p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        self.drop = nn.Dropout(dropout)
        self._eval_cache = None

    def forward(self, x):
        if self.training or not x.is_cuda:
            return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scale
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        key = (self.lora_A._version, self.lora_B._version, dt, x.device)
        if self._eval_cache is None or self._eval_cache[0] != key:
            at = (self.lora_A.detach().to(dt) * self.scale).t().contiguous()
            bt = self.lora_B.detach().to(dt).t().contiguous()
            self._eval_cache = (key, at, bt)
        _, at, bt = self._eval_cache
        xb = x if x.dtype == dt else x.to(dt)
        return self.base(x) + ((xb @ at) @ bt)


def add_lora(enc: nn.Module, r: int, alpha: float, targets=("query", "key", "value", "dense")) -> int:
    """freeze the encoder and wrap every nn.Linear whose name ends in one of `targets` with a LoRA adapter; -> number wrapped"""
    for p in enc.parameters(): p.requires_grad_(False)
    hits = [(n, m) for n, m in enc.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in targets
            and not n.startswith("pooler")]                         # the pooler is unused by the tagger
    for n, m in hits:
        parent = enc.get_submodule(n.rsplit(".", 1)[0]) if "." in n else enc
        setattr(parent, n.split(".")[-1], LoRALinear(m, r, alpha))
    return len(hits)


def _cuda_amp_dtype():
    return torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16


class Net(nn.Module):
    """the trainer's layer names, so its ckpt_<step>.pt loads strictly"""
    def __init__(self, enc, variant, n_labels):
        super().__init__()
        H = enc.config.hidden_size
        self.enc, self.variant = enc, variant
        self.head, self.crf = nn.Linear(H, n_labels), CRF(n_labels)
        self.leaf = nn.ModuleDict({p: mlp(4 * H, len(T.FAMILY_LEAVES[p])) for p in T.PARENTS if len(T.FAMILY_LEAVES[p]) > 1})
        self.sub = nn.ModuleDict({l: mlp(4 * H, len(T.SUBHEADS[l][1])) for l in T.SUBHEADS})
        if variant == "B":
            self.lang_plain, self.lang_span = nn.Linear(H, 2), nn.Linear(4 * H, 2)
        self._cg_enabled = False
        self._cg_graphs: dict[int, tuple] | None = None

    def _capture_cudagraphs(self, buckets=(64, 128, 256)):
        max_pos = getattr(getattr(self.enc, "config", None), "max_position_embeddings", 512) or 512
        valid = tuple(b for b in buckets if b <= max_pos)
        if not valid:
            self._cg_graphs = {}
            return
        dev = next(self.enc.parameters()).device
        amp_dt = _cuda_amp_dtype()
        graphs = {}
        with torch.cuda.device(dev):
            pool = torch.cuda.graph_pool_handle()
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            for bL in valid:
                si = torch.zeros((1, bL), dtype=torch.long, device=dev)
                sm = torch.ones((1, bL), dtype=torch.long, device=dev)
                sm[:, -1] = 0
                with torch.cuda.stream(stream), torch.no_grad(), torch.autocast("cuda", dtype=amp_dt):
                    for _ in range(3):
                        _ = self.enc(input_ids=si, attention_mask=sm).last_hidden_state
                torch.cuda.current_stream(dev).wait_stream(stream)
                gc = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gc, pool=pool), torch.no_grad(), torch.autocast("cuda", dtype=amp_dt):
                    so = self.enc(input_ids=si, attention_mask=sm).last_hidden_state
                graphs[bL] = (gc, si, sm, so)
            torch.cuda.synchronize(dev)
        self._cg_graphs = graphs

    def word_states(self, input_ids, attention_mask, starts, wmask):
        if (not self.training and self._cg_enabled and input_ids.is_cuda
                and input_ids.size(0) == 1 and not torch.cuda.is_current_stream_capturing()):
            if self._cg_graphs is None:
                try:
                    self._capture_cudagraphs()
                except Exception:
                    self._cg_graphs = {}
            n = input_ids.size(1)
            bL = next((k for k in self._cg_graphs if k > n), None) if self._cg_graphs else None
            if bL is not None:
                gc, si, sm, so = self._cg_graphs[bL]
                with torch.cuda.device(input_ids.device):
                    si.zero_(); sm.zero_()
                    si[:, :n].copy_(input_ids); sm[:, :n].copy_(attention_mask)
                    gc.replay()
                h = so[:, :n]
                return h.gather(1, starts.unsqueeze(-1).expand(-1, -1, h.size(-1))) * wmask.unsqueeze(-1)
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return h.gather(1, starts.unsqueeze(-1).expand(-1, -1, h.size(-1))) * wmask.unsqueeze(-1)

    @staticmethod
    def span_vecs(g, spans):
        """spans [(b, i, j, n)] -> [S, 4H] = [x_i, x_{j-1}, mean(x_i..x_{j-1}), mean of up to 3 words each side outside the span]"""
        out = []
        for b, i, j, n in spans:
            x = g[b]
            ctx = [k for k in range(max(0, i - CTX_W), min(n, j + CTX_W)) if not (i <= k < j)]
            c = x[ctx].mean(0) if ctx else torch.zeros_like(x[0])
            out.append(torch.cat([x[i], x[j - 1], x[i:j].mean(0), c]))
        return torch.stack(out) if out else g.new_zeros((0, g.size(-1) * 4))


CHAR_MAX_LEN = 1024                                              # a character encoder (CANINE): 60 words are ~400 characters


def load_tokenizer(src, config_src=None):
    """the encoder's tokenizer for pre-split words (`src`: a run folder or the encoder; `config_src`: where the encoder's config is,
    for its model type): a byte-level BPE (RoBERTa family) needs add_prefix_space; a character encoder (CANINE) has no fast
    tokenizer and is aligned by characters in batchify"""
    from transformers import AutoConfig, AutoTokenizer
    csrc = config_src or src
    try: kind = getattr(AutoConfig.from_pretrained(csrc, local_files_only=Path(str(csrc)).is_dir()), "model_type", "")
    except (OSError, ValueError): kind = ""
    kw = {"local_files_only": True} if Path(str(src)).is_dir() else {}
    if kind == "canine": return AutoTokenizer.from_pretrained(src, **kw)
    if kind in ("roberta", "longformer", "bart"): return AutoTokenizer.from_pretrained(src, use_fast=True, add_prefix_space=True, **kw)
    return AutoTokenizer.from_pretrained(src, use_fast=True, **kw)


def _char_encode(tok, words):
    """CANINE: [CLS] + the characters of the words joined by spaces + [SEP]; a word's state is its first character's"""
    ids, starts = [tok.cls_token_id], []
    for k, w in enumerate(words):
        if k: ids.append(ord(" "))
        if len(ids) + len(w) + 1 > CHAR_MAX_LEN: break
        starts.append(len(ids)); ids.extend(ord(c) for c in w)
    return ids + [tok.sep_token_id], starts


def batchify(tok, token_lists, device, labels=None, lab_index=None):
    words = [t[:MAX_WORDS] for t in token_lists]
    if not getattr(tok, "is_fast", False):                       # a character encoder: no word_ids()
        enc_rows = [_char_encode(tok, w) for w in words]
        L = max(len(i) for i, _ in enc_rows)
        input_ids = torch.tensor([i + [tok.pad_token_id or 0] * (L - len(i)) for i, _ in enc_rows], dtype=torch.long)
        attn = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in enc_rows], dtype=torch.long)
        starts, nk = [st for _, st in enc_rows], [len(st) for _, st in enc_rows]
        enc = {"input_ids": input_ids, "attention_mask": attn}
    else:
        enc = tok(words, is_split_into_words=True, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        starts, nk = [], []
        for b in range(len(words)):
            first = {}
            for pos, w in enumerate(enc.word_ids(b)):
                if w is not None and w not in first: first[w] = pos
            n = (max(first) + 1) if first else 0
            st, prev = [], 0
            for w in range(n):
                prev = first.get(w, prev); st.append(prev)       # a word without subwords reuses the previous word's state
            starts.append(st); nk.append(n)
    W = max(max(nk), 1)
    out = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device),
               "starts": torch.tensor([s + [0] * (W - len(s)) for s in starts], dtype=torch.long).to(device),
               "wmask": torch.tensor([[1] * n + [0] * (W - n) for n in nk]).bool().to(device), "nk": nk}
    if labels is not None:                                       # training: the gold CRF label index per word
        out["y"] = torch.tensor([[lab_index[l] for l in lab[:n]] + [0] * (W - n) for lab, n in zip(labels, nk)], device=device, dtype=torch.long)
    return out


@torch.no_grad()
def predict(net, tok, word_lists, pairs, device, bs=64, need_conf: bool = True):
    """-> per reply dict(spans=[(i, j, leaf, value, p_value | None, rel)], rel=[relative lang per word], conf=[CRF marginal of
    the decoded label per word; 0.0 past the words the encoder saw]). Language: CRF label (A) or language head (B)."""
    variant = net.variant
    was = net.training; net.eval()                               # the trainer's dev decode runs mid-training
    labels = label_set(variant); info = [label_info(l) for l in labels]
    out = []
    for s0 in range(0, len(word_lists), bs):
        chunk, cpairs = word_lists[s0:s0 + bs], pairs[s0:s0 + bs]
        b = batchify(tok, chunk, device)
        amp_dt = _cuda_amp_dtype() if str(device).startswith("cuda") else torch.bfloat16
        with torch.autocast("cuda", dtype=amp_dt, enabled=str(device).startswith("cuda")):
            g = net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
        g = g.float(); em = net.head(g).float()
        m0 = b["wmask"].clone(); m0[:, 0] = True
        paths = net.crf.decode(em, m0)
        if need_conf:
            marg = net.crf.marginals(em, m0)
            T_ = marg.size(1)                                    # the decoded label's marginal per word, read in one copy
            pm = marg.gather(2, torch.tensor([p + [0] * (T_ - len(p)) for p in paths], device=marg.device).unsqueeze(-1)).squeeze(-1).tolist()
        else:
            pm = None
        res, jobs = [], []
        for bi, (p, n) in enumerate(zip(paths, b["nk"])):
            rel = [REL[0]] * len(chunk[bi]); spans = []
            conf = ([pm[bi][k] if k < n else 0.0 for k in range(len(chunk[bi]))] if pm is not None else None)
            for k in range(min(n, len(chunk[bi]))):
                bio, fam, r_ = info[p[k]]
                if bio == "O":
                    if r_: rel[k] = r_
                    continue
                if bio == "B" or not spans or spans[-1][1] != k or spans[-1][2] != fam or (r_ is not None and spans[-1][3] != r_):
                    spans.append([k, k + 1, fam, r_])
                else:
                    spans[-1][1] = k + 1
            res.append({"spans": [], "rel": rel, "conf": conf}); jobs += [(bi, tuple(sp)) for sp in spans]
        if variant == "B":
            pl = net.lang_plain(g).argmax(-1).tolist()
            for bi, r in enumerate(res):
                for k in range(b["nk"][bi]): r["rel"][k] = REL[pl[bi][k]]
        if jobs:
            V = net.span_vecs(g, [(bi, i, j, b["nk"][bi]) for bi, (i, j, _f, _r) in jobs])
            lang_sp = net.lang_span(V).argmax(-1).tolist() if variant == "B" else None
            rels = [REL[lang_sp[s]] if variant == "B" else r_ for s, (_bi, (_i, _j, _f, r_)) in enumerate(jobs)]
            ctx = [(chunk[bi][i:j], T.absolute(rels[s], cpairs[bi])) for s, (bi, (i, j, _f, _r)) in enumerate(jobs)]
            leaves, picks = span_heads(net, V, [fam for _bi, (_i, _j, fam, _r) in jobs], lambda s, leaf, ctx=ctx: T.allowed(leaf, *ctx[s]))
            picks = iter(picks)
            for s, (bi, (i, j, _fam, _r)) in enumerate(jobs):
                rel, leaf = rels[s], leaves[s]
                value, pv = "default", None
                if leaf in T.SUBHEADS:
                    k, p_ = next(picks)
                    value, pv = T.SUBHEADS[leaf][1][k], round(p_, 4)
                res[bi]["spans"].append((i, j, leaf, value, pv, rel))
                for k in range(i, j): res[bi]["rel"][k] = rel
        out += res
    net.train(was)
    return out


def span_heads(net, V, fams, legal):
    """the leaf head per span (families with one leaf: that leaf), then the value head of the leaves with values, over the legal
    values (``legal(s, leaf)``) -> (leaf per span, [(value index, its probability)] for the spans whose leaf has values, in order).
    Each head runs on one span's row at a time, as before 1 Dec (a batched matmul can round differently); the argmaxes reach the
    host in one copy per head kind, not one per span."""
    amax = [net.leaf[f](V[s:s + 1]).argmax() for s, f in enumerate(fams) if f in net.leaf]
    amax = iter(torch.stack(amax).tolist() if amax else [])
    leaves = [T.FAMILY_LEAVES[f][next(amax)] if f in net.leaf else T.FAMILY_LEAVES[f][0] for f in fams]
    picks = []
    for s, leaf in enumerate(leaves):
        if leaf in T.SUBHEADS:
            ok = legal(s, leaf)
            lg = net.sub[leaf](V[s:s + 1]).float()[0]
            mask = torch.tensor([v in ok for v in T.SUBHEADS[leaf][1]], device=lg.device)
            pr = F.softmax(lg.masked_fill(~mask, NEG), -1)
            k = pr.argmax().view(1); picks.append(torch.cat([k.to(pr.dtype), pr.gather(0, k)]))
    return leaves, [(int(k), p) for k, p in (torch.stack(picks).tolist() if picks else [])]


def _window_spans(words: list[str], tok) -> list[tuple[int, int]]:
    """Split into windows <= MAX_WORDS and (for WordPiece/BPE tokenizers) <= MAX_LEN - 2 subwords, preferring sentence ends."""
    n = len(words)
    if n == 0:
        return [(0, 0)]
    is_fast = getattr(tok, "is_fast", False) and hasattr(tok, "tokenize")
    if n <= MAX_WORDS and (not is_fast or sum(len(w) for w in words) <= MAX_LEN - 4):
        return [(0, n)]
    sub_lens = [max(len(tok.tokenize(w)), 1) for w in words] if is_fast else None
    budget = MAX_LEN - 2
    spans: list[tuple[int, int]] = []
    s = 0
    while s < n:
        e = min(n, s + MAX_WORDS)
        if sub_lens is not None:
            used = 0
            for k in range(s, e):
                if k > s and used + sub_lens[k] > budget:
                    e = k
                    break
                used += sub_lens[k]
        if e < n:
            half = s + max(1, (e - s) // 2)
            e = max((i + 1 for i in range(half, e) if re.search(r"[.!?।]$", words[i])), default=e)
        spans.append((s, e))
        s = e
    return spans


def predict_long(net, tok, word_lists, pairs, device, need_conf: bool = True):
    """replies longer than MAX_WORDS (or MAX_LEN subwords) are cut at the last sentence end after the half and decoded in pieces"""
    jobs = [(r, s, e) for r, words in enumerate(word_lists) for s, e in _window_spans(words, tok)]
    got = predict(net, tok, [word_lists[r][s:e] for r, s, e in jobs], [pairs[r] for r, _, _ in jobs], device, need_conf=need_conf)
    out = [{"spans": [], "rel": [REL[0]] * len(w), "conf": ([1.0] * len(w) if need_conf else None)} for w in word_lists]
    for (r, s, e), p in zip(jobs, got):
        out[r]["rel"][s:e] = p["rel"]
        if need_conf and p["conf"] is not None:
            out[r]["conf"][s:e] = p["conf"]
        out[r]["spans"].extend((i + s, j + s, leaf, v, pv, rel) for i, j, leaf, v, pv, rel in p["spans"])
    return out


def to_labels(p, n, pair, tau=0.5, tau_map=None):
    """one reply's prediction -> (v16 labels, attrs, attr_p) as labels_tagger.json holds them"""
    tau_map = tau_map or {}
    labs = [T.absolute(p["rel"][k], pair).upper() for k in range(n)]
    av, ap_ = [None] * n, [None] * n
    for i, j, leaf, v, pv, rel in sorted(p["spans"]):
        for k in range(i, j):
            labs[k] = f"{'B' if k == i else 'I'}-{leaf}.{T.absolute(rel, pair)}"
        if v != "default":
            for k in range(i, j):
                ap_[k] = pv
                av[k] = v if pv is not None and pv >= tau_map.get(f"{leaf}.{v}", tau) else None
    return labs, av, ap_


class V7Tagger:
    _supports_no_conf = True

    def __init__(self, ckpt: str | Path, encoder: str | None = None, device: str | None = None, tau: float = 0.5,
                 tau_map: dict | None = None):
        from transformers import AutoConfig, AutoModel
        ckpt = Path(ckpt)
        d = ckpt.parent
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.variant, self.tau, self.tau_map = meta["variant"], tau, tau_map or {}
        # the encoder the checkpoint was trained on wins when it is on this machine; `encoder` (the bench's ENCODER, MuRIL by default) is only
        # the fallback: passing MuRIL for an mmBERT / CANINE checkpoint built the wrong network (1 Dec encoder sweep)
        meta_enc = meta.get("encoder")
        shared_enc = os.environ.get("RIME_SHARED_ENCODER") or None
        enc_src = meta_enc if meta_enc and Path(meta_enc).exists() else (encoder or shared_enc or meta_enc or "google/muril-base-cased")
        if not Path(enc_src).exists() and not enc_src.startswith("google/"):
            enc_src = "google/muril-large-cased" if "large" in str(meta_enc or enc_src).lower() else "google/muril-base-cased"
        self.tok = load_tokenizer(str(d) if (d / "tokenizer_config.json").exists() else enc_src, config_src=enc_src)
        lo = (meta.get("args") or {}).get("lora") or 0
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Two kinds of checkpoint, one network and one decode: a full fine-tune (C8L: every weight in the file) builds its own
        # encoder; an adapter (a LoRA run without the encoder's big matrices: adapters + any LayerNorms / biases it trained + heads,
        # tagger/export_adapter.py) sits on a view of the shared frozen base (shared/encoder_base.py), the same tensors every other
        # component on that base reads.
        self.adapter = bool(lo) and "enc.embeddings.word_embeddings.weight" not in state
        if self.adapter:
            from shared import encoder_base
            base = encoder_base.view(enc_src, self.device)
        else:
            base = AutoModel.from_config(AutoConfig.from_pretrained(enc_src, local_files_only=Path(enc_src).is_dir()))
        self.net = Net(base, self.variant, len(label_set(self.variant)))
        if lo: add_lora(self.net.enc, int(lo), float(meta["args"].get("lora_alpha", 2 * int(lo))))   # a LoRA run: same wrapped layers as training
        if self.adapter:                                         # the adapter's own LayerNorms / biases replace the view's, never the base's
            encoder_base.own(self.net.enc, [k[len("enc."):] for k in state if k.startswith("enc.") and "lora_" not in k])
        missing, unexpected = self.net.load_state_dict(state, strict=not self.adapter)
        assert not unexpected and all(k.startswith("enc.") and "lora_" not in k for k in missing), (missing[:5], unexpected[:5])
        self.net.to(self.device).eval()
        if str(self.device).startswith("cuda") and os.environ.get("RIME_TAGGER_CUDAGRAPH", "1").lower() not in ("0", "off", "false"):
            self.net._cg_enabled = True
        self.base = enc_src if self.adapter else None
        self.name = f"{d.name}/{ckpt.stem}"

    def decode(self, replies: list[list[str]], pairs: list[str], ids=None, *, need_conf: bool = True) -> list[dict]:
        """the tag seam (``tagger.TagResult``): per reply dict(labels, attrs, attr_p, conf), one entry per word; ``ids`` unused"""
        if len(replies) != len(pairs):
            raise ValueError(f"replies ({len(replies)}) and pairs ({len(pairs)}) must have equal length")
        preds = predict_long(self.net, self.tok, [list(w) for w in replies], list(pairs), self.device, need_conf=need_conf)
        out = []
        for words, pair, p in zip(replies, pairs, preds):
            labs, av, ap_ = to_labels(p, len(words), pair, self.tau, self.tau_map)
            out.append({"labels": labs, "attrs": av, "attr_p": ap_, "conf": p["conf"]})
        return out

    def tag(self, replies: list[list[str]], pairs: list[str], batch: int = 64, conf: bool = False):
        """``tagger.muril.MurilTagger.tag``'s interface: labels per word (and, with ``conf=True``, the CRF marginal per word)"""
        got = self.decode(replies, pairs, need_conf=conf)
        labs = [g["labels"] for g in got]
        return (labs, [g["conf"] for g in got]) if conf else labs
