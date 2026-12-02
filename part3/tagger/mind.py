"""The m_ind tagger at runtime: the interim final tagger (MuRIL + two-level CRF + per-span subclass head, tagger v6 arm
``m_ind``; docs/components/tagger.md). A final tagger on the v7 schema (tagger/experiments/final_v7/) is in training and will
replace it with minimal changes to this interface.

    tg = MindTagger(run_dir)                          # or tagger.load(run_dir); a run folder of tagger/experiments/attr_v6/train.py
    tg.decode(word_lists, pairs)                      # -> per reply dict(labels, attrs, attr_p, conf=None): the tag seam (tagger/__init__.py)
    labels, attrs, attr_p = tg.tag(word_lists, pairs) # per reply: v16 renderer labels, the span's context value (or None), its probability

On the cluster the run is ``$W/tagger_v6/runs/m_ind``. This file is the decode half of the trainer (attr_v6/train.py with
two_level/train.py's CRF, ``--head ind`` only), promoted so runtime code does not import an experiments folder. Module and
parameter names match the trainer, so its model.pt loads with strict=True; tagger/tests/test_mind.py checks it against the trainer.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from shared.tags_v6 import (
    LEAVES,
    PARENTS,
    all_subclasses,
    attr_of,
    leaf_of,
    parent_subclasses,
)

TAU = 0.9                     # a context value below this probability is left out (the trainer's --tau default, used for m_ind)
MAX_WORDS, MAX_LEN = 60, 192  # words per window, subword tokens per window (the trainer's)
CTX_W = 3                     # context words on each side of a span in the span vector

SUBS = all_subclasses()
SUB_I = {s: k for k, s in enumerate(SUBS)}
LEAF_SUBS = {leaf: [SUB_I[s] for s in SUBS if leaf_of(s) == leaf] for leaf in LEAVES}
GROUPS = {**{p: [SUB_I[s] for s in parent_subclasses(p)] for p in PARENTS}, **LEAF_SUBS}   # level-1 class -> its subclasses


def renderer_labels(tags, langs):
    """(v16 tag, lang) per token -> B-/I-<CLASS>.<lang> or HI / EN / TA, the label format the renderer reads"""
    out = []
    for i, (t, l) in enumerate(zip(tags, langs)):
        if t == "PLAIN": out.append(l.upper()); continue
        cont = i > 0 and tags[i - 1] == t and langs[i - 1] == l
        out.append(f"{'I' if cont else 'B'}-{t}.{l}")
    return out


def crf_spans(labs):
    """CRF label strings (scheme two / v16) -> [[i, j, CLASS, lang]]"""
    spans = []
    for k, l in enumerate(labs):
        if "-" not in l: continue
        bi, rest = l.split("-", 1); c, lg = rest.rsplit(".", 1)
        if bi == "B" or not spans or spans[-1][1] != k or spans[-1][2] != c or spans[-1][3] != lg: spans.append([k, k + 1, c, lg])
        else: spans[-1][1] = k + 1
    return spans


def _modules():
    import torch
    import torch.nn.functional as F
    from torch import nn

    from tagger.crf import CRF

    class Net(nn.Module):
        def __init__(self, enc, n_joint):
            super().__init__()
            H = enc.config.hidden_size
            self.enc, self.head, self.crf = enc, nn.Linear(H, n_joint), CRF(n_joint)
            self.l2 = nn.ModuleDict({p: nn.Sequential(nn.Linear(4 * H, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, len(GROUPS[p])))
                                     for p in GROUPS if len(GROUPS[p]) > 1})

        def word_states(self, input_ids, attention_mask, starts, wmask):
            h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return h.gather(1, starts.unsqueeze(-1).expand(-1, -1, h.size(-1))) * wmask.unsqueeze(-1)

        def sub_logprobs(self, g, b, i, j, n, parent):
            """log p over ALL subclasses (-1e4 outside the level-1 class's group): [len(SUBS)]"""
            out = torch.full((len(SUBS),), -1e4, device=g.device)
            idx = GROUPS[parent]
            if len(idx) == 1:
                out[idx[0]] = 0.0
                return out
            x = g[b]
            lo, hi = max(0, i - CTX_W), min(n, j + CTX_W)
            ctx = [k for k in range(lo, hi) if not (i <= k < j)]
            c = x[ctx].mean(0) if ctx else torch.zeros_like(x[0])
            out[idx] = F.log_softmax(self.l2[parent](torch.cat([x[i], x[j - 1], x[i:j].mean(0), c])), -1)
            return out

    return torch, Net


class MindTagger:
    def __init__(self, run_dir, encoder: str | None = None, device: str | None = None, tau: float = TAU):
        from transformers import AutoModel, AutoTokenizer
        torch, Net = _modules()
        self.torch = torch
        run = Path(run_dir)
        with open(run / "meta.json", encoding="utf-8") as handle:
            self.meta = json.load(handle)
        if not str(self.meta.get("variant", "")).startswith("v6_") or self.meta.get("head") != "ind":
            raise ValueError(f"{run} is not a tagger v6 --head ind run (meta variant {self.meta.get('variant')!r}, head {self.meta.get('head')!r})")
        self.labels, self.tau, self.variant, self.name = self.meta["joint"], tau, self.meta["variant"], f"mind/{run.name}"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        enc = encoder or self.meta["encoder"]
        self.tok = AutoTokenizer.from_pretrained(run if (run / "tokenizer.json").exists() else enc, use_fast=True)
        self.net = Net(AutoModel.from_pretrained(enc), len(self.labels)).to(self.device)
        self.net.load_state_dict(torch.load(run / "model.pt", map_location=self.device), strict=True)
        self.net.eval()

    def _batch(self, words):
        torch = self.torch
        enc = self.tok(words, is_split_into_words=True, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        starts, nk = [], []
        for b in range(len(words)):
            seen, st = set(), []
            for pos, w in enumerate(enc.word_ids(b)):
                if w is not None and w not in seen: seen.add(w); st.append(pos)
            starts.append(st); nk.append(len(st))
        W = max(max(nk), 1)
        return {"input_ids": enc["input_ids"].to(self.device), "attention_mask": enc["attention_mask"].to(self.device),
                    "starts": torch.tensor([s + [0] * (W - len(s)) for s in starts]).to(self.device),
                    "wmask": torch.tensor([[1] * n + [0] * (W - n) for n in nk]).bool().to(self.device), "nk": nk}

    def _predict(self, word_lists, pairs, bs=64):
        """windows of at most MAX_WORDS words -> per window (v16 tags, langs, spans [(i, j, sub, p)])"""
        torch, net, labels, out = self.torch, self.net, self.labels, []
        with torch.no_grad():
            for s0 in range(0, len(word_lists), bs):
                words = [w[:MAX_WORDS] for w in word_lists[s0:s0 + bs]]
                b = self._batch(words)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    g = net.word_states(b["input_ids"], b["attention_mask"], b["starts"], b["wmask"])
                g = g.float(); em = net.head(g).float()
                for bi, pr in enumerate(pairs[s0:s0 + bs]):
                    bad = "ta" if pr.startswith("hi") else "hi"
                    for k, l in enumerate(labels):
                        if l.lower() == bad or l.endswith("." + bad): em[bi, :, k] = -1e4
                m0 = b["wmask"].clone(); m0[:, 0] = True
                for bi, (p, n) in enumerate(zip(net.crf.decode(em, m0), b["nk"])):
                    labs = [labels[k] for k in p[:n]]
                    w = words[bi]
                    tags, langs = ["PLAIN"] * len(w), [("hi" if pairs[s0 + bi].startswith("hi") else "ta")] * len(w)
                    for k, l in enumerate(labs):
                        if "-" not in l: langs[k] = l.lower()
                    spans = []
                    for i, j, c, lg in crf_spans(labs):
                        lp = net.sub_logprobs(g, bi, i, j, n, c)        # leaf = argmax of summed subclass mass
                        leaves = list(dict.fromkeys(leaf_of(SUBS[q]) for q in GROUPS[c]))
                        ll = torch.stack([lp[LEAF_SUBS[l]].logsumexp(0) for l in leaves])
                        leaf = leaves[int(ll.argmax())]; cond = (lp[LEAF_SUBS[leaf]] - ll.max()).exp()
                        k = int(cond.argmax()); sub, pp = SUBS[LEAF_SUBS[leaf][k]], float(cond[k])
                        for x in range(i, j): tags[x], langs[x] = leaf_of(sub), lg
                        spans.append((i, j, sub, round(pp, 4)))
                    out.append((tags, langs, spans))
        return out

    def predict(self, word_lists, pairs):
        """-> per reply (v16 tags, langs, spans [(i, j, sub, p)]); long replies are cut at a sentence end past half a window"""
        jobs = []
        for r, words in enumerate(word_lists):
            s = 0
            while s < len(words):
                e = min(len(words), s + MAX_WORDS)
                if e < len(words):
                    e = max((i + 1 for i in range(s + MAX_WORDS // 2, e) if re.search(r"[.!?।]$", words[i])), default=e)
                jobs.append((r, s, e)); s = e
        got = self._predict([word_lists[r][s:e] for r, s, e in jobs], [pairs[r] for r, _, _ in jobs])
        out = [([None] * len(w), [None] * len(w), []) for w in word_lists]
        for (r, s, e), (t, l, sp) in zip(jobs, got):
            out[r][0][s:e] = t; out[r][1][s:e] = l; out[r][2].extend((i + s, j + s, sub, p) for i, j, sub, p in sp)
        return out

    def tag(self, word_lists, pairs):
        """-> (labels, attrs, attr_p): per reply, one entry per whitespace word"""
        labels, attrs, attr_p = [], [], []
        for t, l, spans in self.predict(word_lists, pairs):
            av, ap = [None] * len(t), [None] * len(t)
            for i, j, sub, p in spans:
                v = attr_of(sub)
                if v:
                    for x in range(i, j): ap[x] = p; av[x] = v if p >= self.tau else None
            labels.append(renderer_labels(t, l)); attrs.append(av); attr_p.append(ap)
        return labels, attrs, attr_p

    def decode(self, word_lists, pairs, ids=None) -> list[dict]:
        """the tag seam (``tagger.TagResult``): ``tag`` per reply as dict(labels, attrs, attr_p, conf=None: no marginals here); ``ids`` unused"""
        labels, attrs, attr_p = self.tag([list(w) for w in word_lists], list(pairs))
        return [{"labels": l, "attrs": a, "attr_p": p, "conf": None} for l, a, p in zip(labels, attrs, attr_p)]
