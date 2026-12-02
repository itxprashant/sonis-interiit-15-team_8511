"""Trained MuRIL scorers pick the meaning of a tagged short form with several meanings (Dr, St, Dt, Cr, Sec, Pt, Col, Sr, min);
the rules' reading stands unless the scorers are sure. Two weights folders, one reader (study: frontend/experiments/short_sense_pair):

* ``RIME_SENSE=lora`` (the default since 1 Dec ~22:40): one frozen MuRIL with twelve LoRA adapters, six span and six pair
  (README "The read (1 Dec ~22:20)", system L12, ``mean``, ``first_rf``). Folder ``$SENSE_LORA``, else the shipped
  ``weights/sense_lora_large_2``, else ``models/sense_lora``. Since 2 Dec the shipped folder is two adapters (one span, one pair) on
  MuRIL-large (``base`` names the shared encoder, so ``shared/encoder_base.py`` serves the tagger adapter, the spelling adapter
  and these from one copy); any number of parts and either base load the same way.
* ``RIME_SENSE=pair``: six fully fine-tuned MuRIL encoders (README "Added 1 Dec ~14:15", system B); a research option, its
  weights are not shipped. ``$SENSE_PAIR``, else ``models/sense_pair``. (``l2r`` is ``sense_mlm.py``.)

    ranker = SensePair.load(kind="lora")                 # the weights folder of that kind (above)
    tr = {}; render(...trace=tr)                         # the rules' reading of the reply (SpanFrontend does this)
    picks = ranker.pick(words, labels, pair, trace=tr)   # {i: dict(word, sense, margin, written, rules)}
    words, labels = apply(words, labels, picks)          # the form rewritten as its English word, labelled EN; read again

Which words: the tagger guard of ``sense_mlm._target`` (a SHORT / TITLE / ABBREVIATION word, or LETTERS with its dot, of a
family in ``frontend/data/short_senses.tsv``). Each part scores every meaning of the form in a window of 40 words a side:

* span parts (``arch`` span, head ``proto``): one pass over the reply with the form replaced by [MASK]; the mean of its subword
  vectors against a learned vector per meaning (scaled cosine).
* pair parts (``arch`` pair, head ``cls``): ``[CLS] reply, the form in double quotes [SEP] the reply with one spelling in the
  form's place [SEP]``, a linear layer on [CLS]; a meaning's score is its best spelling's.

Per part the scores become log-probabilities over the form's meanings; the mix is their mean; margin = best - second best.
The rules' meaning comes off the trace (``sense_mlm.rules_sense``). Rule (``first_rf``): a form the rules left as written gets
the mix's best meaning whatever the margin; a form the rules read gets it only when it differs from theirs and the margin is
at least ``margin`` (manifest; L12 1.361 nats, B 0.634: the smallest margin at which the count right on dev-R tune is not
below the rules', one threshold for every meaning). A form of a family with a meaning the span heads were not trained on
(``heads.pt`` ``senses``; a row added to ``short_senses.tsv`` later) is left to the rules (``unknown`` in ``summary``). The
planner's label repairs (D19-D27) are not the rules' meaning: the reading over the word is (``sense_mlm.rules_sense``). Without a trace every form gets the mix's best meaning.

The weights folder holds ``manifest.json`` (``margin``; ``parts``: ``dir``, ``head``, ``mark``; ``base`` for LoRA) and one
folder per part (the study's ``best_<head>/``: tokenizer + ``heads.pt`` + the encoder). B's parts are full MuRIL
``save_pretrained`` folders; their embeddings were frozen in training, so one copy is kept in memory, and they run part by
part. L12's parts are peft adapters on the MuRIL in ``<folder>/<base>`` (the one they were trained on). It is loaded once and
every LoRA'd linear of it carries all twelve updates stacked on a leading part axis (``_lora_linear``; the adapters'
safetensors are read directly, peft is not needed). The parts that read the same tokens (the six span parts; the six pair
parts) run as one forward: their rows are repeated once per part, the base matmul runs once over all of them, and each block
of rows gets its own update by two batched matmuls, with peft's casts and order (``y = base(x) + (x A^T) B^T * scale``).
One part alone (``_Part.scores``) is the same with a stack of one. On a GPU the encoder runs under bf16 autocast, as in
training.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

from shared.paths import MODELS, ROOT

from .sense_mlm import WINDOW, _shape, _target, families, rules_sense, written_as

MAXLEN = 512
CHUNK = 8                       # forms per forward: the pair rows are forms x spellings x parts (the old SenseRanker read 32 rows)


# kind -> (env var of its weights folder, folder name under models/, what it holds)
KINDS = {"lora": ("SENSE_LORA", "sense_lora", "one MuRIL and its LoRA adapters"),
         "pair": ("SENSE_PAIR", "sense_pair", "six fine-tuned MuRIL scorers")}
SHIPPED = {"lora": "sense_lora_large_2"}   # the shipped folder under weights/ (eval/release/weights.md); pair: a research option, not shipped


def default_dir(kind: str = "pair") -> Path:
    """``$SENSE_LORA`` / ``$SENSE_PAIR``, else the shipped ``weights/sense_lora_large_2`` (the two-adapter reader on MuRIL-large;
    restored by the team code.zip's ``fetch_large_files.py``; ``eval/release/weights.md``) when it is there, else
    ``models/sense_lora`` / ``models/sense_pair``. The earlier ``weights/sense_lora`` and ``weights/sense_lora_large`` load only when
    ``SENSE_LORA`` names them."""
    env, name, _ = KINDS[kind]
    if os.environ.get(env):
        return Path(os.environ[env])
    shipped = ROOT / "weights" / SHIPPED[kind] if kind in SHIPPED else None
    return shipped if shipped is not None and (shipped / "manifest.json").is_file() else MODELS / name


def check_dir(path: str | Path | None = None, kind: str = "pair") -> Path:
    """the weights folder, or FileNotFoundError before anything loads"""
    d = Path(path) if path else default_dir(kind)
    if not (d / "manifest.json").is_file():
        env, _, what = KINDS[kind]
        others = " / ".join(f"RIME_SENSE={k}" for k in ("lora", "pair", "l2r", "0") if k != kind)
        note = " (a research option: its weights are not shipped)" if kind not in SHIPPED else ""
        raise FileNotFoundError(f"RIME_SENSE={kind}{note} needs the folder of {what} ({d}/manifest.json missing): set {env}, or {others}")
    return d


def _view(words: list[str], i: int, target: tuple) -> dict:
    """the reply cut to WINDOW words a side, the form's character span in it, and every spelling of every meaning in its place"""
    key, pre, core, dot, rest = target
    lo, hi = max(0, i - WINDOW), min(len(words), i + WINDOW + 1)
    head = " ".join(words[lo:i]) + (" " if i > lo else "") + pre
    tail = rest + (" " if i + 1 < hi else "") + " ".join(words[i + 1: hi])
    cands = [dict(sense=s, word=_shape(sp, core), text=head + _shape(sp, core) + tail)
             for s, sps in families()[key].items() for sp in sps]
    return dict(text=head + core + dot + tail, span=(len(head), len(head) + len(core) + len(dot)), cands=cands)


def _logp(e: dict[str, float]) -> dict[str, float]:
    z = max(e.values())
    lse = z + math.log(sum(math.exp(v - z) for v in e.values()))
    return {s: v - lse for s, v in e.items()}


class _Part:
    """one scorer: its MuRIL encoder and head (``heads.pt``); a LoRA part gets the shared base (its linears carry every
    adapter), its tokenizer, the stack's state (``_Stack``) and its own index in the stack"""

    def __init__(self, path: Path, head: str, mark: bool, bert=None, tok=None, stack=None, index: int | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.head, self.mark, self.stack, self.index_in_stack = torch, head, mark, stack, index
        local_only = Path(path).is_dir()
        self.tok = tok if tok is not None else AutoTokenizer.from_pretrained(path, local_files_only=local_only)
        self.bert = bert if bert is not None else AutoModel.from_pretrained(path, add_pooling_layer=False, local_files_only=local_only).eval()
        st = torch.load(path / "heads.pt", map_location="cpu", weights_only=True)
        self.arch = st["arch"]
        if self.arch == "span":
            assert head in ("proto", "lin"), head
            self.pool, self.mask_form = st["pool"], st["mask_form"]
            self.index = {s: k for k, s in enumerate(st["senses"])}
            self.w = st["proto"].float() if head == "proto" else st["lin"]["weight"].float()
            self.b = st["log_scale"].float().exp() if head == "proto" else st["lin"]["bias"].float()
        else:
            assert self.arch == "pair" and head == "cls", (self.arch, head)
            self.w, self.b = st["head"]["weight"].float(), st["head"]["bias"].float()

    def to(self, device: str) -> "_Part":
        self.device = device
        self.bert.to(device)
        self.w, self.b = self.w.to(device), self.b.to(device)
        if self.stack is not None and device.startswith("cuda"):
            self.stack.to_bf16(self.bert)
        return self

    def sig(self) -> tuple:
        """parts with one signature read the same tokens"""
        return (self.arch, self.mask_form) if self.arch == "span" else (self.arch, self.mark)

    def share_embeddings(self, other: "_Part") -> bool:
        a, b = self.bert.embeddings.state_dict(), other.bert.embeddings.state_dict()
        if a.keys() != b.keys() or not all(self.torch.equal(a[k], b[k]) for k in a):
            return False
        self.bert.embeddings = other.bert.embeddings
        return True

    def _tokens(self, views: list[dict]) -> tuple[tuple, list]:
        """the tokenizer's texts for ``views`` and what the head needs back (span: each form's character span; pair: per row
        (view, meaning, spelling))"""
        if self.arch == "span":
            texts, spans = [], []
            for v in views:
                t, (x, y) = v["text"], v["span"]
                if self.mask_form:
                    t, y = t[:x] + self.tok.mask_token + t[y:], x + len(self.tok.mask_token)
                texts.append(t); spans.append((x, y))
            return (texts,), spans
        a, b, own = [], [], []
        for k, v in enumerate(views):
            t = v["text"]
            if self.mark:                                    # the form in double quotes in the reply (target marking)
                x, y = v["span"]
                t = t[:x] + '"' + t[x:y] + '"' + t[y:]
            for c in v["cands"]:
                a.append(t); b.append(c["text"]); own.append((k, c["sense"], c["word"]))
        return (a, b), own

    def _encode(self, *texts, parts: slice | None = None) -> tuple:
        """-> (the tokenizer's encoding, the last hidden states); ``parts``: the LoRA parts of the stack that read these
        tokens, the rows repeated once per part (part-major)"""
        torch = self.torch
        enc = self.tok(*texts, return_offsets_mapping=True, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        ids = {k: enc[k].to(self.device) for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc}
        if parts is not None:
            ids = {k: v.repeat(parts.stop - parts.start, 1) for k, v in ids.items()}
            self.stack.sel = parts
        amp_dt = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=self.device.startswith("cuda")):
            h = self.bert(**ids).last_hidden_state
        return enc, h.float()

    def _scores_of(self, views: list[dict], enc, h, extra: list) -> list[tuple[dict[str, float], dict[str, float]]]:
        """the head on this part's hidden states"""
        F = self.torch.nn.functional
        if self.arch == "span":
            m = self._span_mask(enc, extra)
            has_span = (m.sum(1) > 0).tolist()
            f = self._pool(h, m)
            s = (F.normalize(f, dim=-1) @ F.normalize(self.w, dim=-1).T) * self.b if self.head == "proto" else F.linear(f, self.w, self.b)
            s = s.tolist()
            return [
                ({c["sense"]: (s[k][self.index[c["sense"]]] if has_span[k] else 0.0) for c in v["cands"]}, {})
                for k, v in enumerate(views)
            ]
        s = F.linear(h[:, 0], self.w, self.b).squeeze(-1).tolist()
        out: list[tuple[dict, dict]] = [({}, {}) for _ in views]
        for (k, sense, word), x in zip(extra, s):
            by, sp = out[k]
            by[sense] = max(by.get(sense, -math.inf), x)
            sp[word] = x
        return out

    def scores(self, views: list[dict]) -> list[tuple[dict[str, float], dict[str, float]]]:
        """per view: ({meaning: score}, {spelling: score}; empty for a span part); a LoRA part alone (a stack of one)"""
        with self.torch.inference_mode():
            texts, extra = self._tokens(views)
            k = self.index_in_stack
            enc, h = self._encode(*texts, parts=None if self.stack is None else slice(k, k + 1))
            return self._scores_of(views, enc, h, extra)

    def _span_mask(self, enc, spans):
        """(n, L) mask of the subwords that overlap each row's character span"""
        offs = enc["offset_mapping"].tolist()
        n, L = enc["input_ids"].shape
        m = self.torch.zeros((n, L))
        for r in range(n):
            sid = enc.sequence_ids(r)
            for t, (x, y) in enumerate(offs[r]):
                if y > x and sid[t] == 0 and x < spans[r][1] and y > spans[r][0]:
                    m[r, t] = 1
        return m.to(self.device)

    def _pool(self, h, m):
        if self.pool == "cls":
            return h[:, 0]
        f = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        return self.torch.cat([f, h[:, 0]], -1) if self.pool == "span+cls" else f


class SensePair:
    def __init__(self, parts: list[_Part], margin: float, system: str = "pair"):
        self.parts, self.margin, self.system = parts, margin, system
        self.stats = dict(forms=0, read=0, picked=0, over_rules=0, unknown=0, ms=0.0)
        idx = [set(p.index) for p in parts if isinstance(getattr(p, "index", None), dict)]
        self.known = set.intersection(*idx) if idx else None     # the meanings every span head was trained on (heads.pt)
        self.groups: list[slice] = []              # LoRA: runs of parts, in stack order, that read the same tokens
        if parts and all(getattr(p, "stack", None) is not None for p in parts):
            assert [p.index_in_stack for p in parts] == list(range(len(parts)))
            for k, p in enumerate(parts):
                if self.groups and p.sig() == parts[self.groups[-1].start].sig():
                    self.groups[-1] = slice(self.groups[-1].start, k + 1)
                else:
                    self.groups.append(slice(k, k + 1))

    @classmethod
    def load(cls, path: str | Path | None = None, device: str | None = None, kind: str = "pair") -> "SensePair":
        """``kind`` names the default folder (``path`` unset) and the error; the manifest decides how the parts load (``base``:
        LoRA adapters on one MuRIL)"""
        import torch
        d = check_dir(path, kind)
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if man.get("base"):
            return cls([p.to(device) for p in _lora_parts(d, man, device)], float(man["margin"]), "lora")
        parts: list[_Part] = []
        for p in man["parts"]:                         # on the CPU until every part shares part 0's embeddings
            part = _Part(d / p["dir"], p["head"], bool(p["mark"]))
            if parts:
                part.share_embeddings(parts[0])
            parts.append(part)
        return cls([part.to(device) for part in parts], float(man["margin"]), "pair")

    def read(self, words: list[str], targets: dict[int, tuple]) -> dict[int, tuple[dict[str, float], str]]:
        """{i: ({meaning: the mix's log-probability}, the best meaning's spelling as written)}"""
        idx, out = sorted(targets), {}
        for c in range(0, len(idx), CHUNK):
            part = idx[c:c + CHUNK]
            views = [_view(words, i, targets[i]) for i in part]
            out.update(self._mix(part, views, self._each(views)))
        return out

    def _each(self, views: list[dict]) -> list[list[tuple[dict, dict]]]:
        """per part, per view: ({meaning: score}, {spelling: score}); B part by part, L12 one forward per group"""
        if not self.groups:
            return [p.scores(views) for p in self.parts]
        out = []
        with self.parts[0].torch.inference_mode():
            for g in self.groups:
                lead = self.parts[g.start]
                texts, extra = lead._tokens(views)
                enc, h = lead._encode(*texts, parts=g)
                n = h.shape[0] // (g.stop - g.start)
                out += [self.parts[k]._scores_of(views, enc, h[(k - g.start) * n:(k - g.start + 1) * n], extra)
                        for k in range(g.start, g.stop)]
        return out

    @staticmethod
    def _mix(idx: list[int], views: list[dict], each: list[list[tuple[dict, dict]]]) -> dict[int, tuple[dict[str, float], str]]:
        """``each``: per part, per view ({meaning: score}, {spelling: score}) -> ``read``'s answer"""
        out = {}
        for k, i in enumerate(idx):
            lp = [_logp(e[k][0]) for e in each]
            mixed = {s: sum(x[s] for x in lp) / len(lp) for s in lp[0]}
            top = max(mixed, key=mixed.get)
            spell: dict[str, list[float]] = {}
            for e in each:
                for w, x in e[k][1].items():
                    spell.setdefault(w, []).append(x)
            words_of = [c["word"] for c in views[k]["cands"] if c["sense"] == top]
            out[i] = (mixed, max(words_of, key=lambda w: sum(spell[w]) / len(spell[w]) if w in spell else -math.inf))
        return out

    def pick(self, words: list[str], labels: list[str], pair: str | None = None, keep=None, trace: dict | None = None) -> dict[int, dict]:
        """-> {i: dict(word, sense, margin, written, rules)} for the forms whose meaning is written (module doc); ``keep(i)``: read
        only the forms it accepts"""
        targets = {i: t for i in range(len(words)) if (t := _target(words, labels, i))}
        self.stats["forms"] += len(targets)
        if keep is not None:
            targets = {i: t for i, t in targets.items() if keep(i)}
        if self.known is not None:                     # a meaning added to short_senses.tsv after training: the rules read the form
            fam = families()
            unknown = {i for i, t in targets.items() if not set(fam[t[0]]) <= self.known}
            self.stats["unknown"] += len(unknown)
            targets = {i: t for i, t in targets.items() if i not in unknown}
        if not targets:
            return {}
        t0 = time.perf_counter()
        out = {}
        for i, (mixed, word) in self.read(words, targets).items():
            ranked = sorted(mixed.items(), key=lambda kv: -kv[1])
            top, margin = ranked[0][0], ranked[0][1] - ranked[1][1] if len(ranked) > 1 else math.inf
            r = rules_sense(trace, i, words[i]) if trace is not None else None
            if top == r or margin <= 0 or (r is not None and margin < self.margin):
                continue
            out[i] = dict(word=written_as(words, i, targets[i], word), sense=top, margin=round(margin, 2), written=words[i], rules=r)
            self.stats["over_rules"] += r is not None
        self.stats["read"] += len(targets)
        self.stats["picked"] += len(out)
        self.stats["ms"] += (time.perf_counter() - t0) * 1000
        return out

    def summary(self) -> dict:
        s = self.stats
        return dict(system=self.system, forms=s["forms"], left=s["read"], picked=s["picked"], over_rules=s["over_rules"], unknown=s["unknown"],
                    ms_per_form=round(s["ms"] / s["read"], 1) if s["read"] else 0.0, margin=self.margin, parts=len(self.parts))


class _Stack:
    """which parts the stacked linears apply to in the forward being run (a slice of the stack, part-major rows)"""

    def __init__(self):
        self.sel = slice(0, 1)

    @staticmethod
    def to_bf16(model):
        """the updates cast once, as autocast casts them on every call"""
        import torch
        dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        for m in model.modules():
            if isinstance(m, _lora_linear()) and m.A.dtype != dt:
                m.A, m.B = m.A.to(dt), m.B.to(dt)


_LORA_LINEAR = None


def _lora_linear():
    """the class of a frozen linear with a stack of LoRA updates (built on first use: torch is imported lazily)"""
    global _LORA_LINEAR
    if _LORA_LINEAR is None:
        import torch

        class LoraLinear(torch.nn.Module):
            """``base`` plus P LoRA updates (A: P x r x in, B: P x out x r); the input's rows are ``stack.sel`` blocks, block p
            gets update ``sel.start + p``. Per block this is peft's ``base(x) + lora_B(lora_A(x)) * scale``: under autocast
            both matmuls take bf16 inputs and give bf16, the sum is bf16."""

            def __init__(self, base, A, B, scale: float, stack: _Stack):
                super().__init__()
                self.base, self.scale, self.stack = base, scale, stack
                self.register_buffer("A", A)
                self.register_buffer("B", B)

            def forward(self, x):
                y = self.base(x)
                a, b = self.A[self.stack.sel], self.B[self.stack.sel]
                d = torch.bmm(torch.bmm(x.reshape(a.shape[0], -1, x.shape[-1]), a.transpose(1, 2)), b.transpose(1, 2))
                return y + (d * self.scale).reshape(y.shape)

        _LORA_LINEAR = LoraLinear
    return _LORA_LINEAR


def _lora_parts(d: Path, man: dict, device: str = "cpu") -> list[_Part]:
    """the base MuRIL once (``d / man["base"]``) as a view of the shared frozen base on ``device`` (``shared/encoder_base.py``:
    the same tensors as the tagger adapter's when both name one encoder folder; the stacked updates wrap this view's linears
    only); each of its LoRA'd linears gets every part's update, stacked in the manifest's order (``_lora_linear``). Plain LoRA
    only (no DoRA / rsLoRA / per-module rank or alpha / bias / saved modules)."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    specs, ups, scales = man["parts"], [], set()
    for p in specs:
        cfg = json.loads((d / p["dir"] / "adapter_config.json").read_text(encoding="utf-8"))
        plain = (cfg.get("peft_type") == "LORA" and not cfg.get("use_dora") and not cfg.get("use_rslora") and cfg.get("bias") == "none"
                 and not cfg.get("rank_pattern") and not cfg.get("alpha_pattern") and not cfg.get("modules_to_save")
                 and not cfg.get("fan_in_fan_out"))
        assert plain, f"{p['dir']}: not a plain LoRA adapter"
        scales.add(cfg["lora_alpha"] / cfg["r"])
        ups.append(load_file(d / p["dir"] / "adapter_model.safetensors"))
    assert len(scales) == 1 and all(u.keys() == ups[0].keys() for u in ups), "the adapters differ in shape"
    pre, a_end = "base_model.model.", ".lora_A.weight"
    names = sorted(k[len(pre):-len(a_end)] for k in ups[0] if k.endswith(a_end))
    assert names and len(ups[0]) == 2 * len(names), "an adapter holds more than LoRA A / B"
    from shared import encoder_base
    base_ref = d / man["base"]
    if not base_ref.exists():                      # the manifest's base is not there: the shared MuRIL-large (an L12 on it), else the public base
        base_ref = ((os.environ.get("RIME_SHARED_ENCODER") or os.environ.get("ENCODER") or "google/muril-large-cased")
                    if "large" in d.name.lower() else "google/muril-base-cased")
    base = encoder_base.view(base_ref, device, override=False)   # L12 was trained on its own base/ (MuRIL-base): never the shared override
    stack, cls, scale = _Stack(), _lora_linear(), scales.pop()
    for name in names:
        parent, attr = name.rsplit(".", 1)
        mod = base.get_submodule(parent)
        A = torch.stack([u[f"{pre}{name}{a_end}"] for u in ups])
        B = torch.stack([u[f"{pre}{name}.lora_B.weight"] for u in ups])
        setattr(mod, attr, cls(getattr(mod, attr), A, B, scale, stack))
    tok_dir = d / specs[0]["dir"]
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=tok_dir.is_dir())       # every part saved the base's tokenizer
    return [_Part(d / p["dir"], p["head"], bool(p["mark"]), bert=base, tok=tok, stack=stack, index=k) for k, p in enumerate(specs)]
