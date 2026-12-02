"""MuRIL word tagger for the discontinued V2 (MuRIL + CRF) and V1 (softmax) checkpoints, promoted from the heads ablation
(removed 2026-11-29; branch docs/audit @ b88b2bc). The runtime tagger is ``tagger/v7.py``. Kept because
``spelling_ranker/`` builds on this encoder code and old runs still load with it.

    tg = MurilTagger(model_dir)                   # folder with model.pt, meta.json, tokenizer files
    tg.tag([["kal", "₹500", "do"]], ["hi-en"])   # -> [["HI", "B-MONEY.hi", "HI"]]
    tg.decode(word_lists, pairs)                  # the tag seam (tagger/__init__.py): dict(labels, attrs=None, attr_p=None, conf)

Input words are whitespace tokens (the Gemma training rows are ``text.split()``). Labels: ``HI/EN/TA`` for plain words,
``B-/I-<TYPE>.<lang>`` for spans (TYPE in shared.semiotic.TAGGER_CLASSES); the span renderer reads them. Replies longer than WINDOW words are tagged in windows cut after sentence ends (training rows <= 60 words).
``meta.json`` names the encoder it was trained from; its config is read from there (``encoder=`` overrides the path).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from torch import nn

from tagger.crf import CRF

WINDOW, MAX_LEN = 60, 192


class _Net(nn.Module):
    def __init__(self, enc, variant, n_joint):
        super().__init__()
        self.enc, self.v = enc, variant
        self.head = nn.Linear(enc.config.hidden_size, n_joint)
        self.crf = CRF(n_joint) if variant == "V2" else None


def _windows(words):
    """[(start, end)] spans of at most WINDOW words, cut after a sentence end when one is near."""
    out, s, n = [], 0, len(words)
    while s < n:
        e = min(n, s + WINDOW)
        if e < n:
            cut = max((i + 1 for i in range(s + WINDOW // 2, e) if re.search(r"[.!?।]$", words[i])), default=e)
            e = cut
        out.append((s, e)); s = e
    return out


class MurilTagger:
    def __init__(self, model_dir: str | Path, encoder: str | None = None, device: str | None = None):
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        d = Path(model_dir)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        assert meta["variant"] in ("V1", "V2"), f"only one-head variants are supported, got {meta['variant']}"
        self.labels, self.variant, self.name = meta["joint"], meta["variant"], f"muril/{d.name}"
        enc_src = encoder or meta.get("encoder") or "google/muril-base-cased"
        if not encoder and not Path(enc_src).exists() and "/" in enc_src and not enc_src.startswith("google/"):
            enc_src = "google/muril-base-cased"                  # the training box's local path is not here
        self.tok = AutoTokenizer.from_pretrained(str(d), use_fast=True)
        enc = AutoModel.from_config(AutoConfig.from_pretrained(enc_src))
        self.net = _Net(enc, meta["variant"], len(self.labels))
        state = torch.load(d / "model.pt", map_location="cpu", weights_only=True)
        missing = self.net.load_state_dict(state, strict=False)
        bad = [k for k in missing.missing_keys if not k.endswith("position_ids")]
        assert not bad and not [k for k in missing.unexpected_keys if not k.endswith("position_ids")], missing
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net.to(self.device).eval()
        self.amp = torch.float16 if self.device == "cuda" else None

    @torch.no_grad()
    def _run(self, chunks):
        enc = self.tok(chunks, is_split_into_words=True, truncation=True, max_length=MAX_LEN, padding=True,
                       return_tensors="pt")
        starts, n_kept = [], []
        for b in range(len(chunks)):
            seen, st = set(), []
            for pos, w in enumerate(enc.word_ids(b)):
                if w is not None and w not in seen:
                    seen.add(w); st.append(pos)
            starts.append(st); n_kept.append(len(st))
        W = max(max(n_kept), 1)
        st = torch.tensor([s + [0] * (W - len(s)) for s in starts], device=self.device)
        wmask = torch.tensor([[1] * n + [0] * (W - n) for n in n_kept], device=self.device).bool()
        ctx = torch.autocast("cuda", dtype=self.amp) if self.amp else torch.autocast("cpu", enabled=False)
        with ctx:
            h = self.net.enc(input_ids=enc["input_ids"].to(self.device),
                             attention_mask=enc["attention_mask"].to(self.device)).last_hidden_state
        g = h.float().gather(1, st.unsqueeze(-1).expand(-1, -1, h.size(-1))) * wmask.unsqueeze(-1)
        em = self.net.head(g).float()
        m0 = wmask.clone(); m0[:, 0] = True
        if self.net.crf is not None:
            paths = self.net.crf.decode(em, m0)
            conf = self.net.crf.marginals(em, m0)
            conf = conf.gather(2, torch.tensor([p + [0] * (W - len(p)) for p in paths], device=em.device)
                               .unsqueeze(-1)).squeeze(-1).tolist()
        else:
            p = torch.softmax(em, -1)
            paths = p.argmax(-1).tolist(); conf = p.max(-1).values.tolist()
        return [[self.labels[k] for k in p[:n]] for p, n in zip(paths, n_kept)], [c[:n] for c, n in zip(conf, n_kept)]

    def tag(self, replies: list[list[str]], pairs: list[str], batch: int = 64, conf: bool = False):
        """Labels per word; with ``conf=True`` also p(label | reply) per word (CRF marginal of the decoded label,
        softmax for V1): the escalation signal (``frontend.fallback``)."""
        jobs = [(r, s, e) for r, words in enumerate(replies) for s, e in _windows(words)]
        out = [[None] * len(w) for w in replies]
        cf = [[1.0] * len(w) for w in replies]
        for i in range(0, len(jobs), batch):
            part = jobs[i:i + batch]
            got, pc = self._run([replies[r][s:e] for r, s, e in part]) if part else ([], [])
            for (r, s, _e), lab, c in zip(part, got, pc):
                for k, (l, x) in enumerate(zip(lab, c)):
                    out[r][s + k] = l; cf[r][s + k] = x
        for r, (words, pair) in enumerate(zip(replies, pairs)):        # words cut by MAX_LEN: plain words
            for k, w in enumerate(words):
                if out[r][k] is None:
                    out[r][k] = "TA" if re.search("[஀-௿]", w) else ("HI" if pair.startswith("hi") else "EN")
                    cf[r][k] = 0.0
            if out[r] and out[r][0].startswith("I-"):
                out[r][0] = "B-" + out[r][0][2:]
            for k in range(1, len(words)):                             # an I- after a window cut opens the span
                if out[r][k].startswith("I-") and out[r][k - 1][2:] != out[r][k][2:]:
                    out[r][k] = "B-" + out[r][k][2:]
        return (out, cf) if conf else out

    def decode(self, word_lists, pairs, ids=None) -> list[dict]:
        """the tag seam (``tagger.TagResult``): labels and p(label) per word (V2: the CRF marginal, V1: the softmax), no context values"""
        labs, conf = self.tag([list(w) for w in word_lists], list(pairs), conf=True)
        return [{"labels": l, "attrs": None, "attr_p": None, "conf": c} for l, c in zip(labs, conf)]

    def __call__(self, raw: str, words, pair: str) -> list[str]:
        return self.tag([list(words)], [pair])[0]
