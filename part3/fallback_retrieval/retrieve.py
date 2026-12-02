"""Retrieve the bank rows most like an unparsed span: fuzzy + semantic, as in the retrieval study (induced_grammar exp13).

    r = Retriever.load(e5_dir)                      # golden_<code>.jsonl + bank_<code>.jsonl; e5_dir None -> fuzzy only
    rows = r.top("1 dollar =78 rupiya", "hi-en", tag="MONEY", k=6, lang="hi")    # [(bank row, score)], best first
    text = block(rows)                              # the lines shown to the model, closest last

Two sources: ``bank_<code>.jsonl`` (the langgen questionnaire's voted answers, any language) and ``golden_<code>.jsonl``
(our golden bank, hi and ta only, with English readings too). Candidates: rows of the span's pair and reading language.
Score of a candidate:
    0.5 * fuzzy + 0.5 * semantic + 0.30 if the row's tag is the request's tag
fuzzy = mean cosine of two character 1-4-gram TF-IDF views: the span with every digit as 0 (``₹7.1 crore`` ~ ``₹0.0 crore``)
and its layout (digit runs 0, Latin capitals A, lower case a: ``18:25`` ~ ``10:45``, ``5km`` ~ ``12kg``); semantic = cosine of
``intfloat/multilingual-e5-small`` embeddings of the written forms (``query: `` prefix, mean pooled). Without the embedding
model the score is fuzzy + tag. A span with no digit draws only ``word`` rows (unit, currency, month ... words). Variety: at
most ``PER_FAMILY`` rows of one family and no reading twice.
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from shared.paths import ROOT

BANK_DIR = ROOT / "fallback_retrieval" / "data"
W_FUZZY, W_SEM, W_TAG = 0.5, 0.5, 0.30
K = 6                     # rows shown for a span with a digit
K_WORDS = 4               # for a word span (no digit): fewer, the word rows are short and mostly unrelated
PER_FAMILY = 3


def masked(s: str) -> str:
    return " ".join(re.sub(r"\d", "0", s).split())


def layout(s: str) -> str:
    s = re.sub(r"\d+", "0", s.strip())
    s = re.sub(r"[A-Z]+", "A", s)
    return " ".join(re.sub(r"[a-z]+", "a", s).split())


class CharTfidf:
    """Character 1-4-gram TF-IDF (sublinear tf, smooth idf, l2 rows) fitted on the bank; dense, the bank is small."""

    def __init__(self, texts: list[str], n: tuple[int, int] = (1, 4)):
        self.n = n
        grams = [self._grams(t) for t in texts]
        df = collections.Counter(g for gs in grams for g in set(gs))
        self.vocab = {g: i for i, g in enumerate(sorted(df))}
        N = len(texts)
        self.idf = np.array([math.log((1 + N) / (1 + df[g])) + 1 for g in sorted(df)], dtype=np.float32)
        self.X = np.stack([self.vec_of(gs) for gs in grams]) if texts else np.zeros((0, len(self.vocab)), np.float32)

    def _grams(self, t: str) -> list[str]:
        out = []
        for w in t.split():
            w = f" {w} "
            out += [w[i:i + k] for k in range(self.n[0], self.n[1] + 1) for i in range(len(w) - k + 1)]
        return out

    def vec_of(self, grams: list[str]) -> np.ndarray:
        v = np.zeros(len(self.vocab), dtype=np.float32)
        for g, c in collections.Counter(grams).items():
            if g in self.vocab:
                v[self.vocab[g]] = 1 + math.log(c)
        v *= self.idf
        n = np.linalg.norm(v)
        return v / n if n else v

    def sims(self, text: str) -> np.ndarray:
        return self.X @ self.vec_of(self._grams(text))


class E5:
    """multilingual-e5-small, mean pooled and normalised; CUDA when there is one."""

    def __init__(self, path: str, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).to(self.device).eval()
        self.cache: dict[str, np.ndarray] = {}

    def embed(self, texts: list[str]) -> np.ndarray:
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for a in range(0, len(todo), 64):
            part = todo[a:a + 64]
            enc = self.tok(["query: " + t for t in part], padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            e = self.torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy()
            for t, v in zip(part, e):
                self.cache[t] = v
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, 384), np.float32)


SOURCES = {"langgen": "bank_*.jsonl", "golden": "golden_*.jsonl"}    # langgen: any language; golden: our hi / ta bank


class Retriever:
    """Rows indexed by (language pair, reading language). Several sources: the first source listed wins a written form
    both have for one (pair, reading language), so two readings of one form are never shown side by side."""

    def __init__(self, rows: list[dict], e5: E5 | None = None):
        self.e5 = e5
        self.by_pair: dict[str, list[dict]] = collections.defaultdict(list)
        self.index: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        seen = set()
        for r in rows:
            key = (r["pair"], r["lang"], r["written"].strip())
            if key in seen:
                continue
            seen.add(key)
            self.by_pair[r["pair"]].append(r)
            self.index[(r["pair"], r["lang"])].append(r)
        self.fz = {k: (CharTfidf([masked(r["written"]) for r in rs]), CharTfidf([layout(r["written"]) for r in rs]))
                   for k, rs in self.index.items()}
        self.emb = {k: e5.embed([r["written"] for r in rs]) for k, rs in self.index.items()} if e5 else {}

    @classmethod
    def load(cls, e5_dir: str | None = None, bank_dir: Path = BANK_DIR, device: str | None = None,
             sources: tuple[str, ...] = ("golden", "langgen")) -> Retriever:
        rows = [json.loads(line) for s in sources for f in sorted(Path(bank_dir).glob(SOURCES[s]))
                for line in open(f, encoding="utf-8")]  # noqa: SIM115
        e5 = E5(e5_dir, device) if e5_dir and Path(e5_dir, "config.json").exists() else None
        return cls(rows, e5)

    @property
    def semantic(self) -> bool:
        return self.e5 is not None

    def sizes(self) -> dict:
        return {f"{p}/{lang}": len(rs) for (p, lang), rs in sorted(self.index.items())}

    def top(self, span: str, pair: str, tag: str | None = None, k: int = K, lang: str | None = None) -> list[tuple[dict, float]]:
        """``lang``: the reading language (None: the pair's own, ``hi`` for hi-en)."""
        key = (pair, lang or pair.split("-")[0])
        rows = self.index.get(key) or []
        if not rows or not span.strip():
            return []
        f1, f2 = self.fz[key]
        s = W_FUZZY * 0.5 * (f1.sims(masked(span)) + f2.sims(layout(span)))
        if self.e5 is not None:
            s = s + W_SEM * (self.emb[key] @ self.e5.embed([span])[0])
        else:
            s = s / W_FUZZY * (W_FUZZY + W_SEM)                   # fuzzy alone on the same scale
        s = s + W_TAG * np.array([tag is not None and r.get("tag") == tag for r in rows], dtype=np.float32)
        words_only = not re.search(r"\d", span) and any(r.get("kind") == "word" for r in rows)
        out, fam, said = [], collections.Counter(), set()
        for i in np.argsort(-s, kind="stable"):
            r = rows[int(i)]
            if words_only and r.get("kind") != "word":
                continue
            if fam[r["family"]] >= PER_FAMILY or r["reading"] in said:
                continue
            fam[r["family"]] += 1
            said.add(r["reading"])
            out.append((r, round(float(s[int(i)]), 4)))
            if len(out) == k:
                break
        return out


HEAD = ("Checked readings of similar written forms in this language. Use them for the wording only (units, joining words, "
        "word order): their numbers are other numbers, so take your span's numbers from its Parts.")
HEAD_WORDS = "Checked readings of similar words in this language, for the wording only."


def block(rows: list[tuple[dict, float]], parts: bool = True) -> str:
    """The lines put before the query, closest last. ``parts``: the query has Parts lines (the ODD prompt)."""
    if not rows:
        return ""
    head = HEAD if parts and any(r.get("kind") != "word" for r, _ in rows) else HEAD_WORDS
    return "\n".join([head] + [f"{r['written']} = {r['reading']}" for r, _ in reversed(rows)])


def from_env(device: str | None = None) -> Retriever:
    """``FB_RET_E5``: the multilingual-e5-small folder (unset: fuzzy only); ``FB_RET_BANK``: the bank folder (default data/);
    ``FB_RET_SOURCES``: comma list, first wins a shared form (default ``golden,langgen``: our bank for hi / ta, langgen for
    every language; a language without a golden file gets langgen alone)."""
    sources = tuple(s.strip() for s in (os.environ.get("FB_RET_SOURCES") or "golden,langgen").split(",") if s.strip())
    return Retriever.load(os.environ.get("FB_RET_E5") or None, Path(os.environ.get("FB_RET_BANK") or BANK_DIR), device, sources)
