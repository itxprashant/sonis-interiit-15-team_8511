"""Solidified, sub-millisecond fuzzy bank retrieval for the E4B fallback (no embedding model, zero GPU VRAM).

    r = FuzzyRetriever.load()
    rows = r.rows_for(req)                          # [(bank row, score)], best first
    text = block(rows, parts=True)                  # lines prepended to the last user turn, closest last

Two audited sources in ``fallback_retrieval/data/`` (zero eval-set surfaces):
* ``golden_<code>.jsonl``: checked hi/ta/en readings of tricky forms
* ``bank_<code>.jsonl``: langgen questionnaire voted answers (golden wins a shared form)

Scoring (identical math to dense char 1-4-gram TF-IDF, accelerated via inverted-index sparse column accumulation):
    fuzzy = 0.5 * (cos_tfidf(masked(span)) + cos_tfidf(layout(span)))
    score = fuzzy + (0.30 if row["tag"] == tag else 0.0)
Rows with ``fuzzy < min_sim`` (default 0.12) are filtered out so unrelated rows never pollute the prompt.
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
SOURCES = {"langgen": "bank_*.jsonl", "golden": "golden_*.jsonl"}

W_TAG = 0.30
K = 6                                   # rows shown for a span with a digit
K_WORDS = 4                             # rows shown for a word span (no digit)
PER_FAMILY = 3
MIN_SIM = 0.12                          # drop unrelated noise rows (e.g. "First" -> weekday names)

_RE_DIGIT = re.compile(r"\d")
_RE_DIGITS = re.compile(r"\d+")
_RE_UPPER = re.compile(r"[A-Z]+")
_RE_LOWER = re.compile(r"[a-z]+")


def masked(s: str) -> str:
    return " ".join(_RE_DIGIT.sub("0", s).split())


def layout(s: str) -> str:
    s = _RE_DIGITS.sub("0", s.strip())
    s = _RE_UPPER.sub("A", s)
    return " ".join(_RE_LOWER.sub("a", s).split())


def _gram_counts(text: str, lo: int = 1, hi: int = 4) -> dict[str, int]:
    counts: dict[str, int] = {}
    for w in text.split():
        pw = f" {w} "
        Lw = len(pw)
        for k in range(lo, hi + 1):
            end = Lw - k + 1
            for i in range(end):
                g = pw[i:i + k]
                counts[g] = counts.get(g, 0) + 1
    return counts


class FastCharTfidf:
    """Character 1-4-gram TF-IDF (sublinear tf, smooth idf, l2 rows) with inverted-index sparse dot product.

    Mathematically identical to dense ``X @ v`` but touches only the ~15-35 active query n-grams (~0.015 ms/query).
    """

    def __init__(self, texts: list[str], n: tuple[int, int] = (1, 4)):
        self.n = n
        self.n_rows = len(texts)
        self._zeros = np.zeros(self.n_rows, dtype=np.float32)
        if not texts:
            self.vocab: dict[str, int] = {}
            self.cols: dict[str, tuple[float, np.ndarray]] = {}
            return

        lo, hi = n
        row_counts = [_gram_counts(t, lo, hi) for t in texts]
        df: dict[str, int] = {}
        for rc in row_counts:
            for g in rc:
                df[g] = df.get(g, 0) + 1

        N = self.n_rows
        idf_map = {g: float(math.log((1.0 + N) / (1.0 + c)) + 1.0) for g, c in df.items()}
        self.vocab = {g: i for i, g in enumerate(sorted(df))}

        # Build L2-normalized per-row weights, then store compact contiguous column vectors per n-gram
        col_lists: dict[str, np.ndarray] = {}
        for r_i, rc in enumerate(row_counts):
            if not rc:
                continue
            weights: list[tuple[str, float]] = []
            norm_sq = 0.0
            for g, cnt in rc.items():
                w = (1.0 + math.log(cnt)) * idf_map[g]
                weights.append((g, w))
                norm_sq += w * w
            if norm_sq <= 0.0:
                continue
            inv_norm = 1.0 / math.sqrt(norm_sq)
            for g, w in weights:
                arr = col_lists.get(g)
                if arr is None:
                    arr = np.zeros(N, dtype=np.float32)
                    col_lists[g] = arr
                arr[r_i] = w * inv_norm

        self.cols: dict[str, tuple[float, np.ndarray]] = {g: (idf_map[g], arr) for g, arr in col_lists.items()}

    def sims(self, text: str) -> np.ndarray:
        if self.n_rows == 0 or not self.cols:
            return self._zeros
        lo, hi = self.n
        counts = _gram_counts(text, lo, hi)
        if not counts:
            return self._zeros
        scores = np.zeros(self.n_rows, dtype=np.float32)
        norm_sq = 0.0
        cols = self.cols
        for g, cnt in counts.items():
            entry = cols.get(g)
            if entry is None:
                continue
            idf_g, col_vec = entry
            w = (1.0 + math.log(cnt)) * idf_g
            scores += w * col_vec
            norm_sq += w * w
        if norm_sq > 0.0:
            scores *= float(1.0 / math.sqrt(norm_sq))
        return scores


class _Bucket:
    __slots__ = ("rows", "f1", "f2", "tag_vecs", "has_words", "is_word", "families", "readings")

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.f1 = FastCharTfidf([masked(r["written"]) for r in rows])
        self.f2 = FastCharTfidf([layout(r["written"]) for r in rows])
        self.is_word = tuple(r.get("kind") == "word" for r in rows)
        self.has_words = any(self.is_word)
        self.families = tuple(r["family"] for r in rows)
        self.readings = tuple(r["reading"] for r in rows)
        tags = {r.get("tag") for r in rows if r.get("tag")}
        self.tag_vecs = {
            t: np.array([W_TAG if r.get("tag") == t else 0.0 for r in rows], dtype=np.float32)
            for t in tags
        }


class FuzzyRetriever:
    """Fast, solidified fuzzy bank retriever indexed by ``(pair, reading_lang)``."""

    def __init__(self, rows: list[dict], *, min_sim: float = MIN_SIM):
        self.min_sim = float(min_sim)
        self.by_pair: dict[str, list[dict]] = collections.defaultdict(list)
        self.index: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        seen: set[tuple[str, str, str]] = set()
        for r in rows:
            key = (r["pair"], r["lang"], r["written"].strip())
            if key in seen:
                continue
            seen.add(key)
            self.by_pair[r["pair"]].append(r)
            self.index[(r["pair"], r["lang"])].append(r)
        self._buckets = {k: _Bucket(rs) for k, rs in self.index.items()}
        self._cache: dict[tuple, list[tuple[dict, float]]] = {}

    @classmethod
    def load(cls, bank_dir: str | Path | None = None, *,
             sources: tuple[str, ...] = ("golden", "langgen"),
             min_sim: float = MIN_SIM) -> "FuzzyRetriever":
        d = Path(bank_dir or os.environ.get("FB_RET_BANK") or BANK_DIR)
        rows = []
        for s in sources:
            for f in sorted(d.glob(SOURCES[s])):
                with open(f, encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            rows.append(json.loads(line))
        return cls(rows, min_sim=min_sim)

    @classmethod
    def from_env(cls) -> "FuzzyRetriever":
        raw_src = os.environ.get("FB_RET_SOURCES") or "golden,langgen"
        sources = tuple(s.strip() for s in raw_src.split(",") if s.strip())
        min_sim = float(os.environ.get("FB_RET_MIN_SIM", str(MIN_SIM)))
        return cls.load(os.environ.get("FB_RET_BANK") or BANK_DIR, sources=sources, min_sim=min_sim)

    @property
    def semantic(self) -> bool:
        return False

    def sizes(self) -> dict[str, int]:
        return {f"{p}/{lang}": len(rs) for (p, lang), rs in sorted(self.index.items())}

    def top(self, span: str, pair: str, tag: str | None = None, k: int = K,
            lang: str | None = None) -> list[tuple[dict, float]]:
        """Top-k bank rows for ``span`` in ``(pair, lang or pair[:2])``, filtered by ``min_sim`` and family diversity."""
        span_s = span.strip()
        if not span_s:
            return []
        rlang = lang or pair.split("-")[0]
        ckey = (pair, rlang, span_s, tag, k)
        cached = self._cache.get(ckey)
        if cached is not None:
            return cached

        bucket = self._buckets.get((pair, rlang))
        if bucket is None:
            return []

        fz = 0.5 * (bucket.f1.sims(masked(span_s)) + bucket.f2.sims(layout(span_s)))
        tag_vec = bucket.tag_vecs.get(tag) if tag else None
        s = fz + tag_vec if tag_vec is not None else fz

        words_only = (not _RE_DIGIT.search(span_s)) and bucket.has_words
        min_sim = self.min_sim
        rows = bucket.rows
        is_word = bucket.is_word
        families = bucket.families
        readings = bucket.readings

        out: list[tuple[dict, float]] = []
        fam_cnt: dict[str, int] = {}
        said: set[str] = set()
        for idx in np.argsort(-s, kind="stable"):
            i = int(idx)
            if float(fz[i]) < min_sim:
                continue
            if words_only and not is_word[i]:
                continue
            fam = families[i]
            if fam_cnt.get(fam, 0) >= PER_FAMILY:
                continue
            rd = readings[i]
            if rd in said:
                continue
            fam_cnt[fam] = fam_cnt.get(fam, 0) + 1
            said.add(rd)
            out.append((rows[i], round(float(s[i]), 4)))
            if len(out) == k:
                break

        if len(self._cache) >= 4096:
            self._cache.clear()
        self._cache[ckey] = out
        return out

    def rows_for(self, req: dict, k: int = K) -> list[tuple[dict, float]]:
        """Retrieve relevant bank rows for a fallback request (skips LETTERS and bare English words)."""
        pair = req["pair"]
        if pair not in self.by_pair:
            return []
        lang = req.get("lang") or req.get("lang_hint")
        tag = req.get("tag") or req.get("hint")
        span = " ".join(req["words"][req["start"]:req["end"]])
        has_digit = bool(_RE_DIGIT.search(span))
        if tag == "LETTERS" or (lang == "en" and not has_digit):
            return []
        k_eff = k if has_digit else min(k, K_WORDS)
        return self.top(span, pair, tag, k_eff, lang=lang)


HEAD = (
    "Checked readings of similar written forms in this language. Use them for the wording only (units, joining words, "
    "word order): their numbers are other numbers, so take your span's numbers from its Parts."
)
HEAD_WORDS = "Checked readings of similar words in this language, for the wording only."


def block(rows: list[tuple[dict, float]], parts: bool = True) -> str:
    """Format retrieved rows to prepend to the last user turn, closest last."""
    if not rows:
        return ""
    head = HEAD if parts and any(r.get("kind") != "word" for r, _ in rows) else HEAD_WORDS
    return "\n".join([head] + [f"{r['written']} = {r['reading']}" for r, _ in reversed(rows)])
