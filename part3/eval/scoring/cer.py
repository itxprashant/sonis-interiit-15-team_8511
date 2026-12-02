"""Character error rate as the PS defines it (Evaluation.md, automatic measures): Unicode NFC on both texts, lowercase,
punctuation removed, whitespace collapsed, then character edit distance over the reference length.

The normalisation is the one Part 2 scores with (`part2_cascade/common.py`), so the team reports one CER: punctuation is
every Unicode category P character; marks (matras, virama) and symbols (₹, %) stay. The transcripts come from
`openai/whisper-large-v3` with the language forced to the reply's (bench stage `asr whisper_v3`).
"""
from __future__ import annotations

import re
import unicodedata


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(c for c in s if not unicodedata.category(c).startswith("P"))
    return re.sub(r"\s+", " ", s).strip()


def edits(ref: str, hyp: str) -> int:
    """Levenshtein distance between two strings (unit costs)."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    """Edit distance / reference length after `norm_text`; an empty reference scores 1 if anything was heard, else 0."""
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return float(len(h) > 0)
    return edits(r, h) / len(r)
