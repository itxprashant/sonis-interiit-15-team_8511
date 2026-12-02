"""Abbreviation lexicon: titles with expansions per language, and acronyms with a reading policy.

Files (frontend/data/): ``titles.tsv`` (surface, lang, expansion, cost, note), ``acronyms.tsv``
(token, reading in {spelled, word, either}, word_form, domain, note), ``acronym_stats.tsv`` (mined caps/lower counts).
"""
from __future__ import annotations

import collections
from functools import cache

from shared.paths import FRONTEND_DATA as DIR

READINGS = {"spelled", "word", "either"}


def _rows(name: str):
    """Rows of a headerless table, then the rows of its per-language overlay files (``data/lang/<code>/<name>``; a later row of the
    same key wins in ``acronyms``)."""
    for path in [DIR / name, *sorted((DIR / "lang").glob(f"*/{name}"))]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                yield line.split("\t")


@cache
def titles() -> dict[tuple[str, str], list[tuple[str, float]]]:
    """(surface, lang) -> [(expansion, cost)] best first. Equal costs are a tie for the context scorer."""
    out = collections.defaultdict(list)
    for surface, lang, expansion, cost, *_ in _rows("titles.tsv"):
        out[(surface, lang)].append((expansion, float(cost)))
    return {k: sorted(v, key=lambda x: x[1]) for k, v in out.items()}


@cache
def acronyms() -> dict[str, dict]:
    return {r[0]: {"reading": r[1], "word_form": r[2], "domain": r[3], "note": r[4] if len(r) > 4 else ""} for r in _rows("acronyms.tsv")}


@cache
def stats() -> dict[str, dict]:
    return {r[0]: {"caps": int(r[1]), "lower": int(r[2]), "ratio": float(r[3]), "gold_letters": int(r[4])} for r in _rows("acronym_stats.tsv")}


def is_shouted_word(token: str, min_lower: int = 50) -> bool:
    """All-caps token whose lowercase form is a common word in the pool (AAPKA, HAI, PLEASE): not an acronym."""
    s = stats().get(token.strip(".").upper())
    return bool(s and s["lower"] >= min_lower and s["ratio"] < 0.2)
