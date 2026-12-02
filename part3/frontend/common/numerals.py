"""Number words and month names, as data (frontend/data/numerals.json), built from the reading library's tables.

``tables()`` returns the lists by name and the lookups as functions: ``en_int``, ``hi_int`` (0-101), ``ta_lt100`` (1-99),
``_hi_ord``, ``_ta_ord`` (1-999), ``ta_quantity`` (N.5 / N.25 / N.75 up to 99; KeyError if Tamil has no such word).
"""
from __future__ import annotations

import json
from functools import lru_cache

from shared.paths import FRONTEND_DATA

FILE = FRONTEND_DATA / "numerals.json"
LOOKUPS = ("en_int", "hi_int", "ta_lt100", "_hi_ord", "_ta_ord")


@lru_cache(maxsize=1)
def tables() -> dict:
    t = json.loads(FILE.read_text(encoding="utf-8"))
    out = dict(t)
    for name in LOOKUPS: out[name] = t[name].__getitem__
    quantity = t["ta_quantity"]
    out["ta_quantity"] = lambda x: quantity[f"{float(x)}"]
    return out
