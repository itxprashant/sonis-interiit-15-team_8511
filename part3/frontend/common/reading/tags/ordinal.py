"""ORDINAL: a rank with an ordinal ending. Spec: ``{"type": "num", "n": 3, "ord": True}``.

Written forms read: 1st · 21st · 3rd · 10वां · 21वीं · 3வது · 10ஆம் · 5 - th. Day ordinals inside a date are DATETIME (``dates``).
Readings: ``languages/<lang>/read.ordinal``; Hindi gender / case agreement: ``languages/hindi/context.py``.
"""
from __future__ import annotations

from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA


def accepted(f):
    n = f["n"]
    return [HI.ordinal(n), EN.ordinal(int(n)), TA.ordinal(n), HI.cardinal(int(n)), EN.cardinal(int(n))]
