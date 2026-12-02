"""``parse_fact(kind, text)``: the written form of a fact -> its value ("spec"), or None when no rule reads it.

``kind`` is the reader kind the span was routed to (``AMT TIME DATE NUM PCT ID UPI``; see ``render.py`` for how the 14
tagger tags choose kinds). The rules themselves are declared in the rulebook (``rules/common/<CLASS>.star`` and, for a
language's own written shapes, ``rules/<lang>/<CLASS>.star``), each with a kind and a stage; this module runs the stages in
order and owns the text rewrites shared by every kind:

1. ``pre_clean`` (native digits, dashes, zero-width characters);
2. Hindi fraction words (``saade 4`` -> 4.5, ``dedh lakh`` -> 1.5 lakh) and a leading minus;
3. stage ``pre``: shapes found by the red-team rounds, tried first;
4. stage ``strict``: the original formats, tried on the raw text, then on the cleaned text;
5. stage ``more``: ranges, per-unit, native words, ISO dates ...

A spec is a dict with ``type`` in {amount, time, date, num, pct, id, upi, name, abbr} and the value fields documented in
``readings.py``.
"""
from __future__ import annotations

import re

from frontend.common.reading import tables
from frontend.common.reading.languages import cues
from frontend.common.reading.tokens import pre_clean

NUM_P = r"\d[\d,]*(?:\.\d+)?"
# what joins the two ends of a range (glued joiners first, then dashes, then words; languages/cues.py)
RANGE_WORD = rf"(?:{cues.alt('range_joiner_glued')}|-|–|—|{cues.alt('range_joiner')})"
RANGE_SEP = rf"\s*{RANGE_WORD}\s*"
RANGE_CLOSE = rf"\s*(?:{cues.alt('range_close')})$"                 # what closes one: 3 pm se 5 pm tak
KINDS = ("AMT", "TIME", "DATE", "NUM", "PCT", "ID", "UPI")
# spec keys beyond the base value: a spec carrying any of them takes the extended reading path in readings.py
EXTENDED_KEYS = ("to", "per", "ord", "to_h", "to_d", "by", "fr", "unit", "neg", "plus", "ussd", "year", "to_y", "decade", "scale_w", "until", "each")
CURRENCY_TAIL = rf"(?:{cues.alt('currency_tail')})"
CURRENCY_HEAD = rf"(?:₹|{cues.alt('currency_head')})"


def _alternation(words) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


def scale_regex(which: str) -> str:
    """Alternation of scale words: 'amount' (compound amounts) or 'number' (after a bare number)."""
    amount, number, _ = tables.scale_words()
    return _alternation(amount if which == "amount" else number)


def native_to_en(t: str) -> str:
    """Native / romanised scale, currency, percent and clock words -> the English spellings the strict parsers know
    (case-insensitive): '2.5 लाख रुपये' -> '2.5 lakh rupees', '4 மணிக்கு' -> '4 baje'."""
    _, _, rewrite = tables.scale_words()
    cues = tables.native_cue_words()
    for w in sorted(rewrite, key=len, reverse=True):
        t = re.sub(rf"(?<=[\d\s]){re.escape(w)}(?!\w)", f" {rewrite[w]}", t, flags=re.IGNORECASE)
    for w in sorted(cues["currency"], key=len, reverse=True):
        t = re.sub(re.escape(w), " rupees ", t, flags=re.IGNORECASE)
    for w in cues["percent"]:
        t = re.sub(re.escape(w), " percent ", t, flags=re.IGNORECASE)
    for w in cues["time"]:
        t = re.sub(rf"\s*{re.escape(w)}", " baje", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip()


def fraction_words_to_number(t: str) -> str:
    """'saade 4' -> '4.5', 'paune 2' -> '1.75', 'dedh' -> '1.5' (stand-alone words only before a scale / currency / clock word)."""
    with_num, alone = tables.fraction_words()

    def rep(m):
        v = int(m.group(2)) + with_num[m.group(1).lower()]
        return (str(int(v)) if v.is_integer() else str(v)) + m.group(3)

    t = re.sub(rf"(?i)(?<![\w])({_alternation(with_num)})\s+(\d{{1,3}})(?![\d.:])(\s*)", rep, t)
    return re.sub(rf"(?i)(?<![\w])({_alternation(alone)})(?=\s+(?:{scale_regex('amount')}|baje|bje|बजे|{CURRENCY_TAIL})\b)",
                  lambda m: str(alone[m.group(1).lower()]), t)


def fraction_words_to_clock(t: str) -> str:
    """'saade 4 baje' -> '4:30 baje', 'paune 5' -> '4:45', 'sawa 11 am' -> '11:15 am', 'dedh baje' -> '1:30 baje'."""
    with_num, alone = tables.fraction_words()

    def rep(m):
        v = with_num[m.group(1).lower()]
        h = int(m.group(2))
        h, mi = (h - 1 if v < 0 else h), {0.5: 30, 0.25: 15, -0.25: 45}[v]
        if v < 0 and h == 0:
            h = 12
        return f"{h}:{mi:02d}" + m.group(3)

    t = re.sub(rf"(?i)(?<![\w])({_alternation(with_num)})\s+(\d{{1,2}})(?![\d.:])(\s*)", rep, t)
    return re.sub(rf"(?i)(?<![\w])({_alternation(alone)})(?=\s+(?:baje|bje|बजे)\b)",
                  lambda m: {1.5: "1:30", 2.5: "2:30"}[alone[m.group(1).lower()]], t)


def _stage(kind: str, stage: str, text: str):
    """Run one stage of a kind's parse rules (rules/common/<CLASS>.star and rules/<lang>/<CLASS>.star)."""
    from frontend.common.reading.rulebook import rulebook
    return rulebook().run_stage(kind, stage, text)


def parse_strict(kind: str, text: str):
    """The strict formats of a kind (stage ``strict``), on the text as written."""
    try:
        return _stage(kind, "strict", text.strip())
    except (ValueError, IndexError):
        return None


def parse_extended(kind: str, text: str):
    """Strict formats first (raw text, then cleaned text), then the kind's extended formats (stage ``more``) on the
    cleaned text."""
    spec = parse_strict(kind, text)
    if spec is not None:
        return spec
    t = pre_clean(text)
    if t != text.strip():
        spec = parse_strict(kind, t)
        if spec is not None:
            return spec
    try:
        return _stage(kind, "more", t)
    except (ValueError, IndexError, KeyError):
        return None


def parse_fact(kind: str, text: str):
    """Written fact -> spec (or None). ``kind`` in KINDS."""
    if kind not in KINDS:
        return None
    t = pre_clean(text)
    if kind in ("AMT", "TIME", "NUM"):
        t2 = fraction_words_to_clock(t) if kind == "TIME" else fraction_words_to_number(t)
        if t2 != t:
            spec = parse_fact(kind, t2)
            if spec:
                return spec
    if kind in ("NUM", "PCT", "AMT") and re.match(r"^[-−]\s*\S", t) and not re.match(r"^-\s*[₹$€£]", t):   # -2.3%, -5°C, -0.8
        inner = parse_fact(kind, t[1:].strip())
        if inner and inner["type"] in ("num", "pct", "amount") and not inner.get("to"):
            return dict(inner, neg=True)
    spec = _stage(kind, "pre", t)
    if spec is not None:
        return spec
    return parse_extended(kind, text)
