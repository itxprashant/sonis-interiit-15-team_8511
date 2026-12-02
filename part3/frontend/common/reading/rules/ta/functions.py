"""Python helpers the Tamil rule expressions call by name (declared in ``language.star`` with ``functions(...)``).

They hold the parts of a Tamil reading that are easier to write in Python than in a rule expression: decimal arithmetic on
scaled amounts, the clock-hour word lists, and digit spelling for codes.
"""
from __future__ import annotations

from decimal import Decimal

from frontend.common.reading import tables
from frontend.common.reading.verbalisers import tamil as TA


def hour_word(h):
    """The hour as said before மணி: ஒரு மணி, not ஒன்று மணி."""
    return TA.HOUR[h]


def half_hour_word(h):
    """Half past: நான்கரை."""
    return TA.HALF_HOUR[h]


def whole_scaled(v, scale):
    """₹3.25 cr as a whole number of rupees (32500000) when the decimal is not a half and has at most two places; else None."""
    if scale not in ("lakh", "crore") or v == int(v) or v * 2 == int(v * 2):
        return None
    whole = Decimal(str(v)) * (10 ** 5 if scale == "lakh" else 10 ** 7)
    if whole == int(whole) and -Decimal(str(v)).as_tuple().exponent <= 2:
        return int(whole)
    return None


def foreign_amount(spec):
    """A foreign amount in Tamil, None when the table has no Tamil word for the currency (the reader then uses English)."""
    main, subw, _ = tables.currency_extra()[spec["cur"]]
    main, sc, sub = spec.get("cur_word") or main, spec.get("scale"), spec.get("sub") or 0
    if not main or (sub and not subw):
        return None
    num = "ஒரு" if spec["v"] == 1 else TA.quantity(spec["v"])[0] if sc else \
        TA.cardinal_intl(int(spec["v"])) if spec["v"] >= 10 ** 6 else TA.cardinal(int(spec["v"]))   # millions: 3 of 4 gold
    out = f"{num}{' ' + tables.scale_word(sc, 'ta') if sc else ''} {main}" if spec["v"] or not sub else ""
    return f"{out} {TA.cardinal(sub)} {subw}".strip() if sub else out


def spell_code_tamil(s, groups=None):
    """A code with Tamil digit words, letters spelled."""
    from frontend.common.reading.tags import identifier
    return identifier.spell(s, groups, digit=lambda d: TA.DIGIT[d])
