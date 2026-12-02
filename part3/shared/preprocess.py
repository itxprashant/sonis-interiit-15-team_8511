"""Input folding that is not a semiotic class.

Devanagari digits (Hindi, Bhojpuri) and Tamil digits are the same numbers as
ASCII. Indian grouping commas (1,00,000) are a parse of CARDINAL, MONEY, and
MEASURE, not a class of their own.
"""

from __future__ import annotations

_DEVANAGARI = "०१२३४५६७८९"
_TAMIL = "௦௧௨௩௪௫௬௭௮௯"
_ASCII = "0123456789"

_TO_ASCII = str.maketrans(_DEVANAGARI + _TAMIL, _ASCII + _ASCII)


def fold_native_digits(text: str) -> str:
    """Map Devanagari and Tamil digits to ASCII. Leave every other character."""
    return text.translate(_TO_ASCII)
