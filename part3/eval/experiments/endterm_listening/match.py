"""Auto-match of a typed answer against the accepted readings (PS 4.6: same words in the same order; script, spelling,
spacing and punctuation do not matter).

Normalisation: NFC, lowercase, then every punctuation, symbol, separator, control and format character dropped (so spacing and
the zero-width joiners go). Two answers match when the normalised strings are equal. Equal strings are in one script, so
nothing is compared across scripts and nothing is transliterated. A spelling variant, a number written as digits or a reading
in another script is not auto-matched: it goes to the adjudicator."""
from __future__ import annotations

import unicodedata


def normalise(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PSZC")


def auto_match(typed: str, readings: list[str]) -> str | None:
    """The first accepted reading equal to `typed` after normalisation, else None (an empty answer never matches)."""
    t = normalise(typed)
    if not t:
        return None
    return next((r for r in readings if normalise(r) == t), None)
