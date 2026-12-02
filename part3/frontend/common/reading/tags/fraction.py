"""FRACTION: a fraction on its own. Spec: ``{"type": "num", "n": 2.5, "fr": [whole, numerator, denominator]}``.

Written forms read: ½ · ¼ · ¾ · ⅓ · ⅔ · 1½ · 1/2 · 3/4 · 2 1/2. Readings use the idiomatic words where they exist
(आधा, पाव, पौन, डेढ़, ढाई, साढ़े; அரை, கால், முக்கால்; half, quarter, three quarters), else 'two by three' / दो बटा तीन / மூன்றில் இரண்டு.
"""
from __future__ import annotations

from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI

GLYPHS = {"½": (1, 2), "¼": (1, 4), "¾": (3, 4), "⅓": (1, 3), "⅔": (2, 3)}
GLYPH_RE = r"\d{0,3}[½¼¾⅓⅔]"


def parse(tt: str):
    """A fraction spec, or None: the ``fraction`` sub-chain of NUM rules (``rules/common/FRACTION.star``)."""
    from frontend.common.reading.rulebook import rulebook
    return rulebook().run_stage("NUM", "fraction", tt)


def reading(w, a, b, lang):
    """The fraction w a/b in ``lang`` (``languages/<lang>/read.fraction``)."""
    from frontend.common.reading import languages
    return languages.get(lang).read.fraction(w, a, b)


def accepted(f):
    w, a, b = f["fr"]
    out = [(f"{EN.cardinal(w)} and " if w else "") + f"{EN.cardinal(a)} by {EN.cardinal(b)}",
           (f"{EN.cardinal(w)} " if w else "") + f"{EN.cardinal(a)} upon {EN.cardinal(b)}"]
    if not w and b in (3, 4) and a < b:
        out += [f"{HI.cardinal(a)} " + ("तिहाई" if b == 3 else "चौथाई"), f"{HI.cardinal(a)} बटा {HI.cardinal(b)}"]
        out += ["पौन"] if (a, b) == (3, 4) else ["पाव"] if (a, b) == (1, 4) else []
    if (a, b) == (1, 2) and not w:
        out += ["half", "आधी", "one half", "a half"]
    return out
