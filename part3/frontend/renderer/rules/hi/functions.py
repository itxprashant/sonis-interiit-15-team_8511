"""Python helpers the Hindi readers call by name (declared in language.star with functions(...))."""
from __future__ import annotations

from frontend.common.reading.verbalisers import hindi as HI
from frontend.renderer.engine import engine


def ordinal_fem(n) -> str:
    """The feminine ordinal: चौथी, ग्यारहवीं."""
    w = HI.ordinal(n)
    return engine().table("hi", "ordinal_fem").get(w) or (w[:-2] + "ीं" if w.endswith("वां") else w)


def ordinal_obl(n) -> str:
    """The oblique masculine ordinal before a postposition: दसवें floor से; पहला stays."""
    w = HI.ordinal(n)
    return w if w == "पहला" else HI.ordinal_oblique_word(w)


def part_word(part) -> str:
    """The Hindi word for a part of the day written next to a clock time (raat -> रात, noon -> दोपहर)."""
    return engine().table("hi", "part_word").get(part or "", "")
