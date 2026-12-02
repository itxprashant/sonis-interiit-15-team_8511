"""Symmetric Devanagari normalisation used by the spelling rules and the ByT5 change cap (copied unchanged from
the 490 h pipeline). Apply the same function to reference and hypothesis.
Apply the same function to reference and hypothesis.
  strip_tags    - Rime baseline recipe: drop [unintelligible]-style tags, <>/[] tags (keep words), {...} text, "--"
  norm_light    - NFC, zero-width removal, punctuation/danda removal, digit unification, whitespace
  norm_aggressive - light + nukta removal + chandrabindu->anusvara + a few spelling unifications
"""
import re
import unicodedata

NUKTA = "़"
ZW = re.compile("[​‌‍﻿]")
DROP_TAG = re.compile(r"[\[<]\s*(unintelligible|inaudible|unknown_segment)[^\]>]*[\]>]", re.I)
BRACES = re.compile(r"\{[^}]*\}")
TAG_CHARS = re.compile(r"[\[\]<>]")
PUNCT = re.compile(r"[।॥,.!?;:\"'()\[\]{}< >\-_/\\|…“”‘’~*+=]")
DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
SPACE = re.compile(r"\s+")

# Single-codepoint nukta forms decompose under NFD, so removing NUKTA after NFD unifies them.
AGGRESSIVE_MAP = {
    "ँ": "ं",  # chandrabindu -> anusvara
    "ॅ": "े",  # candra-e matra -> e
    "ॉ": "ो",  # candra-o matra -> o
    "ॲ": "अ",  # candra-a -> a
}


def strip_tags(s: str) -> str:
    s = DROP_TAG.sub(" ", s)
    s = BRACES.sub(" ", s)
    s = s.replace("--", " ")
    return TAG_CHARS.sub("", s)


def norm_light(s: str) -> str:
    s = strip_tags(unicodedata.normalize("NFC", s))
    s = ZW.sub("", s)
    s = PUNCT.sub(" ", s)
    s = s.translate(DEV_DIGITS)
    return SPACE.sub(" ", s).strip()


def norm_aggressive(s: str) -> str:
    s = unicodedata.normalize("NFD", norm_light(s))
    s = s.replace(NUKTA, "")
    for a, b in AGGRESSIVE_MAP.items():
        s = s.replace(a, b)
    return unicodedata.normalize("NFC", s)


FOLD = str.maketrans({"ं": None, "ँ": None, "ी": "ि", "ू": "ु",
                      "ई": "इ", "ऊ": "उ", "ै": "े", "ौ": "ो",
                      "ऐ": "ए", "औ": "ओ", "ऽ": None, "॒": None})


def norm_fold(s: str) -> str:
    """Metric-only skeleton fold (OIWER-approx): also drops nasal marks and unifies vowel length.
    Over-permissive by design; never optimise a model against this alone."""
    return norm_aggressive(s).translate(FOLD).replace("ङ", "न")


LEVELS = {"raw": lambda s: s, "light": norm_light, "aggressive": norm_aggressive, "fold": norm_fold}
