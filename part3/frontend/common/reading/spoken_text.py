"""Listener-style text helpers for the rendered, language-tagged string (``<hi>...</hi> <en>...</en>``).

Used by the value scorer (``eval/scoring``) and the synthetic-data builders: strip tags, split spans, normalise words the
way a listener hears them (case, punctuation, nukta, chandrabindu, a few equivalent spellings).
"""
from __future__ import annotations

import itertools
import re
import unicodedata

TAG_RE = re.compile(r"</?(?:hi|en|ta|te)>")
SPAN_RE = re.compile(r"<(hi|en|ta)>([^<>]*)</\1>")
FORMAT_RE = re.compile(r"\s*(?:<(hi|en|ta)>[^<>]+</\1>\s*)+")
EQUIV = {"छः": "छह", "छे": "छह", "रूपये": "रुपये", "रूपए": "रुपए"}


def detag(s: str) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", s)).strip()


def strip_marks(s: str) -> str:
    s = unicodedata.normalize("NFD", s).replace("़", "")       # nukta: हज़ार == हजार
    s = unicodedata.normalize("NFC", s)
    return s.replace("ँ", "ं").replace("‌", "").replace("‍", "")  # ँ == ं


def norm_words(s: str) -> list[str]:
    """Ignore tags, case, punctuation, spacing, nukta and chandrabindu; 'and' is not a word."""
    s = strip_marks(detag(s)).lower().replace("-", " ")
    s = "".join(" " if unicodedata.category(c).startswith("P") or c in "।॥" else c for c in s)
    return [EQUIV.get(w, w) for w in s.split() if w != "and"]


def norm(s: str) -> str:
    return " ".join(norm_words(s))


def contains(out_norm: str, reading: str) -> bool:
    r = norm(reading)
    return bool(r) and f" {r} " in f" {out_norm} "


def char_script(c: str):
    from frontend.common.reading import languages
    native = languages.script_of_char(c)
    if native is not None:
        return native
    if c.isascii() and c.isalpha():
        return "en"
    if c.isalpha():
        return "other"
    return None


def parse_spans(s: str):
    return [(m.group(1), m.group(2), m.start(), m.end()) for m in SPAN_RE.finditer(s)]


def tagged_words(s: str):
    out = []
    for tag, txt, _, _ in parse_spans(s):
        out += [(tag, w) for w in norm_words(txt)]
    return out


def attached_pairs(s: str):
    """(english stem, tamil suffix) pairs written as <en>…stem</en><ta>suffix…</ta> with no space."""
    sp = parse_spans(s)
    pairs = []
    for a, b in itertools.pairwise(sp):
        if a[0] == "en" and b[0] == "ta" and a[3] == b[2]:
            aw, bw = norm_words(a[1]), norm_words(b[1])
            if aw and bw:
                pairs.append((aw[-1], bw[0]))
    return pairs
