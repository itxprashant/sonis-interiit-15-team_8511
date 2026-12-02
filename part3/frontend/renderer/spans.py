"""The renderer's input: the tagger's spans, as the tagger gives them.

A ``Span`` covers whitespace words ``i .. j-1`` of a reply and carries everything the tagger says about them:

    leaf     the v16 class (docs/components/tags_v5.md): MONEY MEASURE DATETIME RANGE SCORE CARDINAL ORDINAL FRACTION PHONE EMAIL ID
             LETTERS TITLE SHORT NAME, or PLAIN (one span per plain word)
    parent   the family (NUM CODE ABBR NAME; PLAIN for plain words)
    langs    the reading language of every word (en hi ta)
    sub      the context subclass distribution of the span (shared/tags_v7.py ``SUBHEADS``): {"ORDINAL.default": 0.07, "ORDINAL.fem": 0.93}.
             A tagger with no attribute head gives {"<LEAF>.default": 1.0}
    conf     the tagger's confidence per word (CRF marginal), or None when the tagger gives none

Nothing is dropped on the way in: a subclass below any threshold stays in ``sub`` and the readers decide. One adapter
builds spans from what the tagger writes: ``from_labels`` (v16 BIO label strings per word, with ``attr_p`` / ``attrs`` and
``conf`` from labels_tagger.json; also the 14-class gold labels).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from frontend.common import scripts
from shared.tags_v7 import PARENT, SUBHEADS


@dataclass(frozen=True)
class Span:
    i: int
    j: int
    leaf: str
    langs: tuple
    sub: dict = field(default_factory=dict)
    conf: tuple | None = None

    @property
    def parent(self) -> str:
        return PARENT.get(self.leaf, "PLAIN")

    @property
    def lang(self) -> str:
        """The span's reading language: its first word's."""
        return self.langs[0] if self.langs else "en"

    @property
    def attr(self):
        """The most likely context subclass value when it is not the default ("fem", "as_number", "by"), else None."""
        best = max(self.sub.items(), key=lambda kv: kv[1], default=(None, 0.0))[0]
        if not best or best.endswith(".default"):
            return None
        return best.split(".", 1)[1]

    def attr_p(self, value: str) -> float:
        return float(self.sub.get(f"{self.leaf}.{value}", 0.0))


@dataclass(frozen=True)
class Tagging:
    """A tagged reply: its whitespace words, its pair and spans that cover every word in order."""
    words: tuple
    pair: str
    spans: tuple

    def __post_init__(self):
        at = 0
        for s in self.spans:
            assert s.i == at and s.j > s.i, f"spans must cover the words in order: {s} at {at}"
            at = s.j
        assert at == len(self.words), f"spans end at {at}, the reply has {len(self.words)} words"


def _sub(leaf, value=None, p=None):
    """The subclass distribution of a span. The tagger (v7) attaches a value only at probability >= 0.5, so a value with its
    ``p`` is the span's attribute; ``p`` without a value is a guess below the threshold that names nothing, and the span reads
    as the default."""
    if leaf not in SUBHEADS or p is None:
        return {f"{leaf}.{value}": 1.0} if value else {f"{leaf}.default": 1.0}
    if not value:
        return {f"{leaf}.default": 1.0}
    if p <= 0.5:                                                     # a lowered threshold: the value still wins
        return {f"{leaf}.{value}": round(p, 6)}
    return {f"{leaf}.default": round(1.0 - p, 6), f"{leaf}.{value}": round(p, 6)}


_SCORE14 = re.compile(r"(?:[A-Za-z]{1,3}\s*)?(?:\d{1,3}(?:\.\d)?\s*/\s*\d{1,3}|\d{1,3}:(?:\d|[6-9]\d))|\d+-\d+-\d+|\d{1,3}\s*[x×]\s*\d{1,3}")
_LABEL = re.compile(r"^([BIES])-([A-Z]+)\.([a-z]+)(?:~(\w+))?$")


def from_labels(words, labels, pair, attr_p=None, attrs=None, conf=None, v14=False) -> Tagging:
    """v16 (or 14-class) BIO labels per whitespace word -> spans. ``attr_p[k]`` is the probability of the leaf's
    non-default subclass at word k (labels_tagger.json ``attr_p``), ``attrs[k]`` the subclass the tagger emitted (``~fem``
    on a label is read too). ``v14``: map the 14-class gold labels onto v16 (ABBREVIATION -> TITLE before a NAME, else
    SHORT)."""
    words, labels = list(words), list(labels)
    assert len(words) == len(labels), (len(words), len(labels))
    plain_labels = scripts.label_set()                              # the registry languages, upper case
    out, k = [], 0
    while k < len(labels):
        m = _LABEL.match(labels[k])
        if not m:                                                     # a plain word: HI EN TA (or PLAIN / O)
            lang = labels[k].lower() if labels[k] in plain_labels else scripts.of_pair(pair)
            out.append(Span(k, k + 1, "PLAIN", (lang,), {}, (conf[k],) if conf else None))
            k += 1
            continue
        _, leaf, lang, tilde = m.groups()
        j = k + 1
        while j < len(labels):
            mj = _LABEL.match(labels[j])
            if not mj or mj.group(2) != leaf:
                break
            cont = mj.group(1) in ("I", "E") or (leaf == "RANGE" and mj.group(3) != _LABEL.match(labels[j - 1]).group(3))
            if not cont:                                              # a RANGE switching language mid-way stays one span
                break
            j += 1
        langs = tuple(_LABEL.match(labels[x]).group(3) for x in range(k, j))
        if v14 and leaf == "CARDINAL" and _SCORE14.fullmatch(" ".join(words[k:j]).strip(".,;:!?")):
            leaf = "SCORE"                              # the gold 14-class set had no SCORE: score-shaped numbers move
        if v14 and leaf == "ABBREVIATION":
            nxt = _LABEL.match(labels[j]) if j < len(labels) else None
            leaf = "TITLE" if nxt and nxt.group(2) == "NAME" else "SHORT"
        value = tilde or next((a for a in (attrs or [None] * len(words))[k:j] if a), None)
        p = None
        if attr_p is not None:
            ps = [x for x in attr_p[k:j] if x is not None]
            p = max(ps) if ps else None
        if value and p is None:
            p = 1.0
        out.append(Span(k, j, leaf, langs, _sub(leaf, value, p), tuple(conf[k:j]) if conf else None))
        k = j
    return Tagging(tuple(words), pair, tuple(out))
