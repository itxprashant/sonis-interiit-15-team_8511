"""The words of a spoken reply, the mark after each word, and the groups no phrase may be cut inside.

The bridge starts from Part 3's spoken text. What it needs beyond the string:

    mark       the source mark after a word: ``none``, ``minor`` (comma class) or ``major`` (sentence end). Read from the
               punctuation the renderer left on the word; line breaks are not available (the renderer's ``detag`` folds them)
    groups     protected groups: the words of one span the renderer read (a fact, a name, a short form, a spelled code). A
               cut never falls inside one
    glue       a Tamil / Hindi ending the source wrote onto its stem (``OTP|க்கு``). The renderer's tagged text keeps the
               abutting language spans; ``joined`` text writes them with no space

Three ways in, from least to most information:

    from_text(spoken)              a plain string: marks from punctuation, no groups, no glue
    from_render(trace, spoken)     the span renderer's ``trace`` (``render.render(..., trace=trace)``): ``tagged`` gives the glue,
                                   ``rendered`` (one record per fact span: leaf, spoken ``text``) gives the groups
    as_reply(x)                    a string, a ``Reply`` or a trace mapping -> ``Reply``

Nothing here changes a word: ``Reply.text()`` has the same words, in the same order, as the string it was built from (glue
only removes the space between a stem and its ending).
"""
from __future__ import annotations

import dataclasses
import itertools
import re
import unicodedata
from collections.abc import Mapping

MAJOR = set(".!?।…")                          # a sentence can end here
OPENING = set("([{\"'“‘")
CLOSING = set(")]}\"'”’")
SPELLED_LEAVES = {"ID", "EMAIL", "LETTERS"}   # leaves the renderer says symbol by symbol (``K L K, zero nine``)
from frontend.common.scripts import (
    CODES_RE as _CODES_RE,  # every language tag the renderer writes (te, bho too)
)

_SPAN = re.compile(r"<(" + _CODES_RE + r")>(.*?)</\1>", re.DOTALL)
_TAG = re.compile(r"</?(?:" + _CODES_RE + r")>")


def detag(tagged: str) -> str:
    """The renderer's ``detag``: language tags out, white space folded."""
    return re.sub(r"\s+", " ", _TAG.sub(" ", tagged)).strip()


def _is_mark(c: str) -> bool:
    return c == "।" or unicodedata.category(c)[0] in "PS"


def split_marks(token: str) -> tuple[str, str, str]:
    """'(ரூபாய்),' -> ('(', 'ரூபாய்', '),'): marks before, the word, marks after."""
    a, b = 0, len(token)
    while a < b and _is_mark(token[a]):
        a += 1
    while b > a and _is_mark(token[b - 1]):
        b -= 1
    return token[:a], token[a:b], token[b:]


def strength(marks: str) -> str:
    """``major`` when a sentence mark is in ``marks``, ``minor`` when any other mark is (brackets and quotes alone are not a
    boundary), else ``none``."""
    if set(marks) & MAJOR:
        return "major"
    return "minor" if any(c not in OPENING | CLOSING and not c.isspace() for c in marks) else "none"


def letters(text: str) -> str:
    """The letters and digits of a text in order: equal for two texts that differ only in spacing and marks."""
    return "".join(c for c in unicodedata.normalize("NFC", text) if not c.isspace() and not _is_mark(c))


@dataclasses.dataclass(frozen=True)
class Token:
    text: str                 # as written, with its marks
    lead: str
    core: str                 # '' when the token is only marks (a dash)
    trail: str
    glued: bool = False       # written onto the token before it (no space)
    group: int | None = None  # protected group (an index into ``Reply.group_kinds``)


@dataclasses.dataclass(frozen=True)
class Boundary:
    """The place between two consecutive spoken words (mark-only tokens belong to the boundary)."""
    index: int                # position among the reply's word boundaries: after word ``index``
    left: int                 # token index of the word before
    right: int                # token index of the word after
    in_group: bool            # both words are in one protected group
    glued: bool               # the right word is written onto the left one
    mark: str                 # none | minor | major


@dataclasses.dataclass(frozen=True)
class Reply:
    tokens: tuple[Token, ...]
    group_kinds: tuple[str, ...] = ()     # per group: "fact" | "name" | "code"
    source: str = "text"                  # "text" or "render": what the groups and glue came from
    unlocated: int = 0                    # renderer records whose words were not found in the spoken text (left unprotected)

    def words(self) -> list[int]:
        """Token indices of the spoken words."""
        return [i for i, t in enumerate(self.tokens) if t.core]

    def text(self, joined: bool = True) -> str:
        out = ""
        for k, t in enumerate(self.tokens):
            out += ("" if not k or (joined and t.glued) else " ") + t.text
        return out

    def boundaries(self) -> list[Boundary]:
        ws, out = self.words(), []
        for n, (a, b) in enumerate(itertools.pairwise(ws)):
            ta, tb = self.tokens[a], self.tokens[b]
            marks = ta.trail + "".join(t.text for t in self.tokens[a + 1:b]) + tb.lead
            out.append(Boundary(index=n, left=a, right=b, in_group=ta.group is not None and ta.group == tb.group,
                                glued=tb.glued, mark=strength(marks)))
        return out

    def is_spelled(self, token: Token) -> bool:
        return token.group is not None and self.group_kinds[token.group] == "code"


def from_text(spoken: str) -> Reply:
    """A plain string: marks from punctuation, no groups, no glue."""
    tokens = []
    for w in spoken.split():
        lead, core, trail = split_marks(w)
        tokens.append(Token(text=w, lead=lead, core=core, trail=trail))
    return Reply(tuple(tokens))


def _tagged_words(tagged: str) -> list[tuple[str, bool]]:
    """(word, glued) per white-space word of the tagged text; glued = the tags before it abut with no space."""
    out, at, open_end = [], 0, False
    for m in _SPAN.finditer(tagged):
        gap, body = tagged[at:m.start()], m.group(2)
        abut = bool(out) and gap == "" and not body[:1].isspace() and not open_end
        for k, w in enumerate(body.split()):
            out.append((w, abut and k == 0))
        open_end = body[-1:].isspace()
        at = m.end()
    return out


def _kind(leaf: str) -> str:
    return "name" if leaf == "NAME" else "code" if leaf in SPELLED_LEAVES else "fact"


def _core(word: str) -> str:
    return unicodedata.normalize("NFC", split_marks(word)[1])


def from_render(trace: Mapping, spoken: str | None = None) -> Reply:
    """A reply with the renderer's glue and groups. ``trace``: what ``render.render(..., trace=trace)`` filled (``tagged``,
    ``rendered``). ``spoken``: the text that actually goes to the voice when it is not ``detag(tagged)`` (the benchmark's voice
    guard edits it); glue is used only when the words are the same, and a record whose words are not found stays unprotected
    (counted in ``unlocated``)."""
    tagged = trace.get("tagged") or ""
    spoken = detag(tagged) if spoken is None else spoken
    base = from_text(spoken)
    tokens = list(base.tokens)
    tw = _tagged_words(tagged) if tagged else []
    if tw and [w for w, _ in tw] == spoken.split():
        tokens = [dataclasses.replace(t, glued=g and k > 0) for k, (t, (_, g)) in enumerate(zip(tokens, tw))]
    ws = [i for i, t in enumerate(tokens) if t.core]
    cores = [_core(tokens[i].core) for i in ws]
    kinds, cursor, lost = [], 0, 0
    for rec in trace.get("rendered") or []:
        want = [c for c in (_core(w) for w in str(rec.get("text", "")).split()) if c]
        at = next((p for p in range(cursor, len(cores) - len(want) + 1) if want and cores[p:p + len(want)] == want), None)
        if at is None:
            lost += 1
            continue
        for p in range(at, at + len(want)):
            tokens[ws[p]] = dataclasses.replace(tokens[ws[p]], group=len(kinds))
        kinds.append(_kind(str(rec.get("leaf", ""))))
        cursor = at + len(want)
    return Reply(tuple(tokens), tuple(kinds), "render", lost)


def as_reply(x) -> Reply:
    """A ``Reply``, a spoken string, or a renderer trace mapping (with ``output`` as the spoken text when present)."""
    if isinstance(x, Reply):
        return x
    if isinstance(x, str):
        return from_text(x)
    if isinstance(x, Mapping):
        return from_render(x, x.get("output") if isinstance(x.get("output"), str) else None)
    raise TypeError(f"cannot read a reply from {type(x).__name__}")
