"""From a reply to phrases, sentences and the silences between them.

A phrase ends only at a mark the source wrote (``minor``: comma class, ``major``: sentence end), never inside a protected group
and never at a glued ending. A comma that would leave a phrase of fewer than ``min_words`` words on either side is dropped (no
one-word islands between commas); a sentence mark always cuts. The silence after a phrase is fixed by the mark that ended it.
Every word of the reply is in exactly one phrase, in order: the plan changes where the voice system is called and what is
held between the calls, not what is said.
"""
from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections.abc import Sequence

from frontend.bridge.text import OPENING, Reply

CUT = ("major", "minor")                    # a phrase may end at a sentence mark or at a comma-class mark
PAUSES = {"minor": 0.30, "major": 0.50}       # minor: the median comma pause of native read speech; major: 5/3 of it
MIN_WORDS = 2
EDGE_S = 0.2                                # a generated phrase spends this long on its own opening and closing silence
# Syllables per second of native read speech with every pause taken out (IndicTTS, 1,373 Tamil and 1,550 Hindi utterances):
# p75 = faster than three in four. Hindi phrases get no fewer seconds than their syllables take at this rate (the floor).
NATIVE_RATE_P75 = {"ta": 5.97, "hi": 5.93}


@dataclasses.dataclass(frozen=True)
class Phrase:
    text: str                       # as handed to the voice system, its closing mark kept
    words: tuple[int, int]          # first and last spoken-word position
    end_mark: str                   # minor | major | end
    pause_after_s: float            # silence between this phrase's speech and the next phrase's
    syllables: int = 0
    spelled: int = 0                # spelled symbols (a code said symbol by symbol) in the phrase
    min_seconds: float | None = None
    served_floor: bool = False      # under an edited prompt, no fewer seconds than the prompt as served would give it


# ------------------------------------------------------------------------------------------------------------ syllables
_VIRAMA = {"्", "்"}
_NUKTA = {"़"}
_LATIN_VOWELS = re.compile(r"[aeiouy]+")
_LETTER_NAME = {"w": 3}                    # a spelled letter is one syllable, "double-u" three


def syllables(word: str) -> int:
    """Syllable nuclei of one written word. Indic: letters not followed by a virama, less a word-final Devanagari consonant.
    Latin: vowel groups; a single letter is a spelled letter name. An estimate for rate floors, not a phonological analysis."""
    w = unicodedata.normalize("NFC", word)
    if re.search("[ऀ-ॿ஀-௿]", w):
        cs = [c for c in w if c not in _NUKTA]
        n = sum(1 for i, c in enumerate(cs) if unicodedata.category(c) == "Lo" and not (i + 1 < len(cs) and cs[i + 1] in _VIRAMA))
        if n > 1 and "क" <= cs[-1] <= "ह":
            n -= 1
        return n
    core = re.sub(r"[^a-z]", "", w.lower())
    if not core:
        return 0
    if len(core) == 1:
        return _LETTER_NAME.get(core, 1)
    silent_e = core.endswith("e") and len(core) > 2 and not core.endswith("ee") and not (core.endswith("le") and core[-3] not in "aeiouy")
    return max(1, len(_LATIN_VOWELS.findall(core)) - silent_e)


# ---------------------------------------------------------------------------------------------------------------- cuts
def cut_points(reply: Reply, cut: Sequence[str] = CUT, min_words: int = MIN_WORDS) -> list[int]:
    """Word boundaries (``Boundary.index``: the cut falls after word ``index``) a plan may cut at: a mark of a class in
    ``cut``, outside every protected group, not at a glued ending, and (for a minor mark) leaving ``min_words`` words on both
    sides within the phrases already kept."""
    bs = [b for b in reply.boundaries() if b.mark in cut and not b.in_group and not b.glued]
    n_words = len(reply.words())
    keep = [b.index for b in bs if b.mark == "major"]
    for b in bs:
        if b.mark == "major":
            continue
        edges = sorted([-1] + keep + [n_words - 1])
        before = max(e for e in edges if e < b.index)
        after = min(e for e in edges if e > b.index)
        if b.index - before >= min_words and after - b.index >= min_words:
            keep.append(b.index)
    return sorted(keep)


def phrases(reply: Reply, lang: str, *, cut: Sequence[str] = CUT, pauses: dict | None = None, min_words: int = MIN_WORDS,
            floor_rate: float | None = None, code_floor: bool = False) -> list[Phrase]:
    """The reply as consecutive phrases. ``floor_rate`` (syllables/s): each phrase's ``min_seconds`` is its syllables at that
    rate plus ``EDGE_S``. ``code_floor``: a phrase that holds a spelled code gets ``served_floor``."""
    pauses = dict(PAUSES, **(pauses or {}))
    ws, cuts = reply.words(), cut_points(reply, cut, min_words)
    bound = {b.index: b.mark for b in reply.boundaries()}
    edges = [c + 1 for c in cuts] + [len(ws)]                       # first word position after each phrase
    marks = [bound[c] for c in cuts] + ["end"]
    phrase_of_word, k = {}, 0
    for n, ti in enumerate(ws):
        if n >= edges[k]:
            k += 1
        phrase_of_word[ti] = k
    owner = {}
    for i, t in enumerate(reply.tokens):
        if t.core:
            owner[i] = phrase_of_word[i]
            continue
        before = next((j for j in range(i - 1, -1, -1) if reply.tokens[j].core), None)
        after = next((j for j in range(i + 1, len(reply.tokens)) if reply.tokens[j].core), None)
        opens = all(c in OPENING for c in t.text)
        pick = after if (opens and after is not None) or before is None else before
        owner[i] = phrase_of_word[pick] if pick is not None else 0
    texts, starts = [""] * len(edges), [0] + edges[:-1]
    for i, t in enumerate(reply.tokens):
        texts[owner[i]] += ("" if not texts[owner[i]] or t.glued else " ") + t.text
    out = []
    for k in range(len(edges)):
        toks = [reply.tokens[ws[n]] for n in range(starts[k], edges[k])]
        syl = sum(syllables(t.core) for t in toks)
        spelled = sum(1 for t in toks if reply.is_spelled(t))
        out.append(Phrase(text=texts[k], words=(starts[k], edges[k] - 1), end_mark=marks[k],
                          pause_after_s=0.0 if marks[k] == "end" else round(float(pauses[marks[k]]), 3), syllables=syl, spelled=spelled,
                          min_seconds=round(syl / floor_rate + EDGE_S, 3) if floor_rate else None,
                          served_floor=bool(code_floor and spelled)))
    return out


def sentences(plan: Sequence[Phrase]) -> list[list[int]]:
    """The plan's phrases grouped into sentences: a sentence ends after a phrase whose end mark is ``major`` or at the end."""
    groups, now = [], []
    for k, p in enumerate(plan):
        now.append(k)
        if p.end_mark == "major" or k == len(plan) - 1:
            groups.append(now)
            now = []
    return groups
