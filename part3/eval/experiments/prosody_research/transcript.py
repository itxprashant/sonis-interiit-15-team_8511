"""What an ASR transcript says about a clip, read conservatively (a secondary check, never a naturalness score).

Indic-Transcribe writes Tamil and Hindi words in their own script and English words transliterated into that script, so a
transcript cannot be compared with the handoff text as strings. Three things can be read from it without guessing how an
English word was transliterated:

    native_recall(expected, heard)     the native-script words of the reply found in order in the transcript (fuzzy):
                                       omitted words, and reply words the transcript has once more (a repeat)
    code_heard(symbols, heard)         a spelled code (digits and letters) against the digit / letter names the
                                       transcript contains: edit distance, so a dropped or doubled digit is counted
                                       (``split=True``: names the recogniser wrote together as one word count too)
    endings(case, heard)               each ending the source glued onto an English stem: written onto the word before
                                       it ("fused"), as a word of its own ("separate"), or not found
"""
from __future__ import annotations

import functools
import re
import unicodedata

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

NATIVE = re.compile("[஀-௿ऀ-ॿ]")
SAME = 75                                                             # two native words are the same word above this ratio
REPEAT = 88                                                           # a spare transcript word is a reply word said again

DIGITS = {
    "0": ["zero", "ஜீரோ", "ஸீரோ", "சீரோ", "ஜிரோ", "பூஜ்ஜியம்", "பூஜ்யம்", "சைபர்", "ज़ीरो", "जीरो", "शून्य", "ओ", "ஓ"],
    "1": ["one", "ஒன்", "வன்", "ஒன்று", "वन", "एक"],
    "2": ["two", "டூ", "ட்டூ", "து", "இரண்டு", "ரெண்டு", "टू", "दो"],
    "3": ["three", "த்ரீ", "திரீ", "த்ரி", "ட்ரீ", "மூன்று", "थ्री", "तीन"],
    "4": ["four", "ஃபோர்", "போர்", "ஃபார்", "நான்கு", "நாலு", "फ़ोर", "फोर", "चार"],
    "5": ["five", "ஃபைவ்", "பைவ்", "ஐந்து", "அஞ்சு", "फ़ाइव", "फाइव", "पाँच", "पांच"],
    "6": ["six", "சிக்ஸ்", "ஸிக்ஸ்", "ஆறு", "सिक्स", "छह", "छः"],
    "7": ["seven", "செவன்", "ஸெவன்", "செவென்", "ஏழு", "सेवन", "सेवेन", "सात"],
    "8": ["eight", "எய்ட்", "எயிட்", "ஏட்", "எட்டு", "एट", "एइट", "आठ"],
    "9": ["nine", "நைன்", "நயன்", "ஒன்பது", "नाइन", "नौ"],
}
LETTERS = {
    "a": "a ஏ எ ए", "b": "b பி பீ बी", "c": "c சி ஸி सी", "d": "d டி டீ डी", "e": "e ஈ இ ई", "f": "f எஃப் எப் एफ़ एफ", "g": "g ஜி ஜீ जी",
    "h": "h எச் ஹெச் एच", "i": "i ஐ आई", "j": "j ஜே जे", "k": "k கே के", "l": "l எல் एल", "m": "m எம் एम", "n": "n என் एन",
    "o": "o ஓ ओ", "p": "p பி பீ पी", "q": "q க்யூ கியூ क्यू", "r": "r ஆர் आर", "s": "s எஸ் एस", "t": "t டி டீ टी", "u": "u யு யூ यू",
    "v": "v வி வீ वी", "w": "w டபிள்யூ டபுள்யூ डब्ल्यू", "x": "x எக்ஸ் एक्स", "y": "y வை वाई", "z": "z இசட் ஜெட் ज़ेड जेड",
}
_SYMBOL = {}
for _sym, _names in DIGITS.items():
    for _n in _names:
        _SYMBOL.setdefault(_n.lower(), set()).add(_sym)
for _sym, _names in LETTERS.items():
    for _n in _names.split():
        _SYMBOL.setdefault(_n.lower(), set()).add(_sym)

# an ending the source glued to an English stem -> (written onto the word before, written as a word of its own)
ENDINGS = {
    "க்கு": (("க்கு", "க்க", "கு"), ("க்கு", "கு", "கி", "கீ", "க்கி", "கூ", "குக்கு")),
    "ல்": (("ல்", "ில்", "லில்"), ("ல்", "இல்", "ல", "இல", "லில்")),
    "ல": (("ல", "ில", "ல்", "ில்"), ("ல", "இல", "ல்", "இல்")),
    "ஐ": (("ை", "ஐ"), ("ஐ", "அய்", "ஐய்")),
}


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text)
    return [t for t in ("".join(c for c in w if c.isalnum() or unicodedata.category(c).startswith("M")) for w in text.split()) if t]


def native_recall(expected: list[str], heard: str) -> dict:
    """Native-script words of ``expected`` matched in order in the transcript.
    -> {expected, found, omitted: [words], repeated: [unmatched transcript words that are reply words said again],
    pairs: [(expected index, transcript index)]}"""
    want = [(i, w) for i, w in enumerate(expected) if NATIVE.search(w)]
    got = [(j, w) for j, w in enumerate(tokens(heard)) if NATIVE.search(w)]
    n, m = len(want), len(got)
    best = [[0] * (m + 1) for _ in range(n + 1)]
    same = [[fuzz.ratio(want[i][1], got[j][1]) >= SAME for j in range(m)] for i in range(n)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = max(best[i + 1][j], best[i][j + 1], best[i + 1][j + 1] + 1 if same[i][j] else 0)
    pairs, i, j = [], 0, 0
    while i < n and j < m:
        if same[i][j] and best[i][j] == best[i + 1][j + 1] + 1:
            pairs.append((want[i][0], got[j][0])); i += 1; j += 1
        elif best[i + 1][j] >= best[i][j + 1]:
            i += 1
        else:
            j += 1
    hit_i, hit_j = {a for a, _ in pairs}, {b for _, b in pairs}
    spare = [w for j, w in got if j not in hit_j]                  # English words are in native script here too, so a spare
    repeated = [w for w in spare if any(len(x) >= 3 and fuzz.ratio(w, x) >= REPEAT for _, x in want)]   # a reply word once more
    return {"expected": n, "found": len(pairs), "omitted": [w for i, w in want if i not in hit_i],
                "omitted_at": [i for i, _ in want if i not in hit_i], "repeated": repeated, "pairs": pairs}


def omitted_content(words: list[str], glued: list[int], recall: dict) -> dict:
    """Omissions that are not just spelling: a glued ending or the word after it may be written into its neighbour, and
    a lone short word may be compounded, so only these count: ``runs`` (two or more consecutive native words of the
    reply missing: a dropped phrase) and ``singles`` (one missing word of three letters or more that is not next to
    a glued ending)."""
    near = set(glued) | {g + 1 for g in glued}
    native = [i for i, w in enumerate(words) if NATIVE.search(w)]
    order = {i: k for k, i in enumerate(native)}
    missing = [i for i in recall["omitted_at"] if i not in near]
    runs, run = [], []
    for i in missing:
        if run and order[i] == order[run[-1]] + 1:
            run.append(i)
        else:
            if len(run) >= 2:
                runs.append([words[j] for j in run])
            run = [i]
    if len(run) >= 2:
        runs.append([words[j] for j in run])
    in_runs = {w for r in runs for w in r}
    singles = [words[i] for i in missing if words[i] not in in_runs and len(words[i]) >= 3]
    return {"runs": runs, "singles": singles}


_NAMES = sorted(_SYMBOL, key=len, reverse=True)


@functools.cache
def split_names(token: str) -> tuple | None:
    """A transcript token that is nothing but symbol names written together (``டிஎன்``: *T N*; ``ஜிபி``: *G B*), as
    the symbols each part may name; None when the token is not wholly such a run. The fewest parts win."""
    tok = token.lower()
    best: dict[int, list | None] = {len(tok): []}
    for i in range(len(tok) - 1, -1, -1):
        found = None
        for name in _NAMES:
            rest = best.get(i + len(name))
            if rest is not None and tok.startswith(name, i) and (found is None or len(rest) + 1 < len(found)):
                found = [frozenset(_SYMBOL[name])] + rest
        best[i] = found
    return tuple(best[0]) if best[0] else None


def symbols_of(heard: str, fused: bool = False, split: bool = False) -> list[set]:
    """The digit / letter each transcript token may name (an empty set for any other token; ASR digits count).
    ``fused``: a token that names nothing but begins with a symbol's name (two code points or more) and goes on for at
    most eight more is that symbol with an ending written onto it (``ஒன்னுக்கு``: *one* and ``க்கு``).
    ``split``: a token that names nothing but is two or more names written together is those symbols in a row."""
    out = []
    for tok in tokens(heard):
        if tok.isdigit():
            out.extend({d} for d in tok)
            continue
        named = set(_SYMBOL.get(tok.lower(), ()))
        if not named and split:
            parts = split_names(tok)
            if parts and len(parts) >= 2:
                out.extend(set(part) for part in parts)
                continue
        if not named and fused:
            for name, symbols in _SYMBOL.items():
                if len(name) >= 2 and tok.lower().startswith(name) and 0 < len(tok) - len(name) <= 8:
                    named |= symbols
        out.append(named)
    return out


def code_heard(symbols: str, heard: str, ending: bool = False, split: bool = False) -> dict:
    """Best match of a spelled code in the transcript: {distance, heard, exact}. ``symbols``: the code's characters in
    spoken order (lower-case letters and digits). Every stretch of the transcript's digit / letter names is tried.
    ``ending``: the text glues a case ending onto the code, so its last symbol may be heard with the ending on it.
    ``split``: letter and digit names the recogniser wrote together as one word count as said (README, fifth stage:
    the reading declared first left them out, which in Tamil marked one code in thirteen wrong)."""
    want = list(symbols.lower())
    best = (len(want), "")
    for stream in [symbols_of(heard, split=split)] + ([symbols_of(heard, fused=True, split=split)] if ending else []):
        for a in range(len(stream)):
            if not stream[a]:
                continue
            for b in range(a + 1, min(len(stream), a + 2 * len(want) + 2) + 1):
                window = stream[a:b]
                if not window[-1]:
                    continue
                got = _prefer(want, window)
                d = Levenshtein.distance(want, got)
                if d < best[0]:
                    best = (d, "".join(got))
    return {"distance": best[0], "heard": best[1], "exact": best[0] == 0}


def _prefer(want: list[str], window: list[set]) -> list[str]:
    """One symbol per transcript token: a token that can name two symbols (பி: b or p; ஐ: i) takes the one the code has
    nearest to its position, so an ambiguity never counts as an error."""
    out = []
    for k, options in enumerate(window):
        if not options:
            out.append("?")
            continue
        near = sorted(options, key=lambda s: min((abs(k - i) for i, w in enumerate(want) if w == s), default=99))
        out.append(near[0])
    return out


def endings(words: list[str], glued: list[int], heard: str) -> list[dict]:
    """For every glued ending (``glued``: word positions of the endings), how the transcript wrote it, judged between
    the nearest native words around it that the transcript certainly has."""
    toks = tokens(heard)
    rec = native_recall(words, heard)
    anchor = dict(rec["pairs"])
    out = []
    for pos in glued:
        ending = words[pos]
        if ending not in ENDINGS:
            out.append({"position": pos, "ending": ending, "form": "unknown"})
            continue
        fused, apart = ENDINGS[ending]
        left = max((i for i in anchor if i < pos - 1), default=None)             # the stem at pos - 1 is not an anchor
        right = min((i for i in anchor if i > pos), default=None)
        lo = anchor[left] + 1 if left is not None else 0
        hi = anchor[right] if right is not None else len(toks)
        between = toks[lo:hi]
        if pos in anchor and anchor[pos] in range(lo, hi):                       # the ending itself was matched as a word
            out.append({"position": pos, "ending": ending, "form": "separate", "heard": toks[anchor[pos]]})
        elif any(t in apart for t in between):
            out.append({"position": pos, "ending": ending, "form": "separate", "heard": next(t for t in between if t in apart)})
        elif any(len(t) > len(e) and t.endswith(e) for t in between for e in fused):
            out.append({"position": pos, "ending": ending, "form": "fused", "heard": next(t for t in between for e in fused if len(t) > len(e) and t.endswith(e))})
        elif _runs_on(words, pos, anchor, between):
            out.append({"position": pos, "ending": ending, "form": "fused", "heard": _runs_on(words, pos, anchor, between)})
        else:
            out.append({"position": pos, "ending": ending, "form": "absent", "heard": " ".join(between)})
    return out


def _runs_on(words, pos, anchor, between):
    """'account-ல் இருந்து' heard as one word 'அக்கவுண்ட்டிலிருந்து': the ending and the native word after it are both
    inside one transcript token (the word's first vowel merges into the ending). -> that token, or None."""
    if pos + 1 >= len(words) or pos + 1 in anchor or not NATIVE.search(words[pos + 1]):
        return None
    tail = words[pos + 1][1:]
    return next((t for t in between if len(tail) >= 3 and len(t) > len(tail) + 2 and t.endswith(tail)), None)
