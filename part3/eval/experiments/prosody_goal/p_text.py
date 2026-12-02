"""Track P, text side: a native transcript -> spoken words with what is known about each boundary before any audio.

    p = parse("vaani", "hi", "<noise> यह फोटो {photo} है <pause> ब्लू कलर {blue colour} [breathing] एल_इ_डी {L_E_D} है। </noise>")
    p["words"], p["langs"], p["marks"], p["pause_tag"], p["protected"], p["flags"]

One parser for every corpus of ``P_DESIGN.md``; ``tags=True`` (Vaani, IndicVoices' unsanitized transcripts) reads the
annotators' marks:
  ``<pause>``            a pause the annotator heard between the word before and the word after
  ``<noise> .. </noise>`` (any other ``<..>`` name)  background noise over a stretch: an utterance flag, never a word
  ``[breathing]`` ``[unintelligible]`` ..            an event at a boundary
  ``{english}``          Vaani: the English spelling (Hindi) or an English gloss (Tamil, often a translation, not a
                         spelling) of the k words before it, k = words inside the braces. A word counts as English
                         only when the spelling sounds like the word (``brace_match``), so a Tamil translation gloss
                         does not make a Tamil word English.
  ``--`` / a word cut with ``-``                      a false start
Reused from the study: ``split_marks`` / ``script_of`` / ``MAJOR`` (``frontend.handoff.sidecar``) and the syllable count
(``frontend.handoff.backend``). ``sidecar.build`` itself does not fit: it needs the tagger's labels of a rendered reply.
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from functools import lru_cache

from frontend.handoff import backend as B
from frontend.handoff.sidecar import MAJOR, script_of, split_marks

from shared.paths import FRONTEND_DATA

STOPS, COMMAS = set(".।॥"), set(",،，")
WRAPPERS = set("\"'“”‘’«»()[]{}`")
PAUSE_NAMES = {"pause"}
UNHEARD = {"unintelligible", "inaudible", "unclear"}
FILLERS = {"hi": {"अं", "उं", "उम", "उम्", "अम", "अम्", "हम्म", "अह", "आह", "एं", "ऊं", "उह", "अँ", "हम्", "म्म"},
               "ta": {"ஆஹ்", "ம்ம்", "ம்", "அஹ்", "உம்", "ஆஹா", "அம்", "ஹ்ம்", "ம்ம்ம்"},
               "en": {"um", "uh", "hmm", "er", "ah", "umm", "uhh", "mm", "hm", "erm"}}
_SCALES = {"सौ", "हज़ार", "हजार", "लाख", "करोड़", "நூறு", "ஆயிரம்", "லட்சம்", "கோடி", "hundred", "thousand", "lakh", "crore", "million",
           "point", "दशमलव", "புள்ளி"}
_TOKEN = re.compile(r"<\s*/?\s*([^<>]*?)\s*>|\[\s*([^\[\]]*?)\s*\]|\{\s*([^{}]*?)\s*\}")


@lru_cache(maxsize=1)
def number_words() -> frozenset:
    """Every spoken cardinal the frontend's own number tables can write (0-101 per language) and the scale words."""
    d = json.loads((FRONTEND_DATA / "numerals.json").read_text(encoding="utf-8"))
    out = set(_SCALES)
    for key in ("HI_NUM", "hi_int", "EN_ONES", "en_int", "_TA_0_19", "ta_lt100", "_TA_HUNDREDS", "_TA_HUNDREDS_C"):
        for entry in d.get(key, []):
            out.update(w.lower() for w in str(entry).split() if w)
    return frozenset(unicodedata.normalize("NFC", w) for w in out)


def mark_class(chars: str) -> str:
    """"none" | "comma" | "stop" | "other": the mark after a word as the model sees it. A full stop or danda anywhere
    wins; then any other sentence or clause mark (? ! ; : dash, ellipsis, a bracket alone); then the comma."""
    if not chars:
        return "none"
    if set(chars) & STOPS:
        return "stop"
    rest = [c for c in chars if c not in WRAPPERS]
    if any(c not in COMMAS for c in rest) or not rest:
        return "other"
    return "comma"


def strength(chars: str) -> str:
    """The study's three classes for the same characters (``natural.words_and_marks``)."""
    return "major" if set(chars) & MAJOR else "minor" if chars else "none"


# ------------------------------------------------------------------------------------------ does a spelling sound alike
_CLASSES = {"k": "कखगघகcgkq", "s": "चछजझशषसசஜஷஸjsz", "t": "टठडढतथदधடதdt", "p": "पफबभபbfp", "n": "ङञणनஙஞணநனंँn", "m": "मமm",
            "y": "यயy", "r": "रறரr", "l": "लळலளழl", "v": "वவvw", "h": "हஹ"}
_CLASS_OF = {c: k for k, cs in _CLASSES.items() for c in cs}


def _skeleton(word: str) -> str:
    """Consonant classes of a word with voicing, aspiration, nasal place and vowels thrown away: enough to tell
    'फोटो' ~ 'photo' from 'காலு' !~ 'stone', nothing more. A Latin h counts only at the start of the word."""
    w = unicodedata.normalize("NFD", word.lower()).replace("़", "")
    w = w.replace("gh", "").replace("ph", "f").replace("sh", "s").replace("ch", "s").replace("th", "t").replace("ck", "k").replace("x", "ks")
    out = []
    for i, c in enumerate(w):
        k = "h" if c == "h" and i == 0 else _CLASS_OF.get(c)
        if k and (not out or out[-1] != k):
            out.append(k)
    return "".join(out)


def brace_match(native: str, english: str) -> float:
    """0..1: how alike the consonant skeletons of a native-script word and a Latin spelling are (0 when either has
    fewer than two consonant classes: 'எல்லா' {all} would otherwise match on one letter)."""
    a, b = _skeleton(native), _skeleton(english)
    if len(a) < 2 or len(b) < 2:
        return 0.0
    return round(difflib.SequenceMatcher(None, a, b).ratio(), 3)


# ---------------------------------------------------------------------------------------------------------- the parser
def _protected(core: str, spelled: bool) -> str | None:
    if any(c.isdigit() for c in core):
        return "digits"
    if spelled or (len(core) == 1 and core.isascii() and core.isalpha()):
        return "letter"
    if unicodedata.normalize("NFC", core).lower() in number_words():
        return "number"
    return None


def parse(corpus: str, lang: str, text: str, tags: bool | None = None, match_floor: float = 0.7) -> dict:
    """The spoken words of one transcript and, per word, the facts a boundary row needs. Lists are per word; the entry
    of word i describes the boundary after it for ``marks`` / ``mark_chars`` / ``pause_tag`` / ``events``."""
    tags = corpus in ("vaani", "indicvoices", "indicvoices_r") if tags is None else tags
    text = unicodedata.normalize("NFC", text or "")
    flags = {"noise_tags": [], "pause_tags": 0, "events": [], "unintelligible": 0, "false_starts": 0, "fillers": 0, "repetitions": 0, "braces": 0}
    pieces = []                                                        # ("text", str) | ("pause",) | ("event", name) | ("brace", str)
    if tags:
        at = 0
        for m in _TOKEN.finditer(text):
            pieces.append(("text", text[at:m.start()]))
            at = m.end()
            if m.group(1) is not None:
                name = m.group(1).strip().lower().replace(" ", "_")
                if name in PAUSE_NAMES:
                    pieces.append(("pause",))
                elif name and name not in flags["noise_tags"]:
                    flags["noise_tags"].append(name)
            elif m.group(2) is not None:
                pieces.append(("event", m.group(2).strip().lower().replace(" ", "_")))
            else:
                pieces.append(("brace", m.group(3)))
        pieces.append(("text", text[at:]))
    else:
        pieces.append(("text", text))

    words, chars, pause, events, english, match, prot, units = [], [], [], [], [], [], [], []
    lead_events, pending = [], ""

    def close(extra):                                                  # marks seen since the last word belong to its boundary
        if words:
            chars[-1] += extra

    for piece in pieces:
        if piece[0] == "pause":
            flags["pause_tags"] += 1
            if words:
                pause[-1] = True
        elif piece[0] == "event":
            flags["events"].append(piece[1])
            flags["unintelligible"] += piece[1] in UNHEARD
            (events[-1] if words else lead_events).append(piece[1])
        elif piece[0] == "brace":
            flags["braces"] += 1
            k = len(piece[1].replace("_", "").split()) if piece[1].strip() else 0
            mine = [u for u in units[-k:]] if k and len(units) >= k else []
            if mine and all(english[i] is None for u in mine for i in u):
                for u, spelt in zip(mine, piece[1].split()):
                    score = brace_match("".join(words[i] for i in u), spelt.replace("_", ""))
                    for i in u:
                        english[i], match[i] = spelt, score
        else:
            for tok in piece[1].split():
                if tags and set(tok) <= set("-–—") :                   # a lone dash in a tagged transcript: a false start
                    flags["false_starts"] += 1
                    continue
                lead, core, trail = split_marks(tok)
                if not core:
                    pending += tok
                    continue
                if tags and trail.startswith("-"):
                    flags["false_starts"] += 1
                    trail = trail.lstrip("-")
                close(pending + lead)
                pending = ""
                parts = [p for p in core.split("_") if p] if "_" in core else [core]
                unit = []
                for n, part in enumerate(parts):
                    unit.append(len(words))
                    words.append(part)
                    chars.append(trail if n == len(parts) - 1 else "")
                    pause.append(False)
                    events.append([])
                    english.append(None)
                    match.append(None)
                    prot.append(_protected(part, spelled=len(parts) > 1))
                units.append(unit)
    close(pending)

    langs = []
    for i, w in enumerate(words):
        if prot[i] == "digits":
            langs.append(lang)
        elif match[i] is not None and match[i] >= match_floor:
            langs.append("en")
        else:
            langs.append(script_of(w) if re.search(r"[^\W\d_]", w) else lang)
    for w, l in zip(words, langs):
        flags["fillers"] += w.lower() in FILLERS.get(l, ()) or w.lower() in FILLERS.get(lang, ())
    for n in (1, 2, 3):
        i = 0
        while i + 2 * n <= len(words):
            if words[i:i + n] == words[i + n:i + 2 * n] and not all(prot[j] for j in range(i, i + n)):
                flags["repetitions"] += 1
                i += n
            i += 1
    return {"corpus": corpus, "lang": lang, "words": words, "langs": langs, "marks": [mark_class(c) for c in chars], "strength": [strength(c) for c in chars],
                "mark_chars": chars, "pause_tag": pause, "events": events, "lead_events": lead_events, "english": english, "brace_match": match,
                "protected": prot, "syllables": [B.syllables(w) for w in words], "flags": flags}


def switch_at(p: dict, i: int) -> tuple[bool, str]:
    """(is the boundary after word i a change of language, what says so): "brace" (a Vaani ``{..}`` mark on either
    side, accepted or not), "script" (the two words are in different scripts) or "none" (nothing marks it: an English
    word written in the native script with no mark is NOT found)."""
    a, b = p["langs"][i], p["langs"][i + 1]
    if p["brace_match"][i] is not None or p["brace_match"][i + 1] is not None:
        return a != b, "brace"
    return a != b, "script" if script_of(p["words"][i]) != script_of(p["words"][i + 1]) else "none"


def in_group(p: dict, i: int) -> bool:
    """Both sides of the boundary after word i belong to one protected group: a run of digits / number words, or a
    run of spelled letters."""
    a, b = p["protected"][i], p["protected"][i + 1]
    kind = {"digits": "n", "number": "n", "letter": "l"}
    return bool(a and b and kind[a] == kind[b])
