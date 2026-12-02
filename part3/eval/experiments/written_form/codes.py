"""Was a code (ID, phone) heard? A recogniser's transcript, in any script, -> a sequence of digit / letter sets (CPU).

Each transcript token becomes zero or more symbols, each a *set* of characters it may stand for:
- numerals ``9151`` -> 9 1 5 1; English, Hindi and Tamil number words 0-99 (``ninety one``, ``इक्यानवे``,
  ``தொண்ணூற்றொன்று`` -> 9 1), and English digit words written in Devanagari / Tamil (``नाइन``, ``நைன்``);
- ``double`` / ``triple`` (any script) repeat the next symbol;
- Latin letters, and English letter names in either script (``Y``, ``वाई``, ``ஒய்``). Tamil script does not mark voicing,
  so ``பி`` is {B, P}, ``டி`` {D, T}, ``சி`` {C, S}... the set keeps every letter the token can be.
A code counts as heard when its characters occur, in order and contiguous, in the transcript's symbol sequence.
"""
from __future__ import annotations

import re
import unicodedata
from functools import cache

from eval.experiments.written_form.keys import lev, native_key
from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA

EN_DIGIT_NATIVE = {
    0: ["ज़ीरो", "जीरो", "ஜீரோ", "சீரோ"], 1: ["वन", "ஒன்"], 2: ["टू", "டூ"], 3: ["थ्री", "த்ரீ", "திரி"],
    4: ["फोर", "फ़ोर", "ஃபோர்", "போர்"], 5: ["फाइव", "फ़ाइव", "ஃபைவ்", "பைவ்"], 6: ["सिक्स", "சிக்ஸ்"],
    7: ["सेवन", "செவன்"], 8: ["एट", "एइट", "எய்ட்", "எயிட்"], 9: ["नाइन", "நைன்"]}
LETTER_NATIVE = {
    "A": ["ए", "ஏ"], "B": ["बी", "பி"], "C": ["सी", "சி"], "D": ["डी", "டி"], "E": ["ई", "ஈ"], "F": ["एफ", "एफ़", "எஃப்"],
    "G": ["जी", "ஜி"], "H": ["एच", "ஹெச்", "எச்"], "I": ["आई", "ஐ"], "J": ["जे", "ஜே"], "K": ["के", "கே"],
    "L": ["एल", "எல்"], "M": ["एम", "எம்"], "N": ["एन", "என்"], "O": ["ओ", "ஓ"], "P": ["पी", "பி"],
    "Q": ["क्यू", "க்யூ"], "R": ["आर", "ஆர்"], "S": ["एस", "எஸ்"], "T": ["टी", "டி"], "U": ["यू", "யூ"],
    "V": ["वी", "வி"], "W": ["डब्ल्यू", "டபிள்யூ", "டபுள்யூ"], "X": ["एक्स", "எக்ஸ்"], "Y": ["वाई", "ஒய்", "வை"],
    "Z": ["ज़ेड", "जेड", "இசட்", "ஜெட்", "ஸெட்"]}
LETTER_LATIN = {"a": "A", "ay": "A", "bee": "B", "be": "B", "see": "C", "cee": "C", "dee": "D", "ee": "E", "ef": "F", "eff": "F",
                "gee": "G", "ji": "G", "aitch": "H", "eich": "H", "ech": "H", "eye": "I", "jay": "J", "kay": "K", "el": "L",
                "em": "M", "en": "N", "oh": "O", "pee": "P", "pi": "P", "cue": "Q", "queue": "Q", "ar": "R", "are": "R",
                "es": "S", "ess": "S", "tee": "T", "you": "U", "yu": "U", "vee": "V", "double-u": "W", "doubleu": "W",
                "ex": "X", "why": "Y", "wai": "Y", "zed": "Z", "zee": "Z"}
REPEAT = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3, "டபுள்": 2, "டபிள்": 2, "ட்ரிபிள்": 3, "டிரிபிள்": 3}


@cache
def tables():
    words = {}                                                  # exact token -> int (0-99)
    for n in range(100):
        for w in {EN.lt100(n) if n else "zero", HI.NUM[n], TA.cardinal(n) if n else TA.DIGIT[0]}:
            words[unicodedata.normalize("NFC", w).replace("-", " ")] = n
    for d, w in enumerate(EN.ONES[:10]):
        words[w] = d
    for d, w in enumerate(TA.DIGIT[:10]):
        words[w] = d
    words.update({"oh": 0, "o": 0, "शून्य": 0, "सिफ़र": 0, "पूज्य": 0, "பூஜ்ஜியம்": 0, "பூஜ்யம்": 0, "சைபர்": 0, "छः": 6, "छे": 6})
    # spoken Tamil digit forms (a recogniser writes what it hears)
    words.update({"ஒன்னு": 1, "ரெண்டு": 2, "மூணு": 3, "நாலு": 4, "அஞ்சு": 5, "ஒம்பது": 9, "பூஜியம்": 0, "சீரோ": 0})
    en_native = {native_key(w): d for d, ws in EN_DIGIT_NATIVE.items() for w in ws}
    letters_native = {}
    for L, ws in LETTER_NATIVE.items():
        for w in ws:
            letters_native.setdefault(native_key(w), set()).add(L)
    # sound keys of every native number word (0-99) and English digit word in native script, for misspelt tokens
    fuzzy = {}
    for w, n in words.items():
        if re.search(r"[ऀ-ॿ஀-௿]", w) and " " not in w:
            fuzzy.setdefault(native_key(w), n)
    for k, d in en_native.items():
        fuzzy.setdefault(k, d)
    return words, en_native, letters_native, fuzzy


def _fuzzy(key, table):
    """Best entry within sound-key similarity 0.75 (keys of 4+ letters only; shorter keys must match exactly)."""
    if len(key) < 4:
        return None
    best, score = None, 0.0
    for k, v in table.items():
        if len(k) < 4:
            continue
        sim = 1 - lev(key, k) / max(len(key), len(k))
        if sim > score:
            best, score = v, sim
    return best if score >= 0.75 else None


def _digits(n: int):
    return [{c} for c in str(n)] if n >= 10 else [{str(n)}]


def symbols(transcript: str):
    """-> list of sets of characters ('0'-'9', 'A'-'Z')."""
    words, en_native, letters_native, fuzzy = tables()
    text = unicodedata.normalize("NFC", transcript)
    text = re.sub(r"(?<=\d)[,.\-/](?=\d)", "", text)              # 91,511 / 9-1-5 -> digits
    text = re.sub(r"(?<=\d)(?=[A-Za-z])|(?<=[A-Za-z])(?=\d)", " ", text)
    toks = [t for t in re.split(r"[\s,.;:!?()\[\]\"'“”‘’।\-–]+", text) if t]
    out, i, repeat = [], 0, 1
    while i < len(toks):
        t, low = toks[i], toks[i].lower()
        two = (low + " " + toks[i + 1].lower()) if i + 1 < len(toks) else None
        syms = None
        if low in REPEAT:
            repeat = REPEAT[low]
            i += 1
            continue
        if two and two in words and words[two] >= 20:           # "ninety one" (English tens + unit)
            syms, i = _digits(words[two]), i + 2
        elif re.fullmatch(r"\d+", t):
            syms, i = [{c} for c in t], i + 1
        elif low in words:
            syms, i = _digits(words[low]), i + 1
        elif re.fullmatch(r"[A-Za-z]", t):
            syms, i = [{t.upper()}], i + 1
        elif low in LETTER_LATIN:
            syms, i = [{LETTER_LATIN[low]}], i + 1
        elif re.fullmatch(r"[A-Z]{2,4}", t):                     # "TN", "HDFC" written together
            syms, i = [{c} for c in t], i + 1
        elif re.search(r"[ऀ-ॿ஀-௿]", t):
            k = native_key(t)
            if k in en_native:
                syms = [{str(en_native[k])}]
            elif k in letters_native:
                syms = [set(letters_native[k])]
            else:
                n = _fuzzy(k, fuzzy)
                if n is not None:
                    syms = _digits(n)
            i += 1
        else:
            i += 1
        if syms:
            if repeat > 1 and len(syms) == 1:
                syms = syms * repeat
            out += syms
        repeat = 1
    return out


def heard(code: str, transcript: str) -> bool:
    """The code's characters, in order and contiguous, among the transcript's symbols (X masks match anything)."""
    want = [c for c in code.upper() if c.isalnum()]
    got = symbols(transcript)
    if not want:
        return False
    for s in range(len(got) - len(want) + 1):
        if all(w == "X" or w in got[s + k] for k, w in enumerate(want)):
            return True
    return False
