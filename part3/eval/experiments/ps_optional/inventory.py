"""A shared sound inventory for Hindi and Tamil names, and the written forms that carry it to the voice (§4.3).

The PS's optional direction: "a shared sound inventory for Indian languages, so that a user can correct a mispronounced
name by its sounds". OmniVoice reads plain script (no phonemes outside English CMU and Chinese pinyin), so a sound string
reaches the voice only as a *written form*. This module holds:

  - the inventory: one ASCII symbol per sound, close to the Common Label Set (IIT Madras; "cls" below where a label
    differs), with the phonetic features each contrast of the probe flips;
  - renderers from a sound string (space-separated symbols) to each written form:
      D   Devanagari (with the Dravidian letters ऎ ऒ ळ ऴ ऱ ऩ for Tamil sounds)
      T0  Tamil script with Tamil letters only (voicing and aspiration cannot be written; h as க, j/s/sh as ச)
      T1  Tamil script with the Grantha letters (ஜ ஷ ஸ ஹ ஶ, ஃப for f, ஃஜ for z)
      T2  T1 plus the superscript digits that mark voicing and aspiration in Sanskrit written in Tamil script
          (க² kha, க³ ga, க⁴ gha)
      L0  a common Latin romanisation of a name (what people type: Bharat, Deepa, Azhagu)
      L1  ISO 15919 with diacritics (Bhārat, Aḻaku)
  - the sounds as the token sequence of the Hindi IPA phone recogniser (``xlsr-ipa-phonemes``), one judge of the probe.

Pure python; tested in ``test_inventory.py``.
"""
from __future__ import annotations

import unicodedata

# ----------------------------------------------------------------------------------------------------------- vowels
# deva: independent letter, matra; tam: independent letter, sign; ipa: the recogniser's token; lat/iso: romanisations
VOWELS = {
    "a":  {"deva": ("अ", ""), "tam": ("அ", ""), "ipa": "ə", "lat": "a", "iso": "a", "length": "short"},
    "aa": {"deva": ("आ", "ा"), "tam": ("ஆ", "ா"), "ipa": "ɑː", "lat": "aa", "iso": "ā", "length": "long"},
    "i":  {"deva": ("इ", "ि"), "tam": ("இ", "ி"), "ipa": "i", "lat": "i", "iso": "i", "length": "short"},
    "ii": {"deva": ("ई", "ी"), "tam": ("ஈ", "ீ"), "ipa": "iː", "lat": "ee", "iso": "ī", "length": "long"},
    "u":  {"deva": ("उ", "ु"), "tam": ("உ", "ு"), "ipa": "u", "lat": "u", "iso": "u", "length": "short"},
    "uu": {"deva": ("ऊ", "ू"), "tam": ("ஊ", "ூ"), "ipa": "uː", "lat": "oo", "iso": "ū", "length": "long"},
    "e":  {"deva": ("ऎ", "ॆ"), "tam": ("எ", "ெ"), "ipa": "eː", "lat": "e", "iso": "e", "length": "short"},    # Dravidian short e
    "ee": {"deva": ("ए", "े"), "tam": ("ஏ", "ே"), "ipa": "eː", "lat": "e", "iso": "ē", "length": "long"},
    "o":  {"deva": ("ऒ", "ॊ"), "tam": ("ஒ", "ொ"), "ipa": "oː", "lat": "o", "iso": "o", "length": "short"},    # Dravidian short o
    "oo": {"deva": ("ओ", "ो"), "tam": ("ஓ", "ோ"), "ipa": "oː", "lat": "o", "iso": "ō", "length": "long"},
    "ai": {"deva": ("ऐ", "ै"), "tam": ("ஐ", "ை"), "ipa": "aːi", "lat": "ai", "iso": "ai", "length": "long"},
    "au": {"deva": ("औ", "ौ"), "tam": ("ஔ", "ௌ"), "ipa": "aːu", "lat": "au", "iso": "au", "length": "long"},
}

# ------------------------------------------------------------------------------------------------------- consonants
# tam: (T0 letter, T1 letter, superscript for T2 or ""); place / manner / voice / asp: the features the probe flips
_C = [
    # sym   deva  T0   T1    sup   ipa    lat    iso    place        manner        voice asp
    ("k",   "क", "க", "க", "",   "k",   "k",   "k",   "velar",     "stop",       0, 0),
    ("kh",  "ख", "க", "க", "²",  "kʰ",  "kh",  "kh",  "velar",     "stop",       0, 1),
    ("g",   "ग", "க", "க", "³",  "g",   "g",   "g",   "velar",     "stop",       1, 0),
    ("gh",  "घ", "க", "க", "⁴",  "gʰ",  "gh",  "gh",  "velar",     "stop",       1, 1),
    ("ng",  "ङ", "ங", "ங", "",   "ŋ",   "ng",  "ṅ",   "velar",     "nasal",      1, 0),
    ("c",   "च", "ச", "ச", "",   "c",   "ch",  "c",   "palatal",   "stop",       0, 0),
    ("ch",  "छ", "ச", "ச", "²",  "cʰ",  "chh", "ch",  "palatal",   "stop",       0, 1),
    ("j",   "ज", "ச", "ஜ", "",   "ɟ",   "j",   "j",   "palatal",   "stop",       1, 0),
    ("jh",  "झ", "ச", "ஜ", "²",  "ɟʰ",  "jh",  "jh",  "palatal",   "stop",       1, 1),
    ("nj",  "ञ", "ஞ", "ஞ", "",   "ɲ",   "ny",  "ñ",   "palatal",   "nasal",      1, 0),
    ("tx",  "ट", "ட", "ட", "",   "ʈ",   "t",   "ṭ",   "retroflex", "stop",       0, 0),
    ("txh", "ठ", "ட", "ட", "²",  "ʈʰ",  "th",  "ṭh",  "retroflex", "stop",       0, 1),
    ("dx",  "ड", "ட", "ட", "³",  "ɖ",   "d",   "ḍ",   "retroflex", "stop",       1, 0),
    ("dxh", "ढ", "ட", "ட", "⁴",  "ɖʰ",  "dh",  "ḍh",  "retroflex", "stop",       1, 1),
    ("nx",  "ण", "ண", "ண", "",   "ɳ",   "n",   "ṇ",   "retroflex", "nasal",      1, 0),
    ("t",   "त", "த", "த", "",   "t̪",   "t",   "t",   "dental",    "stop",       0, 0),
    ("th",  "थ", "த", "த", "²",  "t̪ʰ",  "th",  "th",  "dental",    "stop",       0, 1),
    ("d",   "द", "த", "த", "³",  "d̪",   "d",   "d",   "dental",    "stop",       1, 0),
    ("dh",  "ध", "த", "த", "⁴",  "d̪ʰ",  "dh",  "dh",  "dental",    "stop",       1, 1),
    ("n",   "न", "ந", "ந", "",   "n",   "n",   "n",   "dental",    "nasal",      1, 0),
    ("nn",  "ऩ", "ன", "ன", "",   "n",   "n",   "ṉ",   "alveolar",  "nasal",      1, 0),   # Tamil ன
    ("p",   "प", "ப", "ப", "",   "p",   "p",   "p",   "labial",    "stop",       0, 0),
    ("ph",  "फ", "ப", "ப", "²",  "pʰ",  "ph",  "ph",  "labial",    "stop",       0, 1),
    ("b",   "ब", "ப", "ப", "³",  "b",   "b",   "b",   "labial",    "stop",       1, 0),
    ("bh",  "भ", "ப", "ப", "⁴",  "bʰ",  "bh",  "bh",  "labial",    "stop",       1, 1),
    ("m",   "म", "ம", "ம", "",   "m",   "m",   "m",   "labial",    "nasal",      1, 0),
    ("y",   "य", "ய", "ய", "",   "j",   "y",   "y",   "palatal",   "approximant", 1, 0),
    ("r",   "र", "ர", "ர", "",   "ɾ",   "r",   "r",   "alveolar",  "tap",        1, 0),
    ("rx",  "ऱ", "ற", "ற", "",   "r",   "r",   "ṟ",   "alveolar",  "trill",      1, 0),   # Tamil ற
    ("l",   "ल", "ல", "ல", "",   "l",   "l",   "l",   "alveolar",  "lateral",    1, 0),
    ("lx",  "ळ", "ள", "ள", "",   "l",   "l",   "ḷ",   "retroflex", "lateral",    1, 0),   # Tamil ள
    ("zh",  "ऴ", "ழ", "ழ", "",   "ɽ",   "zh",  "ḻ",   "retroflex", "approximant", 1, 0),  # Tamil ழ
    ("v",   "व", "வ", "வ", "",   "v",   "v",   "v",   "labial",    "approximant", 1, 0),
    ("sh",  "श", "ச", "ஶ", "",   "ɕ",   "sh",  "ś",   "palatal",   "fricative",  0, 0),
    ("sx",  "ष", "ச", "ஷ", "",   "ʂ",   "sh",  "ṣ",   "retroflex", "fricative",  0, 0),
    ("s",   "स", "ச", "ஸ", "",   "s",   "s",   "s",   "alveolar",  "fricative",  0, 0),
    ("h",   "ह", "க", "ஹ", "",   "ɦ",   "h",   "h",   "glottal",   "fricative",  1, 0),
    # nukta sounds of Hindi (Perso-Arabic loans)
    ("q",   "क़", "க", "க", "",   "q",   "q",   "q",   "uvular",    "stop",       0, 0),
    ("x",   "ख़", "க", "ஃக", "",  "x",   "kh",  "x",   "velar",     "fricative",  0, 0),
    ("gq",  "ग़", "க", "க", "",   "ɣ",   "gh",  "ġ",   "velar",     "fricative",  1, 0),
    ("z",   "ज़", "ச", "ஃஜ", "",  "z",   "z",   "z",   "alveolar",  "fricative",  1, 0),
    ("f",   "फ़", "ப", "ஃப", "",  "f",   "f",   "f",   "labial",    "fricative",  0, 0),
    ("dxq", "ड़", "ட", "ட", "",   "ɽ",   "r",   "ṛ",   "retroflex", "flap",       1, 0),
    ("dxqh", "ढ़", "ட", "ட", "",  "ɽʱ",  "rh",  "ṛh",  "retroflex", "flap",       1, 1),
]
CONSONANTS = {s: {"deva": d, "t0": t0, "t1": t1, "sup": sup, "ipa": ipa, "lat": lat, "iso": iso, "place": pl, "manner": mn, "voice": v, "asp": a}
              for s, d, t0, t1, sup, ipa, lat, iso, pl, mn, v, a in _C}
SYMBOLS = set(VOWELS) | set(CONSONANTS)
FORMS = ("D", "T0", "T1", "T2", "L0", "L1")
VIRAMA, PULLI = "्", "்"


def parse(sounds: str) -> list[list[str]]:
    """A sound string -> words -> symbols. Words are separated by ' / ' (a name of two words: 'r aa m / k u m aa r')."""
    words = [w.split() for w in sounds.split("/")]
    for w in words:
        bad = [s for s in w if s not in SYMBOLS]
        if bad or not w:
            raise ValueError(f"unknown or empty symbols {bad} in {sounds!r}")
    return words


def deva_word(word: list[str]) -> str:
    """Devanagari: consonant clusters with virama, matras, the inherent a unwritten; a word-final consonant is left
    bare (Hindi drops the final schwa in reading)."""
    out = []
    for i, s in enumerate(word):
        nxt = word[i + 1] if i + 1 < len(word) else None
        if s in VOWELS:
            if i == 0 or word[i - 1] in VOWELS:
                out.append(VOWELS[s]["deva"][0])          # a vowel after a consonant was written with it
            continue
        out.append(CONSONANTS[s]["deva"])
        if nxt in VOWELS:
            out.append(VOWELS[nxt]["deva"][1])
        elif nxt is not None:
            out.append(VIRAMA)
    return unicodedata.normalize("NFC", "".join(out))


def tamil_word(word: list[str], form: str = "T1") -> str:
    """Tamil script (T0, T1 or T2): every consonant without a vowel after it takes the pulli; the dental n is ந at
    the start of a word or before a dental stop and ன elsewhere (Tamil spelling); T2 puts the superscript after the
    syllable."""
    if form not in ("T0", "T1", "T2"):
        raise ValueError(form)
    out = []
    for i, s in enumerate(word):
        nxt = word[i + 1] if i + 1 < len(word) else None
        if s in VOWELS:
            if i == 0 or word[i - 1] in VOWELS:
                out.append(VOWELS[s]["tam"][0])
            continue
        info = CONSONANTS[s]
        letter = info["t0"] if form == "T0" else info["t1"]
        if s == "n":
            letter = "ந" if i == 0 or nxt in ("t", "th", "d", "dh") else "ன"
        out.append(letter + (VOWELS[nxt]["tam"][1] if nxt in VOWELS else PULLI))
        if form == "T2" and info["sup"]:
            out.append(info["sup"])
    return unicodedata.normalize("NFC", "".join(out))


def latin_word(word: list[str], form: str = "L0") -> str:
    """L0: a common romanisation (long a/i at the end of a word written a/i, as in Deepa, Ravi); L1: ISO 15919."""
    out = []
    for i, s in enumerate(word):
        info = VOWELS.get(s) or CONSONANTS[s]
        if form == "L1":
            out.append(info["iso"])
            continue
        x = info["lat"]
        if i == len(word) - 1 and s in ("aa", "ii"):
            x = s[0]
        if s == "ng" and i + 1 < len(word) and word[i + 1] in ("k", "g", "kh", "gh"):
            x = "n"                                        # Ilango, not Ilanggo
        out.append(x)
    text = "".join(out)
    return text[:1].upper() + text[1:]


def render(sounds: str, form: str) -> str:
    words = parse(sounds)
    if form == "D":
        return " ".join(deva_word(w) for w in words)
    if form in ("T0", "T1", "T2"):
        return " ".join(tamil_word(w, form) for w in words)
    if form in ("L0", "L1"):
        return " ".join(latin_word(w, form) for w in words)
    raise ValueError(f"unknown form {form!r}")


def ipa(sounds: str) -> list[str]:
    """The sounds as tokens of the Hindi IPA phone recogniser, words separated by its delimiter '|'."""
    out = []
    for w in parse(sounds):
        if out:
            out.append("|")
        out += [(VOWELS.get(s) or CONSONANTS[s])["ipa"] for s in w]
    return out


def flip(a: str, b: str) -> list[tuple[int, str, str]]:
    """Where two sound strings of the same length differ: [(position, symbol in a, symbol in b)]."""
    x, y = a.split(), b.split()
    if len(x) != len(y):
        raise ValueError(f"{a!r} and {b!r} differ in length")
    return [(i, s, t) for i, (s, t) in enumerate(zip(x, y)) if s != t]


# ------------------------------------------------------------------------------------------------------ from script
_TA_CONS = {"க": "k", "ங": "ng", "ச": "c", "ஞ": "nj", "ட": "tx", "ண": "nx", "த": "t", "ந": "n", "ப": "p", "ம": "m", "ய": "y",
            "ர": "r", "ல": "l", "வ": "v", "ழ": "zh", "ள": "lx", "ற": "rx", "ன": "nn", "ஜ": "j", "ஷ": "sx", "ஸ": "s", "ஹ": "h",
            "ஶ": "sh"}
_TA_IND = {"அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ii", "உ": "u", "ஊ": "uu", "எ": "e", "ஏ": "ee", "ஐ": "ai", "ஒ": "o", "ஓ": "oo",
           "ஔ": "au"}
_TA_SIGN = {"ா": "aa", "ி": "i", "ீ": "ii", "ு": "u", "ூ": "uu", "ெ": "e", "ே": "ee", "ை": "ai", "ொ": "o", "ோ": "oo", "ௌ": "au"}
_VOICED = {"k": "g", "c": "s", "tx": "dx", "t": "d", "p": "b"}
_NASAL_BEFORE = {"ng", "nj", "nx", "n", "m", "nn"}


def tamil_symbols(word: str) -> list[str] | None:
    """A Tamil word -> inventory symbols, with the usual allophony of Tamil stops: voiceless at the start of a word and
    when doubled, voiced after a nasal and between vowels (ச between vowels and at the start as s). None if a character
    is outside the table."""
    w = unicodedata.normalize("NFC", word)
    syms, i = [], 0
    while i < len(w):
        ch = w[i]
        if ch in _TA_IND:
            syms.append(_TA_IND[ch]); i += 1
            continue
        if ch not in _TA_CONS:
            return None
        syms.append(_TA_CONS[ch])
        nxt = w[i + 1:i + 2]
        if nxt in _TA_SIGN:
            syms.append(_TA_SIGN[nxt]); i += 2
        elif nxt == PULLI:
            i += 2
        else:
            syms.append("a"); i += 1
    out = list(syms)
    for k, s in enumerate(syms):
        if s not in _VOICED:
            continue
        prev = syms[k - 1] if k else None
        nxt = syms[k + 1] if k + 1 < len(syms) else None
        if k == 0:
            out[k] = "s" if s == "c" else s
        elif prev == s:                                    # doubled: voiceless
            continue
        elif s == "c" and prev not in VOWELS and prev not in _NASAL_BEFORE:
            out[k] = "s"                                   # ச after another consonant (தமிழ்செல்வன்: tamizhselvan)
        elif prev in _NASAL_BEFORE or (prev in VOWELS and nxt in VOWELS):
            out[k] = "j" if (s == "c" and prev in _NASAL_BEFORE) else _VOICED[s]
    return out


def deva_symbols(word: str) -> list[str] | None:
    """A Devanagari word -> inventory symbols with Hindi schwa deletion (final, and V C _ C V)."""
    from eval.experiments.ps_optional.probe_job import (
        _DEVA_CONS,
        _DEVA_IND,
        _DEVA_MATRA,
        _PLACE_NASAL,
    )
    w = unicodedata.normalize("NFC", word)
    syms, inherent, i = [], [], 0
    while i < len(w):
        ch, two = w[i], w[i:i + 2]
        if two in _DEVA_CONS:
            cons, i = _DEVA_CONS[two], i + 2
        elif ch in _DEVA_CONS:
            cons, i = _DEVA_CONS[ch], i + 1
        elif ch in _DEVA_IND:
            v = _DEVA_IND[ch]
            if v == "rq":
                return None
            syms.append(v); inherent.append(False); i += 1
            continue
        elif ch == "ं":
            nxt = w[i + 1:i + 2]
            place = CONSONANTS[_DEVA_CONS[nxt]]["place"] if nxt in _DEVA_CONS else None
            syms.append(_PLACE_NASAL.get(place, "n")); inherent.append(False); i += 1
            continue
        elif ch in "ँ़":
            i += 1
            continue
        else:
            return None
        syms.append(cons); inherent.append(False)
        nxt = w[i:i + 1]
        if nxt in _DEVA_MATRA:
            v = _DEVA_MATRA[nxt]
            if v == "rq":
                return None
            syms.append(v); inherent.append(False); i += 1
        elif nxt == VIRAMA:
            i += 1
        else:
            syms.append("a"); inherent.append(True)
    if syms and inherent[-1] and len(syms) > 2 and (syms[-3] in VOWELS or syms[-2] not in ("r", "y", "v")):
        syms.pop(); inherent.pop()        # a final schwa goes, except after a conjunct ending in r, y, v (dharmendra, indra)
    k = len(syms) - 3
    while k >= 2:
        if inherent[k] and syms[k - 1] not in VOWELS and syms[k - 2] in VOWELS and syms[k + 1] not in VOWELS and syms[k + 2] in VOWELS:
            del syms[k]; del inherent[k]
        k -= 1
    return syms
