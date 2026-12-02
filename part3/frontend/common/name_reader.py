"""The name reader: how a NAME word is spelled in the reply's script (``RIME_NAMES=reader``, the default since 2 Dec).

    nt = make_reader(tl)                               # nt(core, lang) -> reading; pipeline.make_name_translit's reader mode
    run_readings(cores, lang, phrase_table(), words)   # what a run of NAME words fixes for its words (LiveXlit)

Promoted from the name-path study (``frontend/experiments/name_path/README.md``; "run N" below is that study's round N). It lives
in the xlit seam only (the NAME resolver is unchanged: the TTS gets plain text, so tagging a Latin run ``en`` buys nothing and
splits a glued ending off: ``Collegeல`` -> ``College ல``, run 1). ``steps`` turns steps off one at a time. Order per piece:

    (per word: a possessive 's -> the stem's reading and an s, Kumar's -> कुमार्स, run 4) native letters -> as written; single
    letter -> capital (an initial); an all-capital acronym of the plain path's acronym table (``acronyms.tsv``) as that table
    reads it: spelled -> its capitals spaced (ICICI; Tamil IndicXlit reads ஐசிசி), word -> its word form (AIIMS -> aims), run 8;
    the pair's hand-written function words (ji, ko; ``source`` = hand in function_words.tsv: jude -> जुड़े from the pool rows,
    run 1; before the table since run 7: Tamil Anna is அண்ணா, the table's person அன்னா); names table (an alias-only spelling gives
    way to the lexicon, run 7: Basu -> वसु); a title the renderer reads before a name (name_titles.tsv, capitalised: Dr -> Doctor,
    Smt -> श्रीमती, run 3); English function words stay English (of, The, and); English abbreviations expand (Pvt -> Private);
    the gazetteer word lexicon (``name_lexicon.tsv``); a piece with no vowel letter (MG; y is a vowel: Lynn) whose IndicXlit
    top-1 does not spell its letters -> its capitals spaced (run 8); IndicXlit n-best, skipping a candidate that spells the
    piece's Latin letters (om -> ओएम = O M, ji -> जेआई = J I) on a short non-capital piece; IndicXlit top-1.

The lexicon is not gated by IndicXlit's n-best (run 3: the gate kept मिर्ज़ा and மெட்ராஸ் out and let அல்பேர்ட் in). What keeps a
Wikipedia convention out is the lexicon's own build (``frontend/data/build_name_lexicon.py``: purist Tamil spellings dropped,
Indian entities only for Tamil). The letter guard matches a candidate against the English letter names of the piece, letter by
letter (``LETTER_NAMES``); an earlier guard (an independent vowel after the first letter) also hit Sai साई and Rai राई (run 3).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from functools import lru_cache

from frontend.common import lexicon as fe_lexicon
from frontend.common import names, scripts, short_forms
from shared.paths import FRONTEND_DATA

STEPS = ("possessive", "apostrophe", "split", "fold", "letter", "hand", "alias", "title", "en_function", "en_abbr", "lexicon",
         "acronym", "spelled")
# an apostrophe between letters: IndicXlit reads the word without it (mcdonalds -> मैकडोनाल्ड्स, dsouza -> डिसूजा) and with it
# splits the word (McDonald's -> मैकडोनलडास, D'Souza -> दसौज़ा, Mary's -> मरयास)
_APOS = re.compile(r"(?<=[A-Za-z])['’](?=[A-Za-z])")
# English words a name shares with English text; IndicXlit spells them as letters (of -> ओएफ) or misreads them (The -> थे)
EN_FUNCTION = frozenset({"of", "the", "and", "for", "at", "on", "in", "by", "to", "with", "from", "an", "&",
                         "sir", "madam", "mam", "maam"})          # an address word swallowed into the span (sir -> சிர், Tamil says சார்)
# a possessive 's: IndicXlit reads Kumar's as कुमारों (Kumars, an oblique plural) and Karthik's as कार्थिक्स (the table says
# कार्तिक), run 4: the stem is read as a name and the s is added in the script; after a hissing sound the s is not said (Ramesh's
# -> रमेश, as IndicXlit also does: रमेश्स is not said)
_POSS = re.compile(r"(?<=[A-Za-z])['’]s$")
_HISS = re.compile(r"(?:s|sh|ch|z|x|ce|ge|j)$", re.I)
_DEVA_CONS = re.compile(r"[\u0915-\u0939\u0958-\u095F\u093C]$")       # ends on a consonant with its inherent a (or a nukta)


def add_s(native: str, lang: str) -> str:
    """the possessive s after a name read in ``lang``'s script (राहुल -> राहुल्स, प्रिया -> प्रियास, ராகுல் -> ராகுல்ஸ்)"""
    if lang == "hi" and re.search("[\u0900-\u097F]$", native):
        return native + ("्स" if _DEVA_CONS.search(native) else "स")
    if lang == "ta" and re.search("[\u0B80-\u0BFF]$", native):
        return native + "ஸ்"
    return native + ("'s" if re.search(r"(?:^| )[A-Z]$", native) else "s")    # S B I's: a spelled acronym keeps its letters


_GLUE = re.compile(r"(?<=[A-Za-z])([-./])(?=[A-Za-z])")       # Rahul-ji, R.Karthik, Kamal-kku, Rahul/Rohit: a hyphen, dot or slash
# a web ending after a dot is said with the dot (Shaadi.com -> शादी डॉट कॉम, the Wikipedia title; the split alone gave शादी कॉम, run 4)
TLD = frozenset({"com", "in", "org", "net", "co", "io", "ai", "app"})
_NATIVE = re.compile(scripts.ANY)
SHORT = 3                                                       # pieces this short (and not all capitals) get the letter-spelling guard
# English letter names as IndicXlit writes them when it spells a word's letters (ओएम = O M, जेआई = J I, யுஎஸ் = U S)
LETTER_NAMES = {
    "hi": {"a": "ए|ऐ", "b": "बी|बि", "c": "सी|सि", "d": "डी|डि", "e": "ई|इ", "f": "एफ़|एफ", "g": "जी|जि", "h": "एच|हेच",
           "i": "आई|आइ", "j": "जे|जै", "k": "के|की|कै", "l": "एल", "m": "एम", "n": "एन", "o": "ओ|ऑ", "p": "पी|पि", "q": "क्यू",
           "r": "आर", "s": "एस", "t": "टी|टि", "u": "यू|यु", "v": "वी|वि", "w": "डब्ल्यू|डबल्यू", "x": "एक्स", "y": "वाई|वाय",
           "z": "ज़ेड|जेड|ज़ी"},
    "ta": {"a": "ஏ|எ", "b": "பி|பீ", "c": "சி|சீ", "d": "டி|டீ", "e": "ஈ|இ", "f": "எஃப்|எப்", "g": "ஜி|ஜீ", "h": "எச்|ஹெச்",
           "i": "ஐ|ஆய்", "j": "ஜே|ஜெ", "k": "கே|கெ", "l": "எல்", "m": "எம்", "n": "என்", "o": "ஓ|ஒ", "p": "பி|பீ",
           "q": "க்யூ|கியூ", "r": "ஆர்", "s": "எஸ்", "t": "டி|டீ", "u": "யு|யூ", "v": "வி|வீ", "w": "டபிள்யூ|டபிள்யு",
           "x": "எக்ஸ்", "y": "வை|வய்", "z": "இசட்|ஜெட்"},
}
nfc = lambda s: unicodedata.normalize("NFC", s)


@lru_cache(maxsize=1)
def hand_words() -> dict[str, dict[str, str]]:
    """{lang: {word: native}} for the hand-written rows of function_words.tsv (source = hand)"""
    out: dict[str, dict[str, str]] = {}
    for line in (FRONTEND_DATA / "function_words.tsv").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) >= 4 and cols[3] == "hand":
            out.setdefault(cols[1], {})[cols[0].lower()] = cols[2]
    return out


@lru_cache(maxsize=1)
def acronyms() -> dict[str, tuple[str, str]]:
    """{TOKEN: (reading, word_form)}: the plain path's acronym table (frontend/data/acronyms.tsv; spelled / word / either)"""
    return {t.upper(): (v["reading"], v["word_form"]) for t, v in fe_lexicon.acronyms().items()}


def spells_letters(cand: str, word: str, lang: str) -> bool:
    """the candidate is the English letter names of the word, letter by letter (ओएम for om; साई for sai is not)"""
    names_ = LETTER_NAMES.get(lang)
    if not names_ or not re.fullmatch(r"[A-Za-z]+", word):
        return False
    return re.fullmatch(nfc("".join(f"(?:{names_[c]})" for c in word.lower())), nfc(cand)) is not None


# an English short word whose reading in a name hangs on its place in the run (titles.tsv: "St ... context decides"):
# (before a capitalised word, after a word); None = no reading there (Rd before a name, Mt after one)
POSITIONAL = {"st": ("Saint", "Street"), "rd": (None, "Road"), "mt": ("Mount", None), "ave": (None, "Avenue")}


@lru_cache(maxsize=1)
def titles() -> dict[str, tuple[str, str]]:
    """{key: (lang, spoken)}: every title of name_titles.tsv (Dr, Smt, Mohd, Pt, Fr), less the positional ones (St); inside a
    NAME span the tag already says name, so the dot_cue = 1 limit (a title even where the tagger said plain) does not apply"""
    from frontend.common.reading import tables
    return {r["short"]: (r["lang"], r["spoken"]) for r in tables.rows("name_titles")
            if r["short"] not in POSITIONAL and r["spoken"].lower() != r["short"]}


@lru_cache(maxsize=1)
def table_aliases() -> frozenset[str]:
    """lower-case Latin spellings that are only a names.tsv alias (a row's later spelling, no row's first): the alias audit
    (run 7) found 4 of 141 read as another name (Basu -> वसु, Bandyopadhyay, Chattopadhyay, Vetrivel); the lexicon had all 4 right"""
    firsts, rest = set(), set()
    for lat, _, _ in names.table().values():
        firsts.add(lat[0].lower())
        rest.update(v.lower() for v in lat[1:])
    return frozenset(rest - firsts)


def fold(p: str) -> str:
    """Latin letters with diacritics as plain letters, when that leaves plain letters (José -> Jose, Müller -> Muller; IndicXlit
    returns a word with é as written, run 4)"""
    if p.isascii():
        return p
    q = "".join(c for c in unicodedata.normalize("NFKD", p) if not unicodedata.combining(c))
    return q if q.isascii() else p


def lex_word(w: str) -> str:
    """a Latin word as the lexicon sees it, built and looked up the same way: edge dots and quotes off, an apostrophe between
    letters dropped, diacritics folded (McDonald's -> McDonalds, José -> Jose); its key in ``name_lexicon.tsv`` /
    ``name_phrases.tsv`` is this in lower case (``lex_key``)"""
    return fold(_APOS.sub("", w.strip(".'’")))


def lex_key(w: str) -> str:
    return lex_word(w).lower()


def read_piece(p: str, lang: str, tl, table: Callable[[str, str], str], steps=STEPS, lexicon: dict | None = None,
               whole: bool = True) -> str:
    """One piece of a name word (no whitespace, no hyphen or dot between letters); ``whole``: the piece is the whole word."""
    if not p or _NATIVE.search(p):
        return p
    if "fold" in steps:
        p = fold(p)
    if "letter" in steps and re.fullmatch(r"[A-Za-z]", p):
        return p.upper()                                         # an initial: a letter, said in English as codes spell letters
    if "acronym" in steps and len(p) >= 2 and p.isupper() and p.isalpha() and p in acronyms():
        reading, form = acronyms()[p]                            # before the hand words: JEE is not जी, FIR is not फिर
        if reading == "spelled":
            return " ".join(p)                                   # as a LETTERS span reads it (render.py letters_if_caps)
        if reading == "word" and form:                           # AIIMS -> aims -> ஏம்ஸ்; either (PIN, SIM): on below
            said = tl.name(form, lang)                           # Hindi IndicXlit spells aims (एआईएमएस): the word as written (एम्स)
            return tl.name(p, lang) if spells_letters(said, form, lang) else said
    low = p.lower()
    if "hand" in steps and low in hand_words().get(lang, {}):
        return hand_words()[lang][low]                           # before the table: Tamil Anna is அண்ணா, the table's person அன்னா (run 7)
    known = table(p, lang)
    if known != p:
        if "alias" in steps and lexicon and low in table_aliases() and low in lexicon.get(lang, {}):
            return lexicon[lang][low]                            # a table alias is a guess (Basu -> वसु): the gazetteer's spelling (run 7)
        return known
    if "title" in steps and p[:1].isupper() and low in titles():
        tlang, spoken = titles()[low]                            # as the TITLE class reads it: an English title stays English
        if tlang == "en":                                        # (Doctor), a hi / ta one is a word of the reply's language
            return spoken
        return read_word(spoken, lang, tl, table, tuple(s for s in steps if s != "title"))   # Shri -> Shri: no loop
    if "en_function" in steps and low in EN_FUNCTION:
        return p                                                 # stays English
    if "en_abbr" in steps:                                       # a whole word is tagged (NAME): the ``on = tag`` rows count
        hit = short_forms.lookup([p], 0, "en", plain=not whole)  # (Bros, Corp, Co); a piece of Co-operative is not Company
        if hit and hit[2] == "abbr":
            exp = hit[0]
            return exp[0].upper() + exp[1:] if p[:1].isupper() else exp
    if "lexicon" in steps and lexicon and low in lexicon.get(lang, {}):
        return lexicon[lang][low]                                # not gated by IndicXlit's n-best: the gate kept मिर्ज़ा out (run 3)
    if ("acronym" in steps and len(p) >= 2 and re.fullmatch(r"[A-Za-z]+", p) and not re.search(r"[aeiouy]", low)
            and not spells_letters(tl.name(p, lang), p, lang)):
        return " ".join(p.upper())                               # no vowel: letters (MG); IndicXlit's word (மேக்) is not (run 8)
    if ("spelled" in steps and len(p) <= SHORT and not p.isupper() and re.fullmatch(r"[A-Za-z]+", p)
            and re.search(r"[aeiouy]", low)):                    # a piece with no vowel (Mk, jd) is letters: spelled is right
        cands = tl.nbest(p, lang) if hasattr(tl, "nbest") else []
        if cands and spells_letters(cands[0], p, lang):
            for c in cands[1:]:
                if not spells_letters(c, p, lang):
                    return c
    return tl.name(p, lang)


def read_word(w: str, lang: str, tl, table=names.native, steps=STEPS, lexicon: dict | None = None) -> str:
    if ("possessive" in steps and _POSS.search(w) and table(w, lang) == w and w.lower() not in titles()
            and not (lexicon and lex_key(w) in lexicon.get(lang, {}))):     # Domino's: the gazetteer's own spelling first
        stem = w[:-2]
        native = read_word(stem, lang, tl, table, steps, lexicon)
        return native if _HISS.search(stem) else add_s(native, lang)
    if "apostrophe" in steps and table(w, lang) == w and w.lower() not in titles():
        w = _APOS.sub("", w)                                     # McDonald's -> McDonalds, D'Souza -> DSouza (run 3); Hon'ble stays
    parts = _GLUE.split(w) if "split" in steps else [w]         # piece, glue, piece, ...
    pieces = parts[:1]
    for glue, p in zip(parts[1::2], parts[2::2]):
        pieces += ["dot", p] if glue == "." and p.lower() in TLD else [p]
    return " ".join(read_piece(p, lang, tl, table, steps, lexicon, len(pieces) == 1) for p in pieces)


def make_rule_translit(tl, table=names.native, steps=STEPS, lexicon: dict | None = None) -> Callable[[str, str], str]:
    """``lexicon``: {lang: {lower-case Latin word: native}} (NFC); off when None (``make_reader`` loads the shipped one)"""
    def name_translit(core: str, lang: str) -> str:
        return " ".join(read_word(w, lang, tl, table, steps, lexicon) for w in core.split())
    return name_translit


def phrase_readings(cores: list[str], lang: str, phrases: dict) -> list[str | None]:
    """the gazetteer phrase reading of each word of a run of NAME words (longest match first, two words or more), None where no
    phrase covers the word: Anna Nagar -> அண்ணா நகர் although the word Anna alone reads அன்னா"""
    out: list[str | None] = [None] * len(cores)
    ph = phrases.get(lang, {})
    i = 0
    while i < len(cores):
        for j in range(len(cores), i + 1, -1):
            hit = ph.get(" ".join(lex_key(c) for c in cores[i:j]))
            if hit and len(hit.split()) == j - i:
                out[i:j] = hit.split()
                i = j
                break
        else:
            i += 1
    return out


def run_readings(cores: list[str], lang: str, phrases: dict | None = None, words: list[str] | None = None) -> list[str | None]:
    """what a run of NAME words fixes for its words (None: the word's own reading). ``cores``: the run's words without edge
    punctuation, numbers included; ``words``: the same words as written. In order: a gazetteer phrase (``phrase_readings``);
    a positional word (``POSITIONAL``: St before a capitalised word is Saint, St. Mary's; after a word Street, Park St.); an
    English short form a number after it decides (``short_forms``, Gate No. 4 -> Number, Vol 2 -> Volume). A dot alone
    decides nothing here: a name can end a sentence (Max. -> maximum)."""
    out = phrase_readings(cores, lang, phrases) if phrases else [None] * len(cores)
    for k, c in enumerate(cores):
        if out[k] is not None or not c[:1].isalpha():
            continue
        pos = POSITIONAL.get(c.lower())
        if pos and c[:1].isupper():
            if k + 1 < len(cores) and cores[k + 1][:1].isupper():
                out[k] = pos[0]
            elif k > 0:
                out[k] = pos[1]
        elif words and k + 1 < len(words) and words[k + 1][:1].isdigit():
            hit = short_forms.lookup(words, k, "en")
            if hit and hit[2] == "abbr":
                out[k] = hit[0][0].upper() + hit[0][1:] if c[:1].isupper() else hit[0]
    return out


def english_ending(words: list[str], i: int) -> str | None:
    """Word ``i`` of a NAME read in English (``.en``: a brand, a company) said in full when it is an English short form that is
    no word (``on = plain`` in short_forms.tsv: Pvt -> Private, Ltd -> Limited, Govt -> Government) or a company ending
    (``abbr_final``: Co -> Company, Corp -> Corporation); a brand word that is also a short form stays (Galaxy Tab, Google Docs).
    The tagger puts the ending inside the name (Reliance Industries Ltd., 2 Dec: tag_check.py of the study)."""
    core = words[i].strip(".,!?;:()\"'“”‘’")
    if not re.fullmatch(r"[A-Za-z]+", core):
        return None
    hit = short_forms.lookup(words, i, "en", plain=core.lower() not in short_forms.final_abbr())
    if not hit or hit[2] != "abbr":
        return None
    return hit[0][0].upper() + hit[0][1:] if core[:1].isupper() else hit[0]


def own_dot(word: str) -> bool:
    """the dot after this word is its own, not a full stop, when the word ends a NAME (the renderer drops it before a word that
    starts no sentence): an English short form (Ltd., Co., Pvt.), a name title (Jr., Sr.) or a positional word (St., Rd.)"""
    core = word.rstrip(".").lower()
    if not re.fullmatch(r"[a-z]+", core):
        return False
    if core in short_forms.final_abbr() or core in titles() or core in POSITIONAL:
        return True
    hit = short_forms.lookup([core + "."], 0, "en")
    return hit is not None and hit[2] == "abbr"


def _load(table: str) -> dict[str, dict[str, str]]:
    """{lang: {lower-case Latin key: native}} of a ``lang latin native`` table in frontend/data (NFC)"""
    out: dict[str, dict[str, str]] = {}
    lines = [x for x in (FRONTEND_DATA / table).read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    for line in lines[1:]:
        lang, latin, native = line.split("\t")
        out.setdefault(lang, {})[latin] = nfc(native)
    return out


@lru_cache(maxsize=1)
def word_table() -> dict[str, dict[str, str]]:
    """the gazetteer word lexicon (name_lexicon.tsv): Nagar -> नगर (IndicXlit नागर), Salai -> சாலை"""
    return _load("name_lexicon.tsv")


@lru_cache(maxsize=1)
def phrase_table() -> dict[str, dict[str, str]]:
    """whole gazetteer titles (name_phrases.tsv, two words or more; key = the words' ``lex_key`` joined by a space): Anna Nagar
    -> அண்ணா நகர் although Anna alone reads அன்னா"""
    return _load("name_phrases.tsv")


def make_reader(tl, table=names.native, steps=STEPS, lexicon: dict | None = None) -> Callable[[str, str], str]:
    """the reader over a transliterator (``tl``: ``name(text, lang)``; ``nbest(word, lang)`` for the letter guard, optional);
    ``lexicon`` default: ``name_lexicon.tsv``"""
    return make_rule_translit(tl, table, steps, word_table() if lexicon is None else lexicon)
