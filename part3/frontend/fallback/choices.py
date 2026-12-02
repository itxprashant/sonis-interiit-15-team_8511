"""What the fallback model may say for a span, when code can decide it.

    opts = options(req)      # None: the model writes freely; []: no model, the rules read the span;
                             # one reading: no model, use it; several: the model picks one (grammar.choice_grammar);
                             # a Template: listed parts locked, free words where marked (grammar.template_grammar)

A span holding a digit never reaches free generation: a 1B model misspells numbers (Tamil 6-7 digit amounts 2 of 32 right),
so the number words come from the renderer's own parser and verbalisers. Acronyms are locked the same way: the model
doubled and dropped letters (icici -> "I C I I C I"). What is offered:

    commas, a currency or unit, lakh/crore    the whole number only; the written Indic words kept (₹10 लाख, 27 फीसदी)
    leading zero, or 9+ digits                digit by digit only
    digits with gaps (1 9 66, 500 500)        each group as a number, joined, or digit by digit
    bare number                               the whole number; 1000-2099 also as a year; rupees only when typed MONEY,
                                              a clock time only when typed DATETIME
    a written ordinal (13वें, 12-வது, 5th)    the ordinal only, with the written ending
    number then a table unit (6 months, 3 yrs) code reads it: an English unit word with an English number, a short form
                                              in English or in the pair's language (data/measure_units.tsv)
    number then other words (4din, 12 parathe) the number locked; Indic words kept as written, Latin words free (Template)
    digits in any other shape (Sec377, 10+2)  [] (the rules read it); when the rules themselves could not parse the span
                                              (reason "parse": 1-0-1, 3:2, 87*, 1 dollar =78 rupiya) every number is
                                              locked in place and the model writes only the words between (``unparsed``)
    LETTERS: Latin tokens (JBL, sms, IIT IIM) per token the letters "J B L" or the word "jbl": the model picks; the
                                              acronym table decides a token in capitals, dotted letters are letters
    no digit, no Latin letter (दूसरी, एक मिनट)  [] (already as it is said)
    other words without digits (yrs, Rcpt.)   None: the model writes

Digit-by-digit is not offered for an ordinary bare number: PHONE and ID never escalate, the model never chose it (0 of 24),
and on 594 real bare spans cue words (OTP, card...) fired twice, both wrongly. Every list was checked against the 70k
old training rows (99.7% hold the gold reading; the rest are label-style differences). See LOGBOOK 2026-11-09/10.
"""
from __future__ import annotations

import collections
import functools
import re
import unicodedata
from dataclasses import dataclass

from frontend.common.lexicon import _rows, acronyms
from frontend.common.reading import namespace, tables
from frontend.common.reading.parse import native_to_en, parse_fact
from frontend.common.reading.readings import accepted, canonical
from frontend.common.reading.verbalisers import hindi
from frontend.fallback.grammar import leaks

_DEVA = re.compile("[ऀ-ॿ]")
_TAMIL = re.compile("[஀-௿]")
_LANGS = {"hi-en": ("hi", "en"), "ta-en": ("ta", "en"), "bho-en": ("hi", "en"), "en-en": ("en",)}
_PUNCT = " ,.;:()\"'!?-"
_CAPS = re.compile(r"[A-Z]{2,}")
MAX_OPTIONS = 40
_FAILED = collections.deque(maxlen=1000)                        # (kind, text) the verbalisers raised on: for audits
_HEAD = re.compile(r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\s?[-‐–]\s?\d+(?![\d-])|\d+(?:\.\d+)?)(?P<tail>\D.*)", re.DOTALL)   # 15, 1,500, 2-3
_HI_ORDINAL = re.compile(r"(\d+)\s?(वें|वीं|वाँ|वां|वे|वी)")
_ORDINAL_END = re.compile(r"(\d+)\s?-?\s?(?:வது|ஆவது|ம்|ஆம்|th|st|nd|rd)")
_TA_ORDINAL = re.compile(r"\d\s?-?(ஆம்|ம்)(?![஀-௿])")


@dataclass(frozen=True)
class Template:
    """A span read piece by piece. Each part is a list of readings (locked) or ``(FREE, n)``: at most n free words.
    ``src``: the written text behind each part (for the prompt; () when not recorded)."""
    parts: tuple
    src: tuple = ()


FREE = "free"


def _digits(s: str, lang: str) -> str:
    L = namespace()
    table = {"hi": L["HI_NUM"], "ta": L["TA_DIGIT"], "en": L["EN_ONES"]}[lang]
    return " ".join(table[int(c)] for c in s)


def _whole(n: int, lang: str) -> str:
    return namespace()[f"{lang}_int"](n)


def _years(n: int, lang: str) -> list[str]:
    L = namespace()
    if lang == "hi":
        return [L["hi_year"](n)]
    if lang == "en":
        y = L["en_year"](n)
        return y if isinstance(y, list) else [y]
    return [L["ta_int"](n)]


def _speakable(x: str, pair: str) -> bool:
    if re.search(r"\d", x) or not x.strip():
        return False
    return not (_DEVA.search(x) and pair not in ("hi-en", "bho-en")) and not (_TAMIL.search(x) and pair != "ta-en")


def _clean(x: str) -> bool:
    """Only readings we want the TTS to say: one script, none of the scorer's lenient variants."""
    if (_DEVA.search(x) or _TAMIL.search(x)) and re.search("[A-Za-z]", x):
        return False
    if re.search(r"\b(rupee|pm|am|of the|the)\b", x) and not re.search(r"^(the )?\w+ of \w+|^one rupee\b", x):
        return False
    if re.search("रुपए|ரூபா$|ரூ$", x):
        return False
    return not re.search(r"(\b\S+ \S+\b) \1", x)


def _parsed(text: str, pair: str, kinds=("AMT", "TIME", "DATE", "NUM", "PCT")) -> list[str]:
    if any(len(g) > 15 for g in re.findall(r"\d+", text)):
        return []
    out, seen = [], set()
    for s in dict.fromkeys([text, native_to_en(text)]):
        for kind in kinds:
            try:                                                         # a reading the verbalisers cannot make is no option
                spec = parse_fact(kind, s)
                if not spec or str(spec) in seen:
                    continue
                seen.add(str(spec))
                out += [canonical(spec, lang) for lang in _LANGS[pair]] + list(accepted(spec))
            except (TypeError, ValueError, KeyError, IndexError, OverflowError):
                _FAILED.append((kind, s))
    if re.match(r"[-−]", text):                                          # the lenient forms drop the minus
        out = [x for x in out if isinstance(x, str) and re.search("माइनस|minus|மைனஸ்", x)]
    out = list(dict.fromkeys(x for x in out if isinstance(x, str) and _speakable(x, pair) and _clean(x)))
    # the scorer's lenient unit forms are not readings to choose: a spelled unit (five K G) and "one hours"
    junk = {x for x in out if re.search(r"[a-z] [A-Z]( [A-Z])*$", x) and not re.search(r" [AP] M$", x)}
    junk |= {x for x in out if re.fullmatch(r"one [a-z]+s", x) and x[:-1] in out}
    return [x for x in out if x not in junk] or out


def number_options(surface: str, pair: str, hint: str | None = None) -> list[str]:
    """The readings of a span holding a digit; [] when code cannot read it."""
    t = surface.strip(_PUNCT)
    if re.match(r"\s*[-−]\s*[\d₹$€£]", surface.lstrip(_PUNCT.replace("-", ""))):   # -7.3%: the minus is part of the number
        t = "-" + t
    t = re.sub(r"^(Rs|INR)\.\s*", r"\1 ", re.sub(r"\s*/-?$", "", t))        # Rs. 2,800/-
    m = _HI_ORDINAL.fullmatch(t)
    if m and pair == "hi-en" and hindi.ordinal(m[1]).endswith("वां"):     # 13वें: keep the ending as written
        return [hindi.ordinal(m[1])[:-3] + m[2]]
    groups = re.findall(r"\d+", t)
    bare, gaps = bool(re.fullmatch(r"\d+", t)), bool(re.fullmatch(r"\d+( \d+)+", t))
    if re.fullmatch(r"[\d,]+(\.\d+)?|\d+( \d+)+", t):                 # a number alone: only its type can make it rupees or a time
        kinds = {"MONEY": ("AMT", "NUM"), "DATETIME": ("TIME", "DATE", "NUM")}.get(hint, ("NUM",))
    else:
        kinds = ("AMT", "TIME", "DATE", "NUM", "PCT")
    parsed = _parsed(t, pair, kinds)
    if not bare and not gaps:
        if not parsed and re.search(r"\d[ऀ-ॿ஀-௿]", t):                    # ₹25லட்சம்: a scale word glued to the number
            parsed = _parsed(re.sub(r"(\d)([ऀ-ॿ஀-௿])", r"\1 \2", t), pair)
        m = _ORDINAL_END.fullmatch(t)
        if m:                                                            # 12-வது, 5th: never the plain number
            parsed = [x for x in parsed if x not in {_whole(int(m[1]), lang) for lang in _LANGS[pair]}] or parsed
        return _as_written(t, parsed)[:MAX_OPTIONS]
    joined = "".join(groups)
    digit = [" ".join(_digits(g, lang) for g in groups) for lang in _LANGS[pair]]
    if bare and (joined[0] == "0" or len(joined) >= 9):
        opts = digit
    else:
        n = int(joined)
        whole = [_whole(n, lang) for lang in _LANGS[pair]]
        years = [y for lang in _LANGS[pair] for y in _years(n, lang)] if len(joined) == 4 and 1000 <= n <= 2099 else []
        each = [" ".join(_whole(int(g), lang) for g in groups) for lang in _LANGS[pair]]   # 500 500, 20 30: two numbers
        opts = each + whole + digit if gaps else parsed + whole + years
    return list(dict.fromkeys(x for x in opts if _speakable(x, pair)))[:MAX_OPTIONS]


@functools.cache
def _unit_short_forms() -> dict[str, str]:
    """Indic-script unit abbreviations, marked "X!" in measure_units.tsv, -> the Hindi word: किमी -> किलोमीटर."""
    return {x[:-1]: row[4].split(";")[0] for row in _rows("measure_units.tsv") for x in row[1].split(",")
            if x.endswith("!") and len(row) > 4 and row[4]}


_PERCENT = ("प्रतिशत", "फीसदी", "फ़ीसदी", "परसेंट", "சதவீதம்", "சதவிகிதம்")


@functools.cache
def _unit_words() -> dict[str, tuple]:
    """Latin unit surfaces of measure_units.tsv -> (kind, en singular, en plural, hi singular, hi plural, ta singular,
    ta plural). kind "en": the English word itself (months, working days); "abbr": a short form of it (yrs, kmph).
    Romanised Hindi and Tamil surfaces (din, varusham) are left out: their ending matters, the model writes them."""
    out = {}
    for row in _rows("measure_units.tsv"):
        cols = (list(row) + [""] * 8)[:8]
        en = {cols[2].lower(), cols[3].lower()}
        for x in cols[1].split(","):
            x = x.strip().lower()
            if not x or not re.fullmatch(r"[a-z][a-z /.]*", x) or len(x) == 1:
                continue
            if x in en:
                out[x] = ("en", *cols[2:8])
            elif not re.search("[aeiou]", x) or any(x in (e[:len(x)], e[:len(x) - 1] + "s") for e in en if e):
                out.setdefault(x, ("abbr", *cols[2:8]))                 # yrs, kg, kmph; min, sec: a cut English word
    return out


def _as_written(t: str, opts: list[str]) -> list[str]:
    """Drop readings that change what is written, when one keeps it: a last word already in an Indian script
    (20 परसेंट is not read प्रतिशत; ₹10 लाख keeps लाख) and a Tamil ordinal ending (1ஆம் தேதி is ஒன்றாம், not ஒன்று)."""
    last = t.split()[-1]
    if last in _PERCENT:                                                 # 27 फीसदी: the percent word as it is written
        opts = list(dict.fromkeys(" ".join(o.split()[:-1] + [last]) if o.split()[-1] in _PERCENT else o for o in opts))
    for w in t.split():                                                  # every written word: ஜனவரி 28 ஆம் தேதி keeps its month
        if (_DEVA.search(w) or _TAMIL.search(w)) and not re.search(r"\d", w) and w not in _unit_short_forms():
            opts = [o for o in opts if w in o.split()] or opts
    if _TA_ORDINAL.search(t):
        opts = [o for o in opts if re.search("ாம்|ஆம்|முதல்", o)] or opts
    return opts


_DOTTED_LETTERS = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]?")


def _letter_token(core: str) -> list[str]:
    """One Latin token of a LETTERS span: its letters, the word, or both when only context can tell. The table decides a
    token written in capitals; a lowercase one (it, us, sim) may be an ordinary word, so the model always picks there.
    Shouted-word counts are not used: they call UP and US words."""
    spelled, row = " ".join(core.upper()), acronyms().get(core.upper())
    if row and row["reading"] == "word" and row["word_form"]:
        return [row["word_form"]]
    if len(core) == 1 or (row and row["reading"] == "spelled" and core.isupper()):
        return [spelled]
    return [spelled, (row or {}).get("word_form") or core.lower()]


def letters_options(surface: str) -> list[str] | Template | None:
    """A LETTERS span: each token is spelled by code ("J B L") or said as a word ("nasa"); the model only picks which,
    token by token (free, it dropped and doubled letters: IIT, IIM -> "I I I M", icici -> "I C I I C I"). The table
    decides where it can; when it decides every token no model runs. None = a token this cannot split into letters
    (BS6, होंगीLIC), left to the model as before."""
    m = re.fullmatch(r"(A|B|AB|O)\s?([-+])(?:ve)?", surface.strip(_PUNCT.replace("-", "")))
    if m:                                                                # B-, AB+: a blood group, the sign said
        return [" ".join(m[1]) + " " + _BLOOD[m[2]]]
    parts = []
    for tok in re.split(r"[\s/&,-]+", surface):
        core = tok.strip(_PUNCT + "[]{}#")
        if not core:
            continue
        if _DOTTED_LETTERS.fullmatch(core):                              # P.M, c.b.I: the dots already say "letters"
            parts.append([" ".join(core.replace(".", "").upper())])
        elif re.fullmatch("[A-Za-z]+", core):
            parts.append(_letter_token(core))
        elif (_DEVA.search(core) or _TAMIL.search(core)) and not re.search(r"[A-Za-z\d]", core):
            parts.append([core])                                         # already letter names or a word in the script
        else:
            return None
    if not parts:
        return []
    if all(len(p) == 1 for p in parts):
        return [" ".join(p[0] for p in parts)]
    return Template(tuple(parts))


def _has_letter(s: str) -> bool:
    return any(unicodedata.category(c)[0] == "L" for c in s)


def number_then_words(t: str, pair: str) -> list[str] | Template:
    """A span no rule parses whole. Only one shape is safe to give the model: one number or range first, words after it
    (15 minutes, 4din, 70 किमी, 2-3 days). The number is locked to its readings; words already in an Indian script are kept as
    written (code decides everything), Latin words are left to the model (din -> दिन). Any other shape -> [] (rules):
    with letters first or several numbers the model repeated or dropped numbers (8 of 28 right against 23 unlocked)."""
    m = _HEAD.fullmatch(t)
    if not m or re.search(r"[\d½¼¾]", m["tail"]) or not _has_letter(m["tail"]):   # 2½ days: the rules read the half
        return []
    words = re.sub(r"[-.]+", " ", m["tail"]).split()
    if not words:
        return []
    glued = not m["tail"][0].isspace()
    if glued and re.search("[A-Z]", words[0]):                           # 2FA, 3D, 4G: letter names, the rules spell them
        return []
    number = _head_options(m["num"], pair)
    if glued and (_DEVA.search(words[0]) or _TAMIL.search(words[0])):    # an ending glued to the number
        number, words = number_options(m["num"] + words[0], pair) if _HI_ORDINAL.fullmatch(m["num"] + words[0]) and m["tail"][0] != "-" else [], words[1:]
    if not number or not words:
        return []
    if all(_DEVA.search(w) or _TAMIL.search(w) for w in words):
        script = _DEVA if _DEVA.search(words[0]) else _TAMIL
        words = [_unit_short_forms().get(w, w) for w in words]
        return [f"{n} {' '.join(words)}" for n in number if script.search(n)]
    unit = _unit_words().get(" ".join(words).lower().strip("."))
    if unit:                                                             # a unit of the table: code reads it whole
        english = [n for n in number if not (_DEVA.search(n) or _TAMIL.search(n))]
        if unit[0] == "en":                                              # 6 months: an English word, said with an English number
            return [f"{n} {' '.join(words).lower().strip('.')}" for n in english]
        one = m["num"].strip() in ("1", "1.0")
        native, col = [n for n in number if n not in english], 3 if pair == "hi-en" else 5
        native_unit = (unit[col] if one else unit[col + 1] or unit[col]).split(";")[0]
        return [f"{n} {unit[1] if one else unit[2]}" for n in english] + [f"{n} {native_unit}" for n in native if native_unit]
    # a short word may be a short form that is said as several words (bhp -> B H P, kmpl -> kilometres per litre)
    return Template((number, (FREE, sum(3 if len(w) <= 4 or "/" in w else 1 for w in words))), (m["num"], m["tail"].strip()))


_NUMBER = re.compile(r"(?:[₹$€£]\s?|\bRs\.?\s?)?(?:\d{1,3}(?:,\d{2,3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s?[₹$€£])?|[½¼¾]")
_PIECE = re.compile(r"[A-Za-z]+|[ऀ-ॿ]+|[஀-௿]+|[^\sA-Za-zऀ-ॿ஀-௿]+")
_VULGAR = {"½": {"en": "half", "hi": "आधा", "ta": "அரை"}, "¼": {"en": "quarter", "hi": "चौथाई", "ta": "கால்"},
           "¾": {"en": "three quarters", "hi": "पौना", "ta": "முக்கால்"}}
_DECADES = {"20": "twenties", "30": "thirties", "40": "forties", "50": "fifties", "60": "sixties", "70": "seventies",
            "80": "eighties", "90": "nineties"}
_COMPASS = {"N": {"en": "north", "hi": "उत्तर", "ta": "வடக்கு"}, "S": {"en": "south", "hi": "दक्षिण", "ta": "தெற்கு"},
            "E": {"en": "east", "hi": "पूर्व", "ta": "கிழக்கு"}, "W": {"en": "west", "hi": "पश्चिम", "ta": "மேற்கு"}}
# an ordinal ending typed after a number -> the written ending ``number_options`` reads (7vi -> 7वीं, 3athu -> 3-வது)
_ORD_TAIL = {"hi-en": [(r"(?:st|nd|rd|th)", "th"), (r"(?:vi|vin|vee|wi)", "वीं"), (r"(?:va|van|wa|wan)", "वाँ"), (r"(?:ve|ven|we)", "वें")],
             "bho-en": [(r"(?:st|nd|rd|th)", "th"), (r"(?:vi|vin|vee|wi)", "वीं"), (r"(?:va|van|wa|wan)", "वाँ"), (r"(?:ve|ven|we)", "वें")],
             "en-en": [(r"(?:st|nd|rd|th)", "th")],
             "ta-en": [(r"(?:st|nd|rd|th)", "th"), (r"-?(?:aa?vathu|athu|vathu|adhu|avadhu)", "-வது"), (r"-?(?:aam|am)", "ஆம்")]}
_MONEY_WORD = re.compile("rupee|रुपय|रुपए|ரூபா|paise|पैसे|பைசா")
MAX_NUMBERS = 6


def _ordinal(num: str, rest: str, pair: str):
    """(readings, length of the ending) when an ordinal ending follows the number, else None. Never the plain number."""
    if not num.isdigit():
        return None
    for pat, written in _ORD_TAIL[pair]:
        m = re.match(pat + r"(?![A-Za-z])", rest)
        if m:
            plain = {_whole(int(num), lang) for lang in _LANGS[pair]}
            got = [x for x in number_options(num + written, pair) if x not in plain]
            return (got, m.end()) if got else None
    return None


def unparsed(surface: str, pair: str) -> list[str] | Template:
    """A span the rules could not parse, in any shape: every number keeps its place and is locked to its plain readings
    (rupees only with a currency sign on it, an ordinal only with an ordinal ending, never a time or a date); Indic
    words are kept as written; a Latin word is free (rupiya -> rupees, bar -> बार); symbols between the parts may be
    said (to, से, equals, not out) or left out. [] when a number has no reading."""
    t = re.sub(r"&(?:quot|amp|lt|gt|nbsp);?", " ", surface).strip(" ,.;()\"'!?[]{}“”‘’")
    parts, src, pos, numbers = [], [], 0, 0

    def add(part, text):
        parts.append(part); src.append(text)

    def gap(text):
        for piece in _PIECE.findall(text):
            if _DEVA.search(piece) or _TAMIL.search(piece):
                add([piece], piece)
            elif piece in _COMPASS and parts and isinstance(parts[-1], tuple) and len(parts[-1]) == 3 and "°" in text:
                add([_COMPASS[piece][lang] for lang in _LANGS[pair]], piece)          # 22.9°N
            elif piece in ("x", "X") and numbers > 0:
                add((FREE, 2, "optional"), piece)                        # 2 x ₹500, 1-0-0 x 5 days: closed joiner (by/times/for/பை/बाई)
            elif re.fullmatch("[A-Z]{1,4}", piece):                      # L12, D7, B14: a letter code, spelled by code
                add([" ".join(piece)], piece)
            elif re.search("[A-Za-z]", piece):
                # before the first number one word only: with more room the model said the number there as well
                add((FREE, 1 if not numbers else 3 if len(piece) <= 4 else 2), piece)
            elif parts and isinstance(parts[-1], tuple) and len(parts[-1]) == 3:
                src[-1] += piece                                         # one optional slot per run of symbols
            else:
                add((FREE, 2, "optional"), piece)

    for m in _NUMBER.finditer(t):
        gap(t[pos:m.start()])
        tok = m[0]
        bare = re.sub(r"^[^\d½¼¾]+|[^\d½¼¾]+$", "", tok)
        tok_norm = (tok[-1] + tok[:-1].strip()) if (re.search(r"[₹$€£]$", tok) and not re.match(r"^[₹$€£]", tok)) else tok
        opts = [_VULGAR[bare][lang] for lang in _LANGS[pair]] if bare in _VULGAR else number_options(tok_norm, pair, "MONEY" if bare != tok else None) or number_options(bare, pair)
        if not opts:
            return []
        clock = re.fullmatch(r"([01]?\d|2[0-3])\.([0-5]\d)", bare)
        if clock:                                                        # 9.40pe: perhaps a clock time typed with a dot
            opts = list(dict.fromkeys(opts + number_options(f"{clock[1]}:{clock[2]}", pair, "DATETIME")[:3]))
        end, ordinal = m.end(), _ordinal(bare, t[m.end():], pair)
        if bare in _DECADES and re.match(r"'?s(?![A-Za-z])", t[end:]):       # 90s, 30's: the nineties, or the bare number
            dec_hi = [_whole(int(bare), "hi") + " के दशक"] if pair.split("-")[0] in ("hi", "bho") else []
            opts = [_DECADES[bare]] + dec_hi + opts
            end += len(re.match(r"'?s", t[end:])[0])
        elif ordinal:                                                    # 12th, 7vi, 3athu: the ordinal, ending included
            opts, end = ordinal[0], end + ordinal[1]
        add(opts, t[m.start():end]); pos = end; numbers += 1
    gap(t[pos:])
    if not numbers or numbers > MAX_NUMBERS:
        return []
    if all(isinstance(p, list) and len(p) == 1 for p in parts):       # 7vi, 3KV: nothing left to decide
        return [" ".join(p[0] for p in parts)]
    return Template(tuple(parts), tuple(src))


def _head_options(num: str, pair: str) -> list[str]:
    """The number, or the range of two numbers, a span starts with: as plain numbers (never rupees, a time or a date)."""
    ends = re.split(r"\s?[-‐–]\s?", num)
    if len(ends) == 1:
        return number_options(num, pair)
    joiner = {"hi": "से", "en": "to", "ta": "முதல்"}
    return [f"{_whole(int(ends[0]), lang)} {joiner[lang]} {_whole(int(ends[1]), lang)}" for lang in _LANGS[pair]]


# the readings a span's shape leaves open that the parser's list lacks (audit 2 Dec): appended to the list, never replacing it
_UNIT_EXTRA = {"m": {"en": "minutes", "hi": "मिनट", "ta": "நிமிடம்"}, "k": {"en": "kilometres", "hi": "किलोमीटर", "ta": "கிலோமீட்டர்"}}
_RANGE_JOIN = {"hi": "से", "en": "to", "ta": "முதல்"}
_BLOOD = {"-": "negative", "+": "positive"}


def _extra_options(t: str, hint: str | None, pair: str) -> list[str]:
    """20m (MEASURE): also minutes; 5k (MEASURE): also kilometres; Jan 25 (DATETIME): also the year 2025; 17:14-18 (RANGE, not a
    clock: chapter and verses): also the numbers side by side, then the range."""
    langs, out = _LANGS[pair], []
    m = re.fullmatch(r"(\d{1,3})([mk])", t)
    if hint == "MEASURE" and m and (m[2] == "k" or int(m[1]) <= 60):
        out = [f"{_whole(int(m[1]), lang)} {_UNIT_EXTRA[m[2]][lang]}" for lang in langs]
    m = re.fullmatch(r"([A-Za-z]{3,9})\.? (2\d|3[01])", t)
    mo = tables.month_surfaces()[0].get(m[1].lower()) if m else None
    if hint == "DATETIME" and mo:
        names = tables.month_names()
        out = [f"{names[lang][mo]} {y}" for lang in langs if names.get(lang) for y in _years(2000 + int(m[2]), lang)]
    m = re.fullmatch(r"(\d{1,3}):(\d{1,3})-(\d{1,3})", t)
    if hint == "RANGE" and m and int(m[3]) > int(m[2]):
        out = [f"{_whole(int(m[1]), lang)} {_whole(int(m[2]), lang)} {_RANGE_JOIN[lang]} {_whole(int(m[3]), lang)}" for lang in langs]
    return [x for x in out if _speakable(x, pair)]


def options(req: dict) -> list[str] | Template | None:
    """See the module docstring. ``req`` is an escalation request (after ``split_suffix``)."""
    surface = " ".join(req["words"][req["start"]:req["end"]])
    hint = req.get("tag") or req.get("hint")
    got = _options(req, surface, hint)
    if isinstance(got, list) and got and re.search(r"\d", surface):
        extra = _extra_options(surface.strip(_PUNCT), hint, req["pair"])
        got = list(dict.fromkeys(got + extra))[:MAX_OPTIONS] if extra else got
    return got


def _options(req: dict, surface: str, hint: str | None) -> list[str] | Template | None:
    if any(len(g) > 15 for g in re.findall(r"\d+", surface)):
        return []
    if re.search(r"[\d½¼¾]", surface):
        if req.get("reason") == "parse" and re.fullmatch(r"[2-9]0'?s", surface.strip(_PUNCT)):   # 90s: a choice, no free word
            got = unparsed(surface, req["pair"])
            return got.parts[0] if isinstance(got, Template) else got
        odd, pair = req.get("reason") == "parse", req["pair"]
        if odd and re.search(r"\d(?:{})(?![A-Za-z])".format("|".join(p for p, _ in _ORD_TAIL[pair])), surface):   # 10-12th, 7vi
            got = unparsed(surface, pair)
            if got:
                return got
        got = number_options(surface, pair, hint) or number_then_words(surface.strip(_PUNCT), pair) if re.search(r"\d", surface) else []
        if not odd:
            return got
        tidy = re.sub(r"\s*([/:.-])\s*", r"\1", surface.strip(" ,.;()\"'!?[]{}“”‘’"))   # (1869-1948)”, 26/ 07/ 2022)
        if not got and tidy != surface and re.search(r"\d", tidy):
            got = number_options(tidy, pair, hint)
        if isinstance(got, list) and hint != "MONEY" and not re.search(r"[₹$€£]|\bRs\b|rup|रु|ரூ", surface):
            got = [x for x in got if not _MONEY_WORD.search(x)]          # 83-4, 2012-17: only the money reading parsed
        return got or unparsed(surface, pair)
    if hint == "LETTERS":
        return letters_options(surface)
    if req.get("reason") != "abbr" and not re.search("[A-Za-z]", surface) and not leaks(surface):   # दूसरी, एक मिनट: said as written
        return []
    return None
