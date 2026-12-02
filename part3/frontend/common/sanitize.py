"""Input sanitizer: one deterministic pass that undoes format changes which do not change what a reply says.

An agent reply can arrive with chat formatting (markdown bold, bullets, line breaks, emoji), typography (smart quotes,
full-width or native digits, non-breaking spaces, zero-width characters) or in capitals. None of these change the
words a person would say, but each breaks a reader: ``**₹2,500**`` is not parsed as money, ``A-२०४`` is read as a
quantity, ``AAPKA`` is spelled letter by letter. ``sanitize`` folds them back to the plain form the tagger and the
readers were built for, before both. It never changes a word, a digit or a symbol that is part of a fact: USSD codes
(``*121*2#``), masked numbers (``****8149``), hashtags and IDs (``#TKT8841``), superscripts (m²) and fractions (½) stay.

    sanitize(text)                    -> sanitized text
    sanitize(text, trace=fired)       -> the same; ``fired`` receives the names of the rules that changed something
    sanitize(text, skip={"case"})     -> leave out rules (the per-rule ablation)

Rules, in order (names as in ``RULES``): ``html`` entities; ``newlines`` (CR, LS, PS -> LF); ``invisible`` (zero-width
space, word joiner, BOM, soft hyphen, bidi marks; ZWJ / ZWNJ only kept between two letters of one Indic script);
``spaces`` (NBSP, thin, ideographic, tab -> space); ``digits`` (full-width ASCII -> ASCII; every Unicode decimal digit ->
ASCII, as ``shared.preprocess.fold_native_digits``); ``quotes`` (curly quotes and primes -> ASCII; an en or em dash
between two digits -> hyphen); ``markdown`` (paired ** __ ~~ ` emphasis, single * _ emphasis around text with a letter,
links, headings, block quotes, rules, bullets, numbered list markers when two or more lines are numbered, inline
bullets); ``emoji`` (pictographs, dingbats, variation selectors, keycaps, skin tones, tags, (c) (r) TM);
``breaks`` (each line break becomes a sentence break); ``punct_space`` (a space after , ; ? ! । when a letter follows
directly, after . when a capital or an Indic letter follows a word that is not a URL, an e-mail or an abbreviation
with inner dots); ``case`` (an all-caps reply, or a run of three or more all-caps words, is lower-cased except
acronyms and codes; names and sentence starts get a capital).
"""
from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache

from frontend.common import scripts
from shared.paths import FRONTEND_DATA

RULES = ("nfc", "html", "newlines", "invisible", "spaces", "digits", "quotes", "markdown", "emoji", "breaks", "repeats",
         "punct_space", "case")

# the sentence marks of the registry languages (rules/<code>/language.star): ``.`` plus the danda of Hindi ...
_DAN = scripts.mark_class("", dot=False)                # the sentence marks that are not a full stop (the danda)
_STOPS = scripts.mark_class(".,!?;:")                    # a stop or a full stop
_INDIC = {"deva": (0x0900, 0x097F), "taml": (0x0B80, 0x0BFF)}


def _script(ch: str) -> str | None:
    o = ord(ch)
    for name, (a, b) in _INDIC.items():
        if a <= o <= b:
            return name
    return None


# ------------------------------------------------------------------------------------------------------ characters
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u2060\ufeff\u00ad\u180e\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
                                    "\u2066\u2067\u2068\u2069\u2061\u2062\u2063\u2064"), None)
_SPACES = {o: " " for o in [0x00A0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000, 0x0009, 0x000B, 0x000C]}
_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "`", "“": '"', "”": '"', "„": '"',
                         "‟": '"', "″": '"', "«": '"', "»": '"', "‹": "'", "›": "'"})
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿\ufe0e\ufe0f\u20e3"
                    "\U000E0020-\U000E007F©®™ℹ〰〽㊗㊙]")


def _nfc(t: str) -> str:
    return t if unicodedata.is_normalized("NFC", t) else unicodedata.normalize("NFC", t)


def _html(t: str) -> str:
    return html.unescape(t) if re.search(r"&(?:[A-Za-z]{2,8}|#\d{2,6}|#x[0-9A-Fa-f]{2,5});", t) else t


def _newlines(t: str) -> str:
    return t.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n").replace("\x85", "\n")


def _invisible(t: str) -> str:
    t = t.translate(_INVISIBLE)
    t = "".join(c for c in t if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cs"))    # NUL, BEL, lone surrogates
    if "\u200c" not in t and "\u200d" not in t:
        return t
    out = []
    for i, ch in enumerate(t):
        if ch in "\u200c\u200d":
            a, b = (t[i - 1] if i else ""), (t[i + 1] if i + 1 < len(t) else "")
            if a and b and _script(a) and _script(a) == _script(b):
                out.append(ch)
            continue
        out.append(ch)
    return "".join(out)


def _spaces(t: str) -> str:
    return t.translate(_SPACES)


def _digits(t: str) -> str:
    out = []
    for ch in t:
        o = ord(ch)
        if 0xFF01 <= o <= 0xFF5E:                                   # full-width ASCII
            out.append(chr(o - 0xFEE0))
        elif o > 127 and ch.isdecimal():                            # Devanagari, Tamil, any other decimal digit
            out.append(str(unicodedata.decimal(ch)))
        else:
            out.append(ch)
    return "".join(out)


def _quotes(t: str) -> str:
    t = t.translate(_QUOTES)
    return re.sub(r"(?<=\d)\s?[–—]\s?(?=\d)", "-", t)


# -------------------------------------------------------------------------------------------------------- markdown
_BOLD = re.compile(r"(?<![*A-Za-z0-9])(\*\*)(?!\s)(?!\*\*)(?!\*\s)(.+?)(?<![\s*])\*\*(?![*A-Za-z0-9])|"
                   r"(?<![_\w])(__)(?![\s_])(.+?)(?<![\s_])__(?![_\w])")
_BOLD_MASK = re.compile(r"(?<![*\w])\*\*(\*{3,}[0-9A-Za-z]+)\*\*(?![*\w])")
_TRIPLE = re.compile(r"(?<![*A-Za-z0-9])\*\*\*(?![\s*])(.+?)(?<![\s*])\*\*\*(?![*A-Za-z0-9])")
_FENCE = re.compile(r"^\s*(?:```|~~~)[\w+-]*\s*$")
# a lone mark token; a lone ~ (about: ~ ek ghanta) and a lone * between two numbers (5 * 3) are words, not marks
_MARKS_ONLY = re.compile(r"(?<!\S)(?:\*(?!(?<=\d \*) \d)|\*{2,3}|[_`#]{1,3}|~{2,3})(?!\S)")
_STRIKE = re.compile(r"(?<!~)~~(?!\s)(.+?)(?<!\s)~~(?!~)")
_CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_ITALIC = re.compile(r"(?<![*\w])([*_])(?![\s*_])([^*_\n]*?[^\W\d_][^*_\n]*?)(?<![\s*_])\1(?![*\w#])")
_LINK = re.compile(r"!?\[([^\]\n]*)\]\(([^)\s]+)\)")
_ANGLE_URL = re.compile(r"<((?:https?://|www\.|mailto:)[^>\s]+)>")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_QUOTE_LINE = re.compile(r"^\s{0,3}>\s?")
_HRULE = re.compile(r"^\s{0,3}(?:[-*_]\s*){3,}$")
_BULLET = re.compile(r"^\s*(?:[-*+•·▪●◦‣⁃–—]|\d{1,2}[.)])\s+")
_NUMBERED = re.compile(r"^\s*\d{1,2}[.)]\s+")
_UNORDERED = re.compile(r"^\s*[-*+•·▪●◦‣⁃–—]\s+")
_INLINE_BULLET = re.compile(r"\s+[•▪●◦‣⁃]\s+")
_STRAY = re.compile(r"(?<=\s)\*{1,2}(?=[^\s*\d#])|(?<=[^\s*#\d])\*{1,2}(?=[\s" + _STOPS + r"]|$)|^\*{1,2}(?=[^\s*\d#])")


def _inline_md(s: str) -> str:
    s = _LINK.sub(lambda m: m.group(1).strip() or m.group(2).removeprefix("mailto:"), s)
    s = _ANGLE_URL.sub(lambda m: m.group(1).removeprefix("mailto:"), s)
    s = _BOLD_MASK.sub(r"\1", s)                                    # ******8149**: bold around a masked number
    for _ in range(3):                                              # nested: ***x*** = bold of italic, __**x**__
        s = _TRIPLE.sub(r"\1", s)
        s = _BOLD.sub(lambda m: m.group(2) if m.group(2) is not None else m.group(4), s)
        s = _STRIKE.sub(r"\1", s)
        s = _ITALIC.sub(r"\2", s)
    s = _CODE.sub(r"\1", s)
    s = _STRAY.sub("", s)                                           # an unbalanced ** left by a cut reply
    s = _MARKS_ONLY.sub("", s)                                      # a lone ** / # / ` / ~~ token
    return _INLINE_BULLET.sub(", ", s)


def _markdown(t: str) -> str:
    lines = t.split("\n")
    numbered = sum(bool(_NUMBERED.match(l)) for l in lines) >= 2
    out = []
    for line in lines:
        if _FENCE.match(line):
            line = ""
        line = re.sub(r"^\s*```[\w+-]*|```\s*$", "", line)               # a fence on the same line as text
        if _HRULE.match(line) and line.strip():
            out.append("")
            continue
        m = _HEADING.match(line)
        if m:
            line = m.group(1)
        line = _QUOTE_LINE.sub("", line)
        if _UNORDERED.match(line) or (numbered and _NUMBERED.match(line)):
            line = _BULLET.sub("", line, count=1)
        if line.strip().startswith("|") and line.strip().endswith("|") and line.count("|") >= 3:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                out.append("")
                continue
            line = ", ".join(c for c in cells if c)
        out.append(_inline_md(line))
    return "\n".join(out)


def _emoji(t: str) -> str:
    if not _EMOJI.search(t):
        return t
    t = re.sub("(?<=[\U0001F000-\U0001FAFF☀-➿])\u200d|\u200d(?=[\U0001F000-\U0001FAFF☀-➿])", "", t)
    t = _EMOJI.sub(" ", t)
    t = re.sub(r"[ ]+([" + _STOPS + r"])", r"\1", t)
    return re.sub(r"[ ]{2,}", " ", t)


_END = re.compile(r"[" + scripts.mark_class(".!?;:,॥…") + r"]$")


def _breaks(t: str) -> str:
    if "\n" not in t:
        return t
    parts = [p.strip() for p in t.split("\n")]
    parts = [p for p in parts if p]
    out = []
    for p in parts:                                                 # every line ends a sentence, the last one too
        if not _END.search(p) and not re.search(r"[\"')\]]$", p):
            p += "."
        out.append(p)
    return " ".join(out)


def _repeats(t: str) -> str:
    """'!!!' -> '!', '??' -> '?', an ellipsis -> a comma inside a sentence and a full stop at its end, a pipe typed for
    a danda between Devanagari words -> '।'. Only in running text: '...' inside a token (a URL, '1...5') stays."""
    t = re.sub(r"([!?])[!?]+", r"\1", t)
    t = re.sub(r"(?<=\S)(?:\.{3,}|…)(?=\s+[a-z\u0900-\u0bff])", ",", t)                  # "₹500... kal tak"
    t = re.sub(r"(?<=\S)(?:\.{3,}|…)(?=\s|$)", ".", t)
    hi = scripts.NATIVE["hi"]
    t = re.sub(rf"(?<={hi})\s+\|\s+(?={hi})", scripts.registry()["hi"].full_stop + " ", t)
    return t


# -------------------------------------------------------------------------------------------------- spacing, case
_URLISH = re.compile(r"(?:https?://|www\.|@|\.(?:com|in|org|net|gov|co|edu|io|ai|app|info|me|ly)\b|[A-Za-z0-9-]\.[A-Za-z]{2,}/)", re.IGNORECASE)
_LETTER = r"[^\W\d_]"


_MARK = "\u0900-\u0903\u093a-\u094f\u0951-\u0957\u0962\u0963\u0b82\u0bbe-\u0bcd\u0bd7"    # Indic vowel signs, viramas
_LETTERISH = rf"(?:[^\W\d_]|[{_MARK}])"
_NUMBER = re.compile(r"\d{1,3}(?:,\d{2})*,\d{3}(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_SHORT_DOT = {"rs", "re", "no", "nos", "vs", "dr", "mr", "ms", "st", "sr", "jr", "er", "lt", "co", "ft", "pg", "ch", "pt", "sh"}


def _comma_list(m: re.Match) -> str:
    """'7,7' / '2134,12': a comma that cannot be a digit group is a list comma. The longest prefix that is a number
    keeps its commas ('4,200,10' -> '4,200, 10')."""
    tok = m.group(0)
    if _NUMBER.fullmatch(tok):
        return tok
    parts = tok.split(",")
    out: list[str] = []
    i, n = 0, len(parts)
    while i < n:
        if n - i <= 32:
            rem = ",".join(parts[i:])
            if _NUMBER.fullmatch(rem):
                out.append(rem)
                break
        matched = False
        for k in range(min(n - 1, i + 32), i, -1):
            head = ",".join(parts[i:k])
            if _NUMBER.fullmatch(head):
                out.append(head)
                i = k
                matched = True
                break
        if not matched:
            out.append(parts[i])
            i += 1
    return ", ".join(out)


def _sentence_dot(m: re.Match) -> str:
    """a dot after a word of three or more letters ends a sentence; மு.ப. / தி.நகர் / डॉ. (one letter a part) do not"""
    word = m.group(1).split(".")[-1]
    base = sum(1 for c in word if unicodedata.category(c).startswith("L"))
    return m.group(0) + " " if base >= 3 else m.group(0)


def _punct_space(t: str) -> str:
    """a space after punctuation glued to the next word. Never inside a number (1,20,000 / 2.5 / 10:30), a URL, an
    e-mail or a dotted abbreviation (a.m., e.g., Rs.500, No.14)."""
    out = []
    for w in t.split(" "):
        if "@" in w and re.search(r"\.[a-z]{2,}[,;]\S", w):              # "support@x.co.in,complaint"
            w = re.sub(r"(\.[a-z]{2,})([,;])(?=\S)", r"\1\2 ", w)
        if _URLISH.search(w) or len(w) < 3:
            out.append(w)
            continue
        w = re.sub(rf"(?<={_LETTERISH}{{2}})([.,;])(?=[₹$€£]\d)", r"\1 ", w)              # "I see.₹25,000"
        w = re.sub(rf"(?<={_LETTERISH}{{2}})(?=[₹$€£]\d)", " ", w)                        # "wage$17" "bill₹500"
        w = re.sub(rf"(?<=[)\]]|{_LETTERISH})([,;])(?=\d)", r"\1 ", w)                 # "(वास्तविक),2495.84" "Mumbai,400001"
        w = re.sub(rf"(?<={_LETTERISH})([,;?!{_DAN}])(?=[^\s,;?!{_DAN}:.])", r"\1 ", w)       # "ji,aapka" "ஆகிடும்,Nov"
        w = re.sub(rf"(?<=[a-z]{{3}})(:)(?=[^\s,;?!{_DAN}:./])", r"\1 ", w)              # "Amount:₹500"; "AC:2013" stays
        w = re.sub(rf"(?<=[\d%)\]\"'])([,;?!{_DAN}])(?={_LETTERISH})", r"\1 ", w)       # "1,20,000,aapka" "7.8%,Report"
        w = re.sub(r"\d[\d,]*,\d+", _comma_list, w)                                 # "6E-2134,12 Nov" "Nov 7,7 PM"
        w = re.sub(r"([^\W\d_][\w\u0900-\u0bff]*)\.(?=[A-Z\u0900-\u097f\u0b80-\u0bff])", _sentence_dot, w)   # "hai.Aapka" "கும்.இது"
        w = re.sub(r"(?<=\d)\.(?=[^\W\d_]{2})", ". ", w)                         # "500.Aapka"; "2.5" stays
        w = re.sub(r"([\u0900-\u097f\u0b80-\u0bff]{3,})\.(?=\d)", r"\1. ", w)            # "இருக்கு.7915"
        w = re.sub(r"(?<![\w.])([A-Za-z]{2,})\.(?=\d)",
                   lambda m: m.group(0) if m.group(1).lower() in _SHORT_DOT else m.group(1) + ". ", w)  # "Mfg.05/2025"
        out.append(w)
    return " ".join(out)


@lru_cache(maxsize=1)
def _case_tables():
    from frontend.common import lexicon, names
    from frontend.common.reading import tables
    keep_caps, _ = tables.acronyms()
    acr = {k.upper() for k in lexicon.acronyms()}
    caps_heavy = {k for k, v in lexicon.stats().items() if v["ratio"] >= 0.5}
    words = {l.strip() for l in (FRONTEND_DATA / "en_words.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")}
    titles = {r.split("\t")[0].strip(".").lower() for r in (FRONTEND_DATA / "name_titles.tsv").read_text(encoding="utf-8").splitlines()
              if r.strip() and not r.startswith("#") and not r.startswith("short\t")}
    titles |= {s.strip(".").lower() for (s, _l) in lexicon.titles()}
    name_keys = {k.lower() for k in names.by_latin()}
    from frontend.common import short_forms
    exact, _ = short_forms.load()
    shorts = {k.strip(".") for (k, _l), v in exact.items() if v[2] == "abbr" and v[1] == "always" and not k.startswith("cs:")
              and re.fullmatch(r"[a-z]+", k.strip("."))}
    col0 = lambda name: {r.split("\t")[0].strip().lower() for r in (FRONTEND_DATA / name).read_text(encoding="utf-8").splitlines()
                         if r.strip() and not r.startswith("#") and not r.startswith("written\t")}
    function, units = col0("function_words.tsv"), col0("units.tsv")
    known = set(words) | function | units
    keep = ({k.upper() for k in keep_caps} | acr | caps_heavy) - {k.upper() for k in shorts if k.upper() not in acr}
    return keep, words, titles, name_keys, known, function, units, shorts


def _caps_token(w: str) -> bool:
    latin = [c for c in w if c.isascii() and c.isalpha()]
    return len(latin) >= 2 and all(c.isupper() for c in latin)


# name-table keys that are also everyday Hindi / English words: a capital only next to a title or another name
_AMBIG_NAMES = {"more", "grace", "glory", "mercy", "harsh", "robin", "guru", "kala", "bala", "raja", "rani", "prem", "shakti",
                "shanti", "sagar", "tara", "surya", "mani", "noor", "nur", "sana", "jaya", "padma", "hari", "dev", "uma",
                "kiran", "bharat", "kamal", "amar", "aman", "vikas", "sita", "gita", "geeta", "asha", "isha", "divya",
                "durga", "kabir", "danish", "stalin", "modi", "bose", "jain", "gill", "mina", "mira", "prakash", "anand",
                "karan", "yash", "puja", "pooja", "valli", "shiva", "siva", "vishnu", "krishna", "lakshmi", "ganesh", "ganesha"}
_MONTH_SHORT = {"jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"}
_MONTHS = {"january", "february", "march", "april", "june", "july", "august", "september", "october", "november",
           "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}


def _unshout_word(core: str, prev_core: str | None, prev_name: bool, indic: bool = False) -> tuple[str, bool]:
    """-> (the word in normal case, whether it was cased as a name). ``indic``: the reply is written in an Indic script,
    so its Latin words are English: an unknown capitalised one is an acronym, not a shouted word."""
    from frontend.common import lexicon
    keep, words, titles, name_keys, *_ = _case_tables()
    if re.search(r"\d", core) or not re.search("[A-Z]", core):
        return core, False
    up = core.upper().strip(".")
    low = core.lower()
    title = core[:1] + core[1:].lower()
    after_title = prev_core is not None and prev_core.lower().strip(".") in titles
    if low.strip(".") in titles and (core.endswith(".") or up in {"MR", "MRS", "MS", "DR", "SHRI", "SMT", "SRI"}):
        return title, False                                         # DR. -> Dr. (before the acronym list: DR, MS are there)
    if lexicon.is_shouted_word(up):
        return low, False
    if up in keep or up.replace(".", "") in keep:
        return core, False
    if low.strip(".") in titles:
        return title, False
    if low in name_keys and (low not in _AMBIG_NAMES or after_title or prev_name):
        return title, True
    if after_title:
        return title, True
    if low.strip(".") in _MONTHS:
        return title, False
    if low in words:
        return low, False
    if low.strip(".") in _case_tables()[7]:
        return low, False                                           # CHQ, TXN, AMT, QTY: a short form the renderer expands
    if (len(up) <= 5 and not re.search("[AEIOU]", up)) or indic:
        return core, False                                          # PNR, GST, NEFT-like letter strings
    return low, False


def _known(word: str) -> bool:
    from frontend.common import lexicon
    w = word.lower().strip(".")
    return w in _case_tables()[4] or lexicon.is_shouted_word(w.upper())


def _plain_word(tok: str, min_len: int = 3, loose: bool = False) -> bool:
    """a capitalised token that is an ordinary word (POWER, CUT, PLEASE), not an acronym or a code"""
    from frontend.common import lexicon
    core = re.sub(r"[-/][^A-Za-z]*$", "", tok.strip(".,!?;:()\"'"))    # AREA-ல -> AREA
    if not (_caps_token(core) and core.isalpha() and core.upper() not in _case_tables()[0]):
        return False
    if lexicon.is_shouted_word(core.upper()) and len(core) >= min_len:     # CUT, NEWS: common lower-case words in the pool
        return True
    # CTC, LPA are in the English word list too: a known word must be long enough and pronounceable to count
    floor = min_len if loose else max(min_len, 4)
    return len(core) >= floor and bool(re.search("[AEIOUaeiou]", core)) and _known(core)


def _code_like(core: str) -> bool:
    """a token that is (part of) a code: digits anywhere, or caps parts joined by - / . with a part that is no word
    (REG-66919960, DEL-BLR, ANS/BIFMA; CHECK-IN and E-MAIL are words)"""
    if re.search(r"\d", core):
        return True
    if re.fullmatch(r"[A-Z]+(?:[-/.][A-Z]+)+\.?", core):
        return any(len(p) >= 2 and not _known(p) for p in re.split(r"[-/.]", core.strip(".")))
    return False


def _case(t: str) -> str:
    latin = [c for c in t if c.isascii() and c.isalpha()]
    indic = sum(1 for c in t if _script(c) and c.isalpha())
    whole = len(latin) > 10 and len(latin) >= indic and sum(c.isupper() for c in latin) / len(latin) > 0.8
    toks = t.split(" ")
    keep = _case_tables()[0]
    caps = [_caps_token(w) for w in toks]
    plain_caps = [c and not _code_like(w.strip(".,!?;:()\"'")) and w.strip(".,!?;:()\"'").upper() not in keep for c, w in zip(caps, toks)]
    region = [whole] * len(toks)
    if not whole:                                                   # a run of 3+ all-caps words inside a normal reply
        i = 0
        while i < len(toks):
            if not caps[i]:
                i += 1
                continue
            j, n = i, 0
            while j < len(toks) and (caps[j] or not re.search(r"[^\W\d_]", toks[j])):   # digits / symbols do not break a run
                n += plain_caps[j]                                  # acronyms and codes do not make a run shouting
                j += 1
            words = [k for k in range(i, j) if plain_caps[k]]
            pair_ok = n == 2 and all(_plain_word(toks[k], loose=True) for k in words) and any(_plain_word(toks[k]) for k in words)
            if n >= 3 or pair_ok:                                   # POWER CUT, BAD NEWS; not CTC LPA
                for k in range(i, j):
                    region[k] = True
            elif n == 1 and _plain_word(toks[words[0]], min_len=4):
                region[words[0]] = True                             # "your payment is DUE": one shouted word
            i = j
    if not any(region):
        return t
    cores = [re.match(r"^(\W*)(.*?)(\W*)$", w, re.DOTALL).groups() for w in toks]
    digit_tok = [bool(re.search(r"\d", c)) for _, c, _ in cores]
    out, prev, prev_name, start = [], None, False, True
    for i, ((lead, core, trail), r) in enumerate(zip(cores, region)):
        is_name, lowered = False, False
        left, right = (i > 0 and digit_tok[i - 1]), (i + 1 < len(toks) and digit_tok[i + 1])
        # KL 37 RA 2431: a short caps token between two numbers, or beside one and no word, is part of a code
        tabs = _case_tables()
        low = core.lower()
        id_part = len(core) <= 3 and ((left and right and not trail and len(core) <= 2 and low not in tabs[5])
                                      or ((left or right) and not _known(core)))
        if r and _URLISH.search(core) and "@" in core:
            core = core.lower()                                     # MEENA.K@OKICICI: an address has no case
        elif r and left and _caps_token(core) and low.strip(".") in tabs[6]:
            core = low                                              # 15 KG, 48 HRS: a unit after a number
        elif r and (left or right) and low.strip(".") in _MONTH_SHORT and _caps_token(core):
            core = core[:1] + core[1:].lower()                      # SEP 1, 12 NOV: a month, not letters
        elif r and _caps_token(core) and not _code_like(core) and not id_part:
            parts = re.split(r"([-/])", core)                       # AREA-ல, E-MAIL, ID/PASSWORD: each part on its own
            done = [(p, False) if p in "-/" or not _caps_token(p) else _unshout_word(p, prev, prev_name, indic=indic > 3)
                    for p in parts]
            new, is_name = "".join(p for p, _ in done), any(n for _, n in done)
            lowered = new != core
            core = new
            if start and lowered and core[:1].islower():           # a sentence start gets its capital back
                core = core[:1].upper() + core[1:]
        out.append(lead + core + trail)
        if core:
            prev, prev_name = core, is_name and not re.search(r"[" + _STOPS + r"]$", trail)
            start = bool(re.search(r"[!?" + _DAN + r"]$", trail)) or (trail.endswith(".") and "." not in core and
                                                         core.lower() not in _case_tables()[2])
        elif re.search(r"[.!?" + _DAN + r"]", trail + lead):
            start = True
    for i in range(1, len(out)):                                    # "PREM KUMAR": a name word makes its ambiguous neighbour one
        if region[i - 1] and cores[i - 1][1] and _caps_token(cores[i - 1][1]):
            lead, core, trail = re.match(r"^(\W*)(.*?)(\W*)$", out[i - 1], re.DOTALL).groups()
            nxt = re.match(r"^(\W*)(.*?)(\W*)$", out[i], re.DOTALL).groups()[1]
            if core.islower() and core in _AMBIG_NAMES and nxt[:1].isupper() and nxt[1:].islower() and \
                    nxt.lower() in _case_tables()[3] and not re.search(r"[" + _STOPS + r"]$", trail):
                out[i - 1] = lead + core.title() + trail
    return " ".join(out)


# ------------------------------------------------------------------------------------------------- output checks
RESIDUE = re.compile("[*#•`\u200b\u2060\ufeff\u00a0\U0001F000-\U0001FAFF\u2600-\u27bf\ufe0f]")


def voice_text(speech: str) -> str:
    """the frontend's output as the voice should get it: format residue dropped (emoji, list and markdown marks,
    zero-width characters, NBSP). With the same words, emoji or list marks cost the Part 2 voice about 5 points of facts
    heard (eval/experiments/input_robustness A1b), so this runs on every text before TTS, sanitizer on or off."""
    t = _invisible(_spaces(speech or ""))
    t = _emoji(t)
    t = RESIDUE.sub(" ", t)
    t = re.sub(r"\s+([" + _STOPS + r"])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip()


# ------------------------------------------------------------------------------------------------------------ main
_FNS = {"repeats": _repeats, "nfc": _nfc, "html": _html, "newlines": _newlines, "invisible": _invisible, "spaces": _spaces, "digits": _digits, "quotes": _quotes,
            "markdown": _markdown, "emoji": _emoji, "breaks": _breaks, "punct_space": _punct_space, "case": _case}


def sanitize(text: str, *, trace: list | None = None, skip: set | frozenset = frozenset()) -> str:
    """-> the reply with format-only changes undone (see the module doc). Deterministic, idempotent on its output."""
    if not text:
        return text
    t = text
    for name in RULES:
        if name in skip:
            continue
        new = _FNS[name](t)
        if new != t and trace is not None:
            trace.append(name)
        t = new
    t = re.sub(r"[ ]{2,}", " ", t).strip()
    return t
