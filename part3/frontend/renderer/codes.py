"""Readers of codes, written in Python (declared in ``rules/<lang>/language.star`` with ``functions(...)``): codes said
character by character, e-mail / UPI handles, web addresses, versions, letters.

These are reading rules that loop over characters and table lookups, which the expression language cannot do. They know
no written shape: the grammar has already decided that a span is a code, a handle or a URL.
"""
from __future__ import annotations

import re
from functools import cache

from frontend.common import lexicon
from frontend.common.reading import tables
from frontend.common.reading.verbalisers import english as EN


def _num(lang: str):
    """The numerals adapter of ``lang`` from its rule files (``numerals(...)`` and the ``plus`` term of language.star); a
    language without one (or an unknown code) is read with the English words. A reply says its codes with its own digit
    words (reads_codes): 742625 -> सात चार दो छह दो पाँच, ஏழு நான்கு இரண்டு ஆறு இரண்டு ஐந்து."""
    from frontend.renderer.engine import engine
    E = engine()
    if lang in E.languages and E.languages[lang].get("numerals"):
        return _numerals_of(lang)
    return _numerals_of("en")


@cache
def _numerals_of(lang: str):
    from frontend.renderer.engine import engine
    return engine().numerals(lang)


def _digit(lang: str, d) -> str:
    return _num(lang).digit(d)


def _card(lang: str):
    return _num(lang).cardinal


def _plus(lang: str) -> str:
    return _num(lang).plus or "plus"


_MODEL_WORDS = {"plus", "pro", "max", "ultra", "lite", "mini", "neo", "prime", "air", "note", "edge", "fold", "flip"}


def _keep_caps():
    return tables.acronyms()[0]


def is_word(piece: str) -> bool:
    """A Latin piece said as a word: 3+ letters, not all capitals, not a known acronym (Section, Galaxy, gate)."""
    return piece.isascii() and piece.isalpha() and len(piece) >= 3 and not piece.isupper() \
        and piece.lower() not in _keep_caps() and not re.fullmatch(r"x+", piece.lower())


def _spell_run(run: str, lang: str) -> list[str]:
    out = []
    for c in run:
        if c.isdigit():
            out.append(_digit(lang, int(c)))
        elif c == "+":
            out.append(_plus(lang))
        elif c.isalpha():
            out.append(c.upper())
    return out


def _segments(s, groups):
    """The written groups; a 10-digit mobile number in fives and a 12-digit Aadhaar in fours when written as one group."""
    if groups and len(groups) > 1:
        out, i = [], 0
        for n in groups:
            out.append(s[i:i + n])
            i += n
        return [g for g in out if g]
    if s.isdigit() and len(s) == 10 and s[0] in "6789":
        return [s[:5], s[5:]]
    if s.isdigit() and len(s) == 12:
        return [s[i:i + 4] for i in range(0, 12, 4)]
    return [s]


def spell_code(s, groups=None, lang="en"):
    """A code said character by character, a comma between the written groups; a real word inside is said as a word
    (Section 498A, Covid-19)."""
    out = []
    words_ok = bool(re.search(r"\d", s)) or (groups and len(groups) > 1) \
        or bool(re.fullmatch(r"[A-Z]{1,2}[A-Z][a-z]{2,}", s))            # Covid-19, Section 498A, GPay; a lone 'otp' is spelled
    for seg in _segments(s, groups):
        words = []
        for piece in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|\+|[^\W\d_]+", seg):
            words += [piece] if words_ok and is_word(piece) else _spell_run(piece, lang)
        out.append(" ".join(words))
    return ", ".join(o for o in out if o)


def _digits_said(run: str, lang: str) -> str:
    return " ".join(_digit(lang, int(c)) for c in run)


def as_number_code(s, groups=None, lang="en"):
    """A code whose digits are said as one number (ID.as_number: Section 498A, coach B2, seat 23A, model X200; a short
    label like S24): digit runs of 1-4 digits without a leading zero as numbers, letters spelled, words said, model words
    (plus, pro, max) as words. The number words are the reply's language (``lang``), as for a digit-by-digit code; the
    letters stay Latin letter names and the model words English."""
    card = _card(lang)
    out = []
    for seg in _segments(s, groups):
        for piece in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", seg):
            if piece.isdigit():
                out.append(card(int(piece)) if len(piece) <= 4 and piece[0] != "0" else _digits_said(piece, lang))
            elif is_word(piece) or piece.lower() in _MODEL_WORDS:
                out.append(piece.lower() if piece.lower() in _MODEL_WORDS else piece)
            else:
                out.append(" ".join(piece.upper()))
    return " ".join(out)


def short_label(s) -> bool:
    """A short label code: 1-4 capitals then a 1-2 digit number without a leading zero (S24, L12, B2, FY24): said as a
    number, not digit by digit."""
    m = re.fullmatch(r"([A-Za-z]{1,4})(\d{1,2})", s)
    return bool(m) and m.group(2)[0] != "0"


def say_ussd(keys, lang="en"):
    """*121*2# -> star one two one star two hash."""
    words = []
    for run in re.findall(r"[*#]|\d+", keys):
        words.append({"*": "star", "#": "hash"}.get(run) or " ".join(_spell_run(run, lang)))
    return " ".join(words)


def say_version(s):
    """v12.0.3 -> version twelve point zero point three."""
    m = re.fullmatch(r"([vV]?)(.*)", s)
    parts = [EN.cardinal(int(x)) if len(x) == 1 or x[0] != "0" else EN.digits(x) for x in m.group(2).split(".")]
    return ("version " if m.group(1) else "") + " point ".join(parts)


def say_ip(s):
    """192.168.1.1 -> one nine two dot one six eight dot one dot one (an address is digits, not numbers)."""
    return " dot ".join(" ".join(EN.cardinal(int(c)) for c in part) for part in s.split("."))


def say_letters(words, amp=False):
    """K Y C; M&M -> M and M."""
    return (" and " if amp else " ").join(" ".join(w.upper()) for w in words)


# ------------------------------------------------------------------------------------------------- handles and URLs
def _sayable(p):
    _, acro, _ = tables.handle_words()
    p = p.lower()
    if p in acro or p in _keep_caps() or len(p) < 3 or not re.search(r"[aeiouy]", p):
        return False
    return re.search(r"[bcdfghjklmnpqrstvwxz]{4}", p) is None


def _say_piece(p):
    """One alphabetic run of a host: known words said, acronyms spelled, the rest by pronounceability."""
    words, acro, split = tables.handle_words()
    if p.lower() in split:
        return split[p.lower()]
    out, s = [], p.lower()
    while s:
        hit = next((w for w in words if s.startswith(w)), None)
        if hit is None:
            hit = next((a for a in sorted(acro, key=len, reverse=True) if s.startswith(a)), None)
        if hit is None:
            out.append(s if _sayable(s) else " ".join(s.upper()))
            break
        out.append(hit if hit in words else " ".join(hit.upper()))
        s = s[len(hit):]
    return " ".join(out)


def _domain_label(p):
    seps = tables.url_separators()
    if p.lower() in tables.domain_words():
        return p.lower()
    out = []
    for run in re.findall(r"[A-Za-z]+|\d+|[-_]", p):
        if run.isdigit():
            out.append(EN.cardinal(int(run)) if len(run) <= 2 and run[0] != "0" else EN.digits(run))
        elif run in seps:
            out.append(seps[run])
        else:
            out.append(_say_piece(run))
    return " ".join(out)


def _user(user):
    _, acro, _ = tables.handle_words()
    seps = tables.url_separators()
    out = []
    for seg in user.split("."):
        words = []
        for run in re.findall(r"[A-Za-z]+|\d+|[-_+]", seg):
            if run.isdigit():
                words.extend(EN.ONES[int(c)] for c in run)
            elif run in seps:
                words.append(seps[run])
            elif not re.search(r"[aeiou]", run.lower()) or run.lower() in acro or run.lower() in _keep_caps():
                words.append(" ".join(run.upper()))
            else:
                words.append(run.lower())
        out.append(" ".join(words))
    return " dot ".join(out)


def say_handle(s):
    """rahul.k@okaxis -> rahul dot k at ok axis; meena@gmail.com -> meena at gmail dot com."""
    user, _, host = s.partition("@")
    return f"{_user(user)} at " + " dot ".join(_domain_label(p) for p in host.split(".") if p)


def person_parts(s):
    """EMAIL.person: a handle whose local part is a person's name -> [(kind, text)], kind "name" (an alphabetic piece of
    two letters or more with a vowel: it goes through the name transliterator, as a NAME span does) or "en" (the words said
    in English). The local part is split on . _ - + and digit runs: separators and digits are read as they are for any
    handle (digit by digit), a lone letter or a piece with no vowel is spelled; the part after @ is never a name."""
    user, _, host = s.partition("@")
    seps = tables.url_separators()
    out = []

    def add(kind, text):
        if out and out[-1][0] == kind == "en":
            out[-1] = (kind, out[-1][1] + " " + text)
        else:
            out.append((kind, text))

    for m in re.finditer(r"[A-Za-z]+|\d+|[-_+.]", user):
        run = m.group()
        if run == ".":
            add("en", "dot")
        elif run.isdigit():
            add("en", " ".join(EN.ONES[int(c)] for c in run))
        elif run in seps:
            add("en", seps[run])
        elif len(run) >= 2 and re.search(r"[aeiouy]", run.lower()):
            add("name", run)
        else:
            add("en", " ".join(run.upper()) if not re.search(r"[aeiou]", run.lower()) else run.lower())
    add("en", "at " + " dot ".join(_domain_label(p) for p in host.split(".") if p))
    return out


def say_url(s):
    """www.irctc.co.in -> W W W dot irctc dot co dot in; a short-link code is spelled."""
    seps = tables.url_separators()
    dom = tables.domain_words()
    code = re.search(r"/[^/?]*\d[^/?]*$", s)
    words = []
    for m in re.finditer(r"[A-Za-z]+|\d|[./:\-_?=&%]", s):
        p = m.group()
        if code and m.start() > code.start() and p.isalpha():
            words.append(" ".join(p.upper()))
        elif p in seps:
            words.append(seps[p])
        elif p.isdigit():
            words.append(EN.ONES[int(p)])
        elif p.lower() == "www":
            words.append("W W W")
        elif p.lower() in dom:
            words.append(p.lower())
        else:
            words.append(_say_piece(p))
    return re.sub(r"(?:\s*dot)+$", "", " ".join(words)).strip()


def paired(n: int) -> str:
    """A three-digit number said in pairs, as in house numbers and blood pressure (142 -> one forty two, 108 -> one zero
    eight); other numbers as cardinals."""
    if not 100 < n < 1000 or n % 100 == 0:
        return EN.cardinal(n)
    h, r = divmod(n, 100)
    return f"{EN.ONES[h]} {'zero ' + EN.ONES[r] if r < 10 else EN.cardinal(r)}"


def model_number(d: str) -> str:
    """The number of a product, model or medicine name, said the way the name is said: up to two digits as a number
    (iPhone 15: fifteen), three in pairs (Dolo 650: six fifty, Boeing 737: seven thirty seven, 800: eight hundred), four
    as two pairs (2022: twenty twenty two, 1100: eleven hundred); a leading zero or a longer run digit by digit."""
    if not d.isdigit() or d[0] == "0" or len(d) > 4:
        return EN.digits(d)
    n = int(d)
    if len(d) <= 2:
        return EN.cardinal(n)
    if len(d) == 3:
        return paired(n)
    hi_, lo = divmod(n, 100)
    if lo == 0:
        return f"{EN.cardinal(hi_)} hundred"
    return f"{EN.cardinal(hi_)} {EN.cardinal(lo) if lo >= 10 else 'oh ' + EN.ONES[lo]}"


def say_model(s, groups=None, written=""):
    """ID.model: a product, model or medicine name with a number (S24 Plus, A320neo, 737-800, Pro+), said in English:
    a model word (plus, pro, neo ...) or a real word as a word, other letters by name, each number as the name says it
    (model_number), a decimal with 'point' (iOS 17.5), '+' as plus; a dash or a space is a pause, not a word."""
    out = []
    for piece in re.findall(r"\d+(?:\.\d+)?|[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\+", written or s):
        if piece[0].isdigit():
            whole, _, frac = piece.partition(".")
            out.append(model_number(whole) + (f" point {EN.digits(frac)}" if frac else ""))
        elif piece == "+":
            out.append("plus")
        elif piece.lower() in _MODEL_WORDS:
            out.append(piece.lower())
        elif is_word(piece):
            out.append(piece)
        else:
            out.append(" ".join(piece.upper()))
    return " ".join(out)


def number_ok(written):
    """The surface ID.as_number may apply to (shared/tags_v7.as_number_ok): a letter, a 1-3 digit run, no 4-digit run,
    no version or flight-code shape."""
    from shared.tags_v7 import as_number_ok
    return as_number_ok((written or "").split())


def say_title(key):
    """A title key (name_titles.tsv) -> its spoken word: dr -> Doctor, smt -> Shrimati."""
    from frontend.renderer.lexicons import title_word
    return title_word(key["title"] if isinstance(key, dict) else key)[1]


_RTO = frozenset(["AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB"])
_VEHICLE = re.compile(r"([A-Za-z]{2})[ -]?\d{1,2}[A-Za-z]?[ -]?(?:[A-Za-z]{1,3}[ -]?)?\d{4}")


def is_vehicle(written) -> bool:
    """An Indian registration number (MH 12 AB 1234, MH12 AB 1234, UP80AB1234): a state code, a district number, a series, four
    digits. Every digit of it is said one by one, also a district number glued to the state code (MH12 is not 'M H twelve')."""
    m = _VEHICLE.fullmatch((written or "").strip())
    return bool(m) and m.group(1).upper() in _RTO


_ADDRESS = re.compile(r"(?P<head>\D*?)(?P<a>[1-9]\d{0,3})\s*/\s*(?P<b>[1-9]\d{0,3})")   # no digit in head: 10004/12 is no address


def address_sides(written):
    """ID.address: a house, plot or door number with a slash (122/79, plot 158/95) -> {"head": the word written before it
    (said as it is, a short word spelled), "value": the two numbers as a score 'by' value}; None for any other shape (a side
    with a leading zero or of more than four digits keeps the code reading)."""
    m = _ADDRESS.fullmatch((written or "").strip())
    if not m:
        return None
    head = m.group("head").strip()
    if head and re.fullmatch(r"[A-Za-z]{3,}", head):
        head = head.lower()
    elif head:
        head = " ".join(c.upper() for c in head if c.isalpha())
    a, b = int(m.group("a")), int(m.group("b"))
    return {"head": head, "value": {"kind": "score", "parts": [{"n": a, "sep": None}, {"n": b, "sep": "/", "rel": "by"}]}}


def say_named_code(s, groups=None, lang="en"):
    """A phone number or code with the language's digit words, its word for +, and its letter names
    (``language(letter_names = {...})``), used only when every letter of the code has a name; None when the language
    declares none, or the code is a USSD code, has no digit, has a character other than letters and digits (after the +, spaces
    and dashes), or has a letter without a name: the caller then reads the code in English."""
    from frontend.common.reading.tags import identifier
    from frontend.renderer.engine import engine
    E = engine()
    names = E.policy(lang, "letter_names") if lang in E.languages else {}
    if not names:
        return None
    s = s or ""
    if re.search(r"[*#]", s) or not re.search(r"\d", s):
        return None
    plus_word = _plus(lang)
    plus = s.startswith("+") and bool(plus_word)
    core = s[1:] if plus else s
    core = re.sub(r"[\s-]", "", core)
    if not re.fullmatch(r"[0-9A-Za-z]+", core):
        return None
    letters = re.findall(r"[A-Za-z]", core)
    if letters and not all(c.upper() in names for c in letters):
        return None
    if groups and plus and groups[0] > 0 and sum(groups) == len(core) + 1:
        groups = [groups[0] - 1] + list(groups[1:])
    if groups and sum(groups) != len(core):
        groups = None
    said = identifier.spell(core.upper(), groups, digit=lambda d: _digit(lang, d))
    said = re.sub(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", lambda m: names[m.group(1)], said)
    return (plus_word + " " + said) if plus else said


def say_code(s, groups=None, attr=None, written="", lang="en"):
    """A code, group by group: ID.as_number (Section 498A, coach B2) says its digits as one number; a short label group
    (S24, Q3, FY25) is said as a number; two short numbers with a slash (plot 154/73, flat 14/7) are 'a by b'; everything
    else is spelled, a pause between the written groups. ``lang``: the language of the digit words of a spelled code (the
    letters stay Latin letter names, as the eval gold writes them: Y B L H सात आठ ...); the number-like readings (S24) use the language's number words; slash and x pairs (142/87, 24x7) and the model readings stay English."""
    m = re.fullmatch(r"(\d{1,4})\s*/\s*(\d{1,3})", written or "")
    if m and m.group(1)[0] != "0":                              # 142/87: one forty two by eighty seven
        a, b = m.groups()
        if len(b) == 1 and len(a) >= 3:                         # 253/3: two five three by three
            return f"{EN.digits(a)} by {EN.cardinal(int(b))}"
        return f"{paired(int(a))} by {paired(int(b))}"
    m = re.fullmatch(r"(\d{1,2})\s*[xX×]\s*(\d{1,2})", written or "")
    if m:                                                       # 24x7: twenty four by seven
        return f"{EN.cardinal(int(m.group(1)))} by {EN.cardinal(int(m.group(2)))}"
    if attr == "model":                                         # S24 Plus, Dolo 650, 737-800 (the planner's D14)
        return say_model(s, groups, written)
    if attr == "as_number" and number_ok(written):
        return as_number_code(s, groups, lang)
    if is_vehicle(written):                                     # MH12 AB 1234: every digit group digit by digit
        return ", ".join(spell_code(seg, lang=lang) for seg in _segments(s, groups))
    segs = _segments(s, groups)
    words = []
    while len(segs) > 1 and is_word(segs[0]):                   # Section 405T, Block D-1: the label word is said
        words.append(segs.pop(0))
    if len(segs) > 1 and short_label("".join(segs)):              # B-10, D-1: one short label written in two groups
        return " ".join(words + [as_number_code("".join(segs), lang=lang)])
    out = [as_number_code(seg, lang=lang) if short_label(seg) else spell_code(seg, lang=lang) for seg in segs]
    said = ", ".join(out) if len(out) > 1 and not all(short_label(x) for x in segs) else " ".join(out)
    return " ".join(words + [said])


def british(word):
    """Indian English spells units the British way: metre, litre, kilometre, centimetre."""
    return re.sub(r"(met|lit|kilomet|centimet|millimet|millilit)ers?\b", lambda m: m.group(1) + ("res" if m.group(0).endswith("s") else "re"), word)


_WORDS: set | None = None


def shouted_words(words) -> bool:
    """A LETTERS span that is shouted English words, not an acronym (OUT FOR DELIVERY, STATEMENT, TOTAL AMOUNT): every
    word is in the English word list (frontend/data/en_words.txt) and not in the acronym table, and one has 4+ letters
    (a lone APP, PAN or OTP stays spelled). An acronym the acronym table says is spelled (CBSE, which the word list also
    holds) is letters, never a shouted word."""
    global _WORDS
    if _WORDS is None:
        from shared.paths import FRONTEND_DATA
        _WORDS = set((FRONTEND_DATA / "en_words.txt").read_text(encoding="utf-8").split())
    keep, abbr = tables.acronyms()
    spelled = {k.lower() for k, v in lexicon.acronyms().items() if v["reading"] == "spelled"}
    keep = keep | spelled
    ws = [w.lower() for w in words]
    return bool(ws) and all(w.isalpha() and w in _WORDS and w not in keep and w not in abbr for w in ws) \
        and any(len(w) >= 4 for w in ws) and all(w.isupper() for w in words)
