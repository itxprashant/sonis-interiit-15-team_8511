"""EMAIL: e-mail addresses, UPI IDs and web addresses. Reader kind ``UPI``.

Spec: ``{"type": "upi", "s": "rahul.k@okaxis"}`` (also an e-mail or a URL). Readings say the user part word by word
('rahul dot k'), 'at' / 'at the rate', then the handle or domain with known words said (gmail, ok axis, dot com) and acronyms
spelled (y b l, h d f c bank). URLs read every character in order with 'dot', 'slash', 'colon'.

Written forms read: rahul.sharma@oksbi · priya99@ybl · meena.k@gmail.com · a-b@okhdfcbank · sbi.co.in · www.irctc.co.in ·
https://pmkisan.gov.in/help · bit.ly/3xYz9.
"""
from __future__ import annotations

import re

from frontend.common.reading import tables
from frontend.common.reading.verbalisers import english as EN

URL_RE = re.compile(r"(?i)(?:https?://)?(?:www\.)?[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:com|in|org|net|co|gov|nic|edu|ac|info|io|app)"
                    r"(?:\.[a-z]{2,3})?(?:/[\w\-./?=&%]*)?"
                    r"|[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?-i:[a-z]{2,6})/[\w\-./?=&%]+")     # any host before a path: bit.ly/3xYz9
_STRICT = re.compile(r"[\w.+-]+@[A-Za-z][A-Za-z.]*[A-Za-z]")
_LOOSE = re.compile(r"[\w.+-]+@[A-Za-z0-9][\w-]*(?:\.[A-Za-z0-9][\w-]*)*[A-Za-z]")


def parse_more(t: str):
    """A URL (no '@'), or an address with edge punctuation."""
    tt = t.strip(".,;")
    if "@" not in t:
        return {"type": "upi", "s": tt} if URL_RE.fullmatch(tt) else None
    return {"type": "upi", "s": tt} if _STRICT.fullmatch(tt) else None


def parse_pre(t: str):
    """Addresses with digits or hyphens in the domain (user@99acres.com)."""
    from frontend.common.reading import parse as P
    tt = t.strip(".,;")
    if _LOOSE.fullmatch(tt) and not P.parse_extended("UPI", tt):
        return {"type": "upi", "s": tt}
    return None


# ------------------------------------------------------------------------------------------------------ handle pieces
def _sayable(p):
    """A lower-case Latin run people pronounce as a word (vowels present, no 4-consonant pile-up), not a known acronym."""
    _, acro, _ = tables.handle_words()
    keep_caps, _ = tables.acronyms()
    p = p.lower()
    if p in acro or p in keep_caps or len(p) < 3 or not re.search(r"[aeiouy]", p):
        return False
    return re.search(r"[bcdfghjklmnpqrstvwxz]{4}", p) is None


def say_piece(p):
    """Words for one alphabetic run of a handle / host: known words said, acronyms spelled, the rest by pronounceability."""
    words, acro, split = tables.handle_words()
    if p.lower() in split:
        return split[p.lower()]
    out, s = [], p.lower()
    while s:
        hit = next((w for w in words if s.startswith(w)), None)
        if hit is None:
            hit = next((a for a in sorted(acro, key=len, reverse=True) if s.startswith(a)), None)
        if hit is None:                                   # no known prefix: take the whole rest as one piece
            out.append(s if _sayable(s) else " ".join(s.upper()))
            break
        out.append(hit if hit in words else " ".join(hit.upper()))
        s = s[len(hit):]
    return " ".join(out)


def domain_piece(p):
    """One label of a domain / handle: 'gmail' -> gmail, '99acres' -> ninety nine acres, '1mg' -> one M G, 'hdfcbank' -> h d f c bank."""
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
            out.append(say_piece(run))
    return " ".join(out)


def user_read(user, spell):
    """The part before '@': words said, acronyms and vowel-less runs spelled (or everything spelled when ``spell``)."""
    _, acro, _ = tables.handle_words()
    keep_caps, _ = tables.acronyms()
    seps = tables.url_separators()
    out = []
    for seg in user.split("."):
        words = []
        for run in re.findall(r"[A-Za-z]+|\d+|[-_+]", seg):
            if run.isdigit():
                words.extend(EN.ONES[int(c)] for c in run)
            elif run in seps:
                words.append(seps[run])
            elif spell or not re.search(r"[aeiou]", run.lower()) or run.lower() in acro or run.lower() in keep_caps:
                words.append(" ".join(run.upper()))
            else:
                words.append(run.lower())
        out.append(" ".join(words))
    return " dot ".join(out)


# ------------------------------------------------------------------------------------------------- accepted variants
def _variants_plain(s):
    """The oldest readings: user segments spelled or said, 'at the rate' / 'at', handle spelled."""
    user, handle = s.split("@")
    segs = user.split(".")

    def seg_read(seg, spell):
        toks = re.findall(r"[a-z]+|\d+", seg.lower())
        out = []
        for t in toks:
            if t.isdigit():
                out.extend(EN.ONES[int(c)] for c in t)
            else:
                out.append(" ".join(t.upper()) if spell else t)
        return " ".join(out)

    handle_r = " ".join(handle.upper())
    res = []
    for spell in (False, True):
        u = " dot ".join(seg_read(x, spell) for x in segs)
        for at in ("at the rate", "at"):
            res.append(f"{u} {at} {handle_r}")
    return res


def _variants_domain(s):
    """E-mail domains: common domain words said as words, every label also spelled."""
    user, handle = s.split("@", 1)
    if "." not in handle:
        return _variants_plain(s)
    parts = handle.split(".")
    dom = tables.domain_words()
    worded = " dot ".join(p.lower() if p.lower() in dom else " ".join(p.upper()) for p in parts)
    spelled = " dot ".join(" ".join(p.upper()) for p in parts)
    res = []
    for u in _variants_plain(f"{user}@x"):
        u = re.sub(r"\s(at the rate|at) X$", "", u)
        for at in ("at the rate", "at"):
            res += [f"{u} {at} {worded}", f"{u} {at} {spelled}"]
    return list(dict.fromkeys(res))


def _variants_hyphen(s):
    """A hyphen in the user part is read 'dash' or 'hyphen'."""
    if "-" not in s.split("@")[0]:
        return _variants_domain(s)
    out = []
    for v in _variants_domain(s.replace("-", ".qdashq.")):
        for dash in ("dash", "hyphen"):
            out.append(re.sub(r"\s*dot q dash q dot\s*|\s*dot Q D A S H Q dot\s*|\s*dot qdashq dot\s*", f" {dash} ", v))
    return list(dict.fromkeys(out))


def _url_variants_spelled(s):
    """URL read in three styles: domain words said, everything spelled, 'double U' for www."""
    seps = tables.url_separators()
    dom = tables.domain_words()
    pieces = re.findall(r"[A-Za-z]+|\d|[./:\-_?=&%]", s)

    def read(mode):
        out = []
        for p in pieces:
            if p in seps:
                out.append(seps[p])
            elif p.isdigit():
                out.append(EN.ONES[int(p)])
            elif p.lower() == "www":
                out.append({"word": "W W W", "spell": "W W W", "all": "double U double U double U"}[mode])
            elif mode == "spell" or (mode == "word" and p.lower() not in dom):
                out.append(" ".join(p.upper()))
            else:
                out.append(p.lower())
        return re.sub(r"(?:dot |)$", "", " ".join(out)).strip()

    return list(dict.fromkeys([read("word"), read("spell"), read("all")]))


def url_variants(s):
    """URL readings, the one with host words said first ('cybercrime dot gov dot in')."""
    seps = tables.url_separators()
    dom = tables.domain_words()
    out = _url_variants_spelled(s)
    code = re.search(r"/[^/?]*\d[^/?]*$", s)              # a short-link code (bit.ly/3xYz9) is spelled, a path word is said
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
            words.append(say_piece(p))
    first = re.sub(r"(?:dot |)$", "", " ".join(words)).strip()
    return list(dict.fromkeys([first] + out))


def variants(s):
    """Every accepted reading of a UPI ID / e-mail / URL, the most natural first ('<user> at <domain>')."""
    if "@" not in s:
        return url_variants(s)
    user, handle = s.split("@", 1)
    dom = " dot ".join(domain_piece(p) for p in handle.split(".") if p)
    dom_sp = " dot ".join(" ".join(p.upper()) for p in handle.split(".") if p)
    res = []
    for at in ("at", "at the rate", "at the rate of"):
        for u in (user_read(user, False), user_read(user, True)):
            res += [f"{u} {at} {dom}", f"{u} {at} {dom_sp}"]
    return list(dict.fromkeys(res + _variants_hyphen(s)))


def canonical(f, lang):
    """Always English."""
    return variants(f["s"])[0]


def accepted(f):
    return variants(f["s"])
