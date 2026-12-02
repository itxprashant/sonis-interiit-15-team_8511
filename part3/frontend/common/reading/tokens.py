"""Tokens and labels: how a reply is cut into renderer tokens and how labelled tokens group into items.

The tagger labels whitespace words. The renderer works on slightly finer tokens: a word is cut where Latin meets Tamil or
Devanagari (``meeting-ல`` -> ``meeting`` + attached ``ல``), where a romanised case ending follows a hyphen (``mani-kku``,
``500-ko``), where an Indic suffix is glued straight onto a Latin token (``2024ல்``), and where a word runs into an amount (``wage$17``). Attached tokens are rendered
without a space before them so the suffix stays on its word.

A token is ``{"text", "start", "end", "attached"}``.
"""
from __future__ import annotations

import re

from frontend.common import scripts

_TRAIL_CLASS = scripts.mark_class(",?!:;")          # the marks that end a word (the registry languages' sentence marks)
NEUTRAL = set(".,?!:;'\"()-/@%₹+&*_#")
WORD_LABELS = scripts.label_set()          # one plain-word label per registry language: EN, HI, TA ...


def script_of(c: str):
    """Language code for a letter of a native script ('hi', 'ta'), None for neutral punctuation, 'x' for anything else."""
    native = scripts.native_of_char(c)
    if native is not None:
        return native
    if c in NEUTRAL:
        return None
    return "x"


def _split_scripts(raw: str) -> list[dict]:
    """Whitespace chunks, cut where Latin meets an Indic script."""
    toks = []
    for m in re.finditer(r"\S+", raw):
        chunk, base = m.group(), m.start()
        cuts, prev = [0], None
        for i, c in enumerate(chunk):
            k = script_of(c)
            if k is None:
                continue
            if prev is not None and k != prev:                 # a native script meets Latin (or another native script)
                cuts.append(i)
            prev = k
        cuts.append(len(chunk))
        for j in range(len(cuts) - 1):
            a, b = cuts[j], cuts[j + 1]
            text = chunk[a:b]
            if j < len(cuts) - 2:
                stripped = text.rstrip("-")
                b = a + len(stripped)
                text = stripped
            if not text:
                continue
            toks.append({"text": text, "start": base + a, "end": base + b, "attached": j > 0})
    return toks


def _split_roman_suffix(raw: str, toks: list[dict]) -> list[dict]:
    """A romanised Tamil ending after a hyphen is its own attached token (`mani-kku`, `meeting-la`, `Rs 500/-ku`)."""
    ta_sfx = set(scripts.lex_rows("glued_ending", "ta"))
    out = []
    for t in toks:
        if t["text"].endswith("/") and raw[t["end"]:t["end"] + 1] == "-":     # `Rs 500/-` before a Tamil ending
            t = dict(t, text=t["text"] + "-", end=t["end"] + 1)
        ta = scripts.NATIVE["ta"][1:-1]           # Tamil writes case endings after a hyphen: mani-kku, meeting-ல
        m = re.fullmatch(rf"(.*[A-Za-z0-9%).{ta}]|.*/-)-([A-Za-z]+|[{ta}]+)([,.?!;:]*)", t["text"])
        if m and (m.group(2).lower() in ta_sfx or re.fullmatch(f"[{ta}]+", m.group(2))):
            a = m.group(1)
            sfx = m.group(2) + m.group(3)
            out.append(dict(t, text=a, end=t["start"] + len(a)))
            out.append({"text": sfx, "start": t["start"] + len(a) + 1, "end": t["end"], "attached": True})
        else:
            out.append(t)
    return out


def _split_glued_suffix(toks: list[dict]) -> list[dict]:
    """An Indic suffix glued onto a Latin token (`2024ல்`, `OTPக்கு`) or a Hindi postposition after a hyphen on a number
    (`500-ko`, `5-tak`) becomes its own attached token."""
    hi_sfx = scripts.lex_alt("glued_ending", "hi")
    out = []
    for t in toks:
        m = re.fullmatch(rf"([A-Za-z0-9@._/:+-]*[A-Za-z0-9])({scripts.native_class()}+)([,.?!;:)]*)", t["text"]) or \
            re.fullmatch(rf"([A-Za-z0-9@._/:+%₹]*\d[A-Za-z0-9%]*)-((?:{hi_sfx})(?:[,.?!;:)]*))()", t["text"])
        if m and not t.get("attached"):
            a = m.group(1)
            out.append(dict(t, text=a, end=t["start"] + len(a)))
            out.append({"text": m.group(2) + m.group(3), "start": t["start"] + len(a), "end": t["end"], "attached": True})
        else:
            out.append(t)
    return out


def _split_glued_currency(toks: list[dict]) -> list[dict]:
    """A word run straight into an amount (`wage$17`, `fees₹500`, `me10₹`) is two tokens. `US$5` and `NZ$5` are one: their
    capitals are part of the currency."""
    out = []
    for t in toks:
        m = re.fullmatch(r"([A-Za-z]*[a-z]{2})([₹$€£]\d.*|\d[\d,.]*[₹$€£][,.?!;:]*)", t["text"])
        if m:
            a = m.group(1)
            out.append(dict(t, text=a, end=t["start"] + len(a)))
            out.append(dict(t, text=m.group(2), start=t["start"] + len(a), attached=False))
        else:
            out.append(t)
    return out


def pretokenize(raw: str) -> list[dict]:
    """Raw reply -> renderer tokens."""
    return _split_glued_currency(_split_glued_suffix(_split_roman_suffix(raw, _split_scripts(raw))))


def split_punct(text: str):
    """'(₹500,' -> ('(', '₹500', ','): leading quotes / brackets, the core, trailing punctuation."""
    m = re.fullmatch(r"([\"'“‘«(\[{]*)(.*?)([" + _TRAIL_CLASS + r"\"'”’»)\]}…]*)", text, re.DOTALL)
    return m.group(1), m.group(2), m.group(3)


_DOTTED = re.compile(r"(?i)(?:^|[^a-z])(?:" + scripts.lex_alt("dotted_abbr") + r")$")
_DOTTED_UNIT = re.compile(r"(?i)(?:^|\s)(?:" + scripts.lex_alt("dotted_abbr_unit") + r")$")
# a unit written with a dot (mins., kms., sq.ft.): the unit is read, the dot is the writer's (a full stop or nothing)
UNIT_DOT = re.compile(r"(?i)(?:^|[^a-z.])(?:" + scripts.lex_alt("unit_dot") + r")$")


def split_fact_punct(text: str):
    """Core and trailing punctuation of a fact span. The dot of 'cr.', 'Rs.', 'p.a.', 'a.m.' belongs to the fact, not to the
    sentence. The dot of a dotted unit ('5 kms.', '10 mins.', '1200 sq.ft.') stays in the punctuation, so the unit reads
    as a unit; the renderer decides there whether it is a full stop."""
    _, core, p = split_punct(text)
    if p.startswith(".") and _DOTTED.search(core):
        core, p = core + ".", p[1:]
    if p.startswith(".") and _DOTTED_UNIT.search(core):
        core, p = core + ".", p[1:]
    return core, p


def items(tokens: list[dict], labels: list[str]) -> list[dict]:
    """Group labelled tokens: a word item per plain token (``kind=word, lang``), one entity item per B-/I- run of the
    same renderer kind (``kind=ent, typ``; an attached token starts a new item)."""
    out = []
    for i, (t, l) in enumerate(zip(tokens, labels)):
        if l in WORD_LABELS:
            out.append({"kind": "word", "lang": l.lower(), "toks": [i]})
            continue
        bio, typ = l.split("-", 1)
        if bio == "I" and out and out[-1]["kind"] == "ent" and out[-1]["typ"] == typ and not t.get("attached", False):
            out[-1]["toks"].append(i)
        else:
            out.append({"kind": "ent", "typ": typ, "toks": [i]})
    return out


def ascii_digits(s: str) -> str:
    """Native digits (०-९, ௦-௯: the registry's ``digit_zero``) -> ASCII."""
    zeros = [z for _code, _block, z in scripts.natives() if z is not None]
    out = []
    for c in s:
        o = ord(c)
        z = next((z for z in zeros if z <= o <= z + 9), None)
        out.append(str(o - z) if z is not None else c)
    return "".join(out)


def pre_clean(t: str) -> str:
    """Fold native digits, dashes and no-break spaces; drop zero-width characters; collapse spaces."""
    t = ascii_digits(t).replace(" ", " ").replace("−", "-").replace("–", "-").replace("—", "-")
    t = t.replace("⁄", "/").replace("∕", "/")                       # fraction slash, division slash: a slash
    t = re.sub(r"[\u200b-\u200d]", "", t)
    t = re.sub(r"(\d) +([½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅐⅑⅒])", r"\1\2", t)          # 2 ½ kg: a spaced mixed number reads like 2½
    return re.sub(r"\s+", " ", t).strip()
