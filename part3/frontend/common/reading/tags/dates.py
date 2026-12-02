"""DATETIME, calendar dates and years. Reader kind ``DATE``.

The written shapes are parse rules in ``rules/common/DATETIME.star`` (and ``rules/<lang>/DATETIME.star`` for a language's
own); this module holds the two that are Python resolvers (``parse_weekday``, ``parse_until``), the helpers the router uses,
and the scorer's accepted readings.

Spec: ``{"type": "date", "d": 15, "mo": 8, "y": 2025}`` where ``d`` and ``y`` may be None (a month and year: card expiry
``11/26``; a bare year: ``y`` only with ``year=True``), plus optional ``to_d`` (10-12 Nov), ``ord`` (Tamil ordinal dates
8ஆம் தேதி, or a day with no month: 5 तारीख), ``to_y`` (FY 2024-25), ``decade`` (1990s), ``until`` (a second full date: 15 Jul 1903 -
2 Oct 1975). Days of the week: ``{"type": "date", "d": None, "mo": None, "y": None, "wd": 1}`` plus ``to_wd`` (Mon-Fri) or ``nth`` (2nd & 4th Sat).

Written forms read: 15 Nov · 15th of August, 2025 · Nov 15 · 15/08/2025 · 15-08-25 · 15.08 · 2025-08-15 · 19-Nov · 15 अगस्त ·
ஆகஸ்ட் 15 · 10-12 Nov · 12 முதல் 14 Dec · 7-லிருந்து 16 Nov · 11/26 · 03/2027 · Dec '26 · 8ஆம் தேதி March · ஜனவரி 5-ஆம் தேதி · 2019 · सन 1999 · 1990s · FY 2024-25 · Sat · Mon-Fri ·
2nd & 4th Sat.
"""
from __future__ import annotations

import itertools
import re

from frontend.common.reading import parse as P
from frontend.common.reading import tables
from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA

_MONTH_W = r"[^\d\s,.\-'’]+"


def _months():
    """(every written month word -> number, English words -> number)"""
    return tables.month_surfaces()


def month_name(mo, lang):
    return tables.month_names()[lang][mo]


def parse_weekday(t: str):
    """A short day name (Sat), a run of days (Mon-Fri, Monday to Friday), or ordinals of one day (2nd & 4th Sat)."""
    _, short, written = tables.weekdays()
    day = {"type": "date", "d": None, "mo": None, "y": None}
    m = re.fullmatch(rf"([A-Za-z]+)\.?{P.RANGE_SEP}([A-Za-z]+)\.?", t, re.IGNORECASE)
    if m and m.group(1).lower() in written and m.group(2).lower() in written:
        return dict(day, wd=written[m.group(1).lower()], to_wd=written[m.group(2).lower()])
    m = re.fullmatch(r"((?:\d(?:st|nd|rd|th)\s*(?:&|,|and|aur|और)?\s*)+)([A-Za-z]+)\.?", t, re.IGNORECASE)
    if m and m.group(2).lower() in written:
        return dict(day, wd=written[m.group(2).lower()], nth=[int(n) for n in re.findall(r"\d", m.group(1))])
    m = re.fullmatch(r"([A-Za-z]+)\.?", t)
    return dict(day, wd=short[m.group(1).lower()]) if m and m.group(1).lower() in short else None


def parse_until(t: str):
    """Two full dates: 15 Jul 1903 - 2 Oct 1975."""
    for m in re.finditer(P.RANGE_SEP, t):
        a, b = t[:m.start()], t[m.end():]
        if re.search(r"\d", a) and re.search(r"\d", b):
            first, last = P.parse_fact("DATE", a), P.parse_fact("DATE", b)
            if first and last and first.get("d") and first.get("mo") and last.get("d") and last.get("mo"):
                return dict(first, until=last)
    return None


# ---------------------------------------------------------------------------------------- readings (languages/*/read.py)
def is_special(f):
    """Ordinal / day-only dates, bare years, financial years and decades take ``read.date_special`` (or the weekday reading in ``readings``)."""
    d, mo, y = f.get("d"), f.get("mo"), f.get("y")
    if f.get("wd"):
        return True
    if d is not None and (f.get("ord") or mo is None):
        return True
    return d is None and (f.get("year") or mo is None) and bool(y)


def accepted_v1(f):
    """Every day / month / year word combination in the three languages."""
    d, mo, y = f["d"], f["mo"], f.get("y")
    days = [HI.NUM[d], EN.lt100(d), EN.ordinal(d)]
    months = [month_name(mo, "hi"), month_name(mo, "en"), month_name(mo, "ta")]
    years = ([HI.cardinal(y)] + EN.year(y)) if y else [None]
    out = []
    for dd, mm, yy in itertools.product(days, months, years):
        for pat in (f"{dd} {mm}", f"{mm} {dd}", f"{dd} of {mm}", f"the {dd} of {mm}"):
            out.append(pat + (f" {yy}" if yy else ""))
    return out


def accepted_month_year(f, canonical):
    mo, y = f["mo"], f.get("y")
    ys = ([HI.cardinal(y), TA.cardinal(y)] + EN.year(y)) if y else [None]
    out = []
    for mname in (month_name(mo, "hi"), month_name(mo, "en"), month_name(mo, "ta"), month_name(mo, "en_abbr")):
        for yy in ys:
            out.append(f"{mname} {yy}" if yy else mname)
    return list(dict.fromkeys(out + [canonical(f, l) for l in ("hi", "en", "ta")]))


def accepted_special(f, canonical, accepted_v6):
    """Readings of ordinal / day-only dates, years, financial years."""
    out = [canonical(f, l) for l in ("hi", "en", "ta")]
    if f.get("d") is not None:
        d = f["d"]
        out += [HI.NUM[d], EN.cardinal(d), TA.cardinal(d), f"{HI.NUM[d]} तारीख", f"{TA.cardinal(d)} தேதி", TA.ordinal_date(d) + " தேதி"]
        if f.get("mo"):
            core = {k: v for k, v in f.items() if k not in ("ord",)}
            out += accepted_v6(core)
    if f.get("y") and f.get("d") is None and not f.get("to_y"):
        y = f["y"]
        out += EN.year(y) + [HI.cardinal(y), HI.year(y), TA.cardinal(y)]
    if f.get("to_y"):
        a, b = f["y"], f["to_y"]
        for sep in ("to", "se", "से", "முதல்"):
            out += [f"{x} {sep} {z}" for x in EN.year(a) + [HI.cardinal(a), TA.cardinal(a)]
                    for z in EN.year(b) + [HI.cardinal(b), TA.cardinal(b), EN.lt100(b % 100), HI.NUM[b % 100]]]
    return list(dict.fromkeys(out))
