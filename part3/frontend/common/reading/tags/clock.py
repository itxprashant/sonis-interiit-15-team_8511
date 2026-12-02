"""DATETIME, clock times. Reader kind ``TIME``.

Spec: ``{"type": "time", "h": 4, "m": 30}`` plus optional ``ap`` ("am"/"pm"), ``to_h`` / ``to_m`` / ``to_ap`` (a range), ``hrs``
(written with hrs / hours: said in English).
Hours are 1-12 with ``ap``, or 0-23 without (a 24-hour clock is read as written in English and as a 12-hour time with the
part of the day in Hindi and Tamil).

Written forms read: 4:30 · 4.30 PM · 3:35a.m. · 9 baje · 7 மணிக்கு · 16:30 hrs · 2300 hrs · सुबह 6 बजे · raat 1 baje (= 1 am) ·
saade 4 baje · paune 5 · 4-7 PM · 10:00 AM - 12:00 PM.
"""
from __future__ import annotations

import re

from frontend.common.reading import languages, tables
from frontend.common.reading import parse as P
from frontend.common.reading.languages import cues
from frontend.common.reading.verbalisers import english as EN
from frontend.common.reading.verbalisers import hindi as HI
from frontend.common.reading.verbalisers import tamil as TA

_PERIOD_CUE = re.compile(rf"(?i)[ap]\.?\s*m|{cues.alt('clock_mark')}")


def _core(t: str):
    """One time after rewriting native words: period words (सुबह, raat, காலை) set am/pm; '2300 hrs' is a 24-hour time."""
    period_of, _ = tables.period_words()
    t = P.native_to_en(t)
    period = None
    m = re.match(r"^(\S+)\s+(.*)$", t)
    if m and m.group(1).lower() in period_of:
        period, t = m.group(1).lower(), m.group(2)
    m = re.match(r"^(.*?)\s+(\S+)$", t)
    if m and m.group(2).lower() in period_of:
        period, t = period or m.group(2).lower(), m.group(1)
    m = re.fullmatch(r"(\d{2})(\d{2})\s*(?:hrs|hours|hr|h)\.?", t, re.IGNORECASE)       # 2300 hrs, 0930 hours
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        return {"type": "time", "h": h, "m": mi, "hrs": True} if h < 24 and mi < 60 else None
    spec = P.parse_strict("TIME", t)
    if spec is None:
        m = re.fullmatch(r"(\d{1,2})(?:[:.](\d{2}))?\s*(?:baje)?", t, re.IGNORECASE)
        if not m:
            return None
        spec = {"type": "time", "h": int(m.group(1)), "m": int(m.group(2) or 0)}
        if not (0 <= spec["h"] <= 23 and spec["m"] < 60):
            return None
    if period and "ap" not in spec and 1 <= spec["h"] <= 12:
        ap = period_of[period]
        if period in cues.word_set("night_word") and (spec["h"] == 12 or spec["h"] <= 3):   # 1 baje raat = 1 am
            ap = "am"
        spec = dict(spec, ap=ap)
    return spec


def parse_more(t: str):
    """A range of two times (its closing word is part of the reading), or one time with native words."""
    m = re.fullmatch(rf"(.+?){P.RANGE_SEP}(.+)", re.sub(rf"(?i){P.RANGE_CLOSE}", "", t), re.IGNORECASE)
    if m and re.search(r"\d", m.group(1)) and re.search(r"\d", m.group(2)):
        b = _core(m.group(2))
        left = m.group(1)
        if b and b.get("ap") and not _PERIOD_CUE.search(left):
            left = f"{left} {b['ap']}"
        a = _core(left)
        if a and b:
            return dict(a, to_h=b["h"], to_m=b["m"], **({"to_ap": b["ap"]} if b.get("ap") else {}))
    return _core(t)


# ---------------------------------------------------------------------------------------- readings (languages/*/read.py)
def range_end(f):
    return {"type": "time", "h": f["to_h"], "m": f.get("to_m", 0), **({"ap": f["to_ap"]} if f.get("to_ap") else {})}


def _accepted_12h(f):
    """Hindi, English and Tamil readings of a 12-hour time without am/pm."""
    h, m = f["h"], f["m"]
    hi = [languages.get("hi").read.clock(h, m)]
    if m:
        hi.append(f"{HI.NUM[h]} बजकर {HI.NUM[m]} मिनट")
    hi += [x.replace(" बजे", "") for x in hi if x.endswith(" बजे")]
    en = [languages.get("en").read.clock(h, m)]
    if m == 0:
        en += [EN.ONES[h]]
    if m == 30:
        en.append(f"half past {EN.ONES[h]}")
    if m == 15:
        en.append(f"quarter past {EN.ONES[h]}")
    if m == 45:
        en.append(f"quarter to {EN.ONES[h % 12 + 1]}")
    if 0 < m < 10:
        en.append(f"{EN.lt100(h)} {EN.ONES[m]}")
    hh = h % 12 or 12
    ta = []
    if m == 0:
        ta = [f"{TA.HOUR[hh]} மணி"] + ([f"{TA.HOUR_ALT[hh]} மணி"] if hh in TA.HOUR_ALT else [])
    elif m == 30:
        ta = [f"{TA.HALF_HOUR[hh]} மணி"] + ([f"{TA.HALF_HOUR_ALT[hh]} மணி"] if hh in TA.HALF_HOUR_ALT else [])
    return hi + en + ta


def accepted_v1(f, canonical=None):
    """Hindi / English readings of one time, with am/pm or 24-hour variants where the spec has them. ``canonical`` is the
    top-level reading function (its Hindi 24-hour reading carries the part of the day)."""
    canonical = canonical or (lambda spec, lang: languages.get(lang).read.time(spec))
    h, m, ap = f["h"], f["m"], f.get("ap")
    if h > 12 or ap:
        h12 = h - 12 if h > 12 else h
        out = _accepted_12h({"type": "time", "h": h12, "m": m}) + [canonical(f, "hi"), canonical(f, "en")]
        tails = [" P M", " pm"] if (ap == "pm" or h > 12) else [" A M", " am"]
        out += [x + t for x in out[:] for t in tails]
        return list(dict.fromkeys(out))
    return _accepted_12h(f)


def accepted_ta(f):
    can = languages.get("ta").read.time(f)
    bare = re.sub(r"^(?:காலை|மதியம்|மாலை|இரவு) ", "", can)
    return list(dict.fromkeys([can, bare]))


def accepted_range(f, core, accepted):
    out = []
    for a in accepted(core)[:10]:
        for b in accepted(range_end(f))[:10]:
            out += [f"{a} से {b} तक", f"{a} से {b}", f"{a} to {b}", f"{a} முதல் {b} வரை"]
    return out
