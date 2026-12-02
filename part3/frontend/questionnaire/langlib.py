"""The helper functions every generated language shares (``lg_*`` and ``tidy``), written once.

``generated/<code>_functions.py`` holds only that language's data (WORDS, PARTS, MARKS, JOINS ...) and calls
``build(CORE, WORDS, PARTS, PART_FIRST, YEAR, BLOCK, MARKS, ENGLISH_MARKS, JOINS)``; the rule engine reads the returned
functions as the module's public names. Written by hand, not by the emitter: the emitter writes only the data.
"""
from __future__ import annotations

import re

MULT = {"thousand": 1000, "lakh": 10 ** 5, "crore": 10 ** 7, "million": 10 ** 6, "billion": 10 ** 9}


def hundred_word(core):
    """the hundred word as said after a number (सौ of दो सौ, तीन सौ ...), or None where a hundred is one word with it
    (இருநூறு): the word most of 200-900 end with after their multiplier"""
    import collections
    seen = collections.Counter()
    for c in range(2, 10):
        try:
            k, x = core.cardinal(c), core.cardinal(100 * c)
        except (ValueError, KeyError, TypeError):       # a core with no reading for that hundred
            continue
        if k and x and x.startswith(k + " ") and " " not in x[len(k) + 1:]:
            seen[x[len(k) + 1:]] += 1
    word, n = seen.most_common(1)[0] if seen else (None, 0)
    return word if n >= 2 else None


def build(CORE, WORDS, PARTS, PART_FIRST, YEAR, BLOCK, MARKS, ENGLISH_MARKS, JOINS) -> dict:
    """The language's helper functions, as a dict name -> function (``lg_word``, ``lg_month`` ... ``lg_code``, ``tidy``)."""
    PART_WORD = {"morning": WORDS.get("sheet.morning"), "afternoon": WORDS.get("part.afternoon"), "evening": WORDS.get("sheet.evening"),
                 "night": WORDS.get("part.night") or WORDS.get("sheet.night_word"), "noon": WORDS.get("part.afternoon")}
    AP = WORDS.get("_ap") or {}            # am / pm -> the letters as the answers write them, most common first
    DAY_FORM = WORDS.get("_da")             # (ending cut, suffix): the day form in dates (இரண்டு -> இரண்டாம்), or None

    def lg_word(key):
        return WORDS.get(key) or ""

    def lg_month(mo):
        return WORDS.get(f"month.{int(mo)}") or ""

    def lg_weekday(wd):
        return WORDS.get(f"weekday.{int(wd)}") or ""

    def _part_of(h, ap=None, part=None):
        if part and PART_WORD.get(part):
            return part
        if h is None or not PARTS:
            return None
        h24 = h if not ap else h % 12 + (12 if ap == "pm" else 0)
        near = min(PARTS, key=lambda x: min(abs(int(x) - h24), 24 - abs(int(x) - h24)))
        return PARTS[near]

    def lg_part(h, ap=None, part=None):
        p = _part_of(h, ap, part)
        return (PART_WORD.get(p) or "") if p else ""

    def lg_part_first(h, ap=None, part=None):
        """whether the answers put this part of the day's word before the hour"""
        return _part_of(h, ap, part) in PART_FIRST

    def tidy(s):
        """a case ending the reply glued to a number, joined as the language's real text writes it (நான்குஐ -> நான்கை,
        பூஜ்ஜியம்-ஐ -> பூஜ்ஜியத்தை; langgen/joins.py)"""

        def one(m):
            t = m.group(0)
            return JOINS.get(t) or JOINS.get(t.replace("-", "", 1)) or t
        return re.sub(r"[^\s,.!?;:()<>\x22\x27]+", one, s) if JOINS else s

    def lg_comb_last(n):
        """the number with its last group combining (నలభై ఐదు వేల), as said before the currency word"""
        return CORE.cardinal(int(n), comb_last=True)

    def lg_hx(h):
        """the hour with the classifier the language glues to it (Bengali চারটা), learned from the time readings"""
        return CORE.cardinal(int(h) % 12 or 12) + (WORDS.get("_hour_suffix") or "")

    def lg_attr(s):
        """one as said before a noun (ஒரு), for the cardinal one"""
        a1 = WORDS.get("_attr1")
        return a1 if a1 and s == CORE.cardinal(1) else s

    def lg_qw(n, text):
        """a decimal number with its decimals as written (9.70: the zero kept), digit by digit or as a number as the
        answers read two decimals (else as the core reads decimals)"""
        mode = (WORDS.get("_qw") or {}).get("mode") or ("digits" if CORE.T.get("decimal") == "digits" else "number")
        by_digit = mode == "digits"
        m = re.search(r"\d[.](\d+)", text or "")
        if not m:
            return CORE.quantity(n)
        ds = m.group(1)
        tail = CORE.digits(ds) if by_digit else CORE.cardinal(int(ds))
        return f"{CORE.cardinal(int(n))} {CORE.T.get('point') or 'point'} {tail}"

    def lg_ordinal_written(text):
        """the span writes a day as an ordinal (15th, the 3rd)"""
        return bool(re.search(r"\d\s*(st|nd|rd|th)(?![a-z])", text or "", re.IGNORECASE))

    def lg_dp(text):
        """the digits written after the decimal point of the span (₹3.20 lakh: 2)"""
        m = re.search(r"\d[.](\d+)", text or "")
        return len(m.group(1)) if m else 0

    def lg_mark(mark=None, approx=False, side=0):
        """the words a mark puts before (side 0) or after (side 1) a value; English words where the answers did not decide
        (a mark is never dropped)"""
        key = "approx" if approx else mark
        if not key:
            return ""
        if key == "lead_plus":
            return (WORDS.get("code.plus") or WORDS.get("sheet.plus") or "plus") if side == 0 else ""
        if key == "at":
            return "at" if side == 0 else ""
        pair = MARKS.get(key) or ENGLISH_MARKS.get(key, ("", ""))
        return pair[side]

    def lg_noun(noun):
        """a date noun the reply writes: as written when in the language's script (with its ending: தேதிக்குள்), else the
        language's own word (tareekh -> तारीख)"""
        n = sum(BLOCK[0] <= ord(c) <= BLOCK[1] for c in noun or "")
        return noun if n >= len([c for c in noun or "" if c.isalpha()]) / 2 else (WORDS.get("sheet.date_noun") or noun)

    def lg_unless_next(word, nxt=""):
        """a word the reading ends with, unless the reply's next word already is it (with an ending: வரைக்கும்)"""
        w = (nxt or "").strip()
        return "" if w and w.startswith(word[:max(2, len(word) - 1)]) else word

    def lg_unless(word, written_next=False):
        """a word the template ends with, unless the reply writes it right after the span"""
        return "" if written_next else word

    def lg_unless_written(reading, nxt=""):
        """a word the reading says that the reply writes right after the span (4:30 மணி நேரம்: நேரம்) is not said twice:
        its last occurrence in the reading is dropped (the reply's word may carry an ending)"""
        w = (nxt or "").strip(" ,.;:!?")
        toks = reading.split()
        for i in range(len(toks) - 1, -1, -1):
            if w and len(toks[i]) >= 3 and w.startswith(toks[i][:max(3, len(toks[i]) - 2)]):     # its stem: நேரம் / நேரத்துக்கு
                return " ".join(toks[:i] + toks[i + 1:])
        return reading

    def lg_hour_unit(clock, nxt=""):
        """the written clock word, alone or with the word after it, spells the language's hour unit (மணி நேரம்: மணிநேரம்):
        the span is a duration, not a clock time"""
        u = (WORDS.get("unit.hour") or "").replace(" ", "")
        c = (clock or "").replace(" ", "")
        if not u or not c:
            return False
        stem = u[:max(2, len(u) - 2)]                  # the unit's stem takes an ending (மணி நேரத்தில்)
        return c == u or (c + (nxt or "").strip()).startswith(stem) and len(c) < len(stem)

    def lg_clock_written(reading, written):
        """the reply's clock word inside the span (7:15 மணிக்கு, 7-9 மணிக்குள்ள) is said as written, as one written after
        the span is: it takes the place of the clock word the reading ends with, else follows the reading; where the
        reading says the clock word earlier (X மணி Y நிமிடம்), the written ending goes on the last word. The reply's ending
        is never dropped."""
        w = WORDS.get("sheet.clock_word") or ""
        written = (written or "").strip()
        stem = w[:max(2, len(w) - 1)]
        if not w or not written or not written.startswith(stem):
            return reading
        head, _, last = reading.rpartition(" ")
        if last.startswith(stem):
            return (head + " " if head else "") + written
        if not any(x.startswith(stem) for x in reading.split()):
            return reading + " " + written
        ending = written[len(w):] if written.startswith(w) else ""
        return reading + ending

    def lg_ap(ap=None, h=None):
        ap = ap or ("pm" if h is not None and int(h) >= 12 else "am")
        xs = AP.get(ap) or []
        return xs[0] if xs else ap

    def lg_dayform(d):
        c = CORE.cardinal(int(d))
        if not DAY_FORM:
            return c
        cut, suf = DAY_FORM
        ws = c.split()
        if cut and not ws[-1].endswith(cut):
            return c
        ws[-1] = ws[-1][:len(ws[-1]) - len(cut)] + suf
        return " ".join(ws)

    def lg_scale_comb(scale):
        """the scale word's combining form the core learned (లక్షల), else the word"""
        r = CORE.T.get("rule", {}).get(f"{scale}|comb")
        return r[1] if r and r[0] == "compose" else lg_scale(scale)

    def lg_scale(scale):
        return WORDS.get(f"sheet.{scale}") or WORDS.get(f"scale.{scale}") or scale

    def lg_mult(scale):
        return MULT.get(scale, 1)

    def lg_cur(written_next=False, written=None):
        """the rupee word: a money fact says its currency even when the reply writes none (5 lakh), unless the reply writes
        it right after the span; a currency word the reply writes in the language's script is said as written (15
        रुपिया, 50 रुपये: the speaker says the word the reply wrote), as a unit is (lg_unit)"""
        if written_next:
            return ""
        w = (written or "").strip()
        k = sum(BLOCK[0] <= ord(c) <= BLOCK[1] for c in w)
        if k and k >= len([c for c in w if c.isalpha()]) / 2:
            return w
        return WORDS.get("sheet.currency_major") or ""

    def lg_currency(cur):
        return WORDS.get(f"currency.{cur}") or ""

    def lg_unit(unit, n=None, written=None):
        """the language's word for a unit; a unit the reply writes in the language's script is said as written, with its
        ending (7-9 மணிக்குள்ள), as a date noun is (lg_noun)"""
        w = (written or "").strip()
        k = sum(BLOCK[0] <= ord(c) <= BLOCK[1] for c in w)
        if k and k >= len([c for c in w if c.isalpha()]) / 2:        # letters, mostly the language's (not '%')
            return w
        if unit == "percent":
            return WORDS.get("sheet.percent") or ""
        if unit == "hourc":                     # an hour written with the clock word (9-11 மணி): the clock word
            return WORDS.get("sheet.clock_word") or WORDS.get("unit.hour") or ""
        key = {"kilometre": "km", "kilometer": "km", "kilogram": "kg", "gram": "g", "litre": "l", "liter": "l", "meter": "m",
               "metre": "m", "centimetre": "cm", "centimeter": "cm", "minutes": "minute", "hours": "hour", "days": "day",
               "months": "month", "years": "year", "seconds": "second"}.get(unit, unit)
        return WORDS.get(f"unit.{key}") or ""

    hundred = hundred_word(CORE)

    def lg_year(y):
        """YEAR: "pairs" / "cardinal" for every year, or {century: "pairs" / "hundreds" / "cardinal"} as the answers
        read the centuries asked, a year of another century read as the nearest one asked; a whole thousand's century
        (10xx, 20xx) is never read in hundreds (ten hundred is a thousand)"""
        y = int(y)
        shape = YEAR
        if isinstance(YEAR, dict):
            shape = YEAR[min(YEAR, key=lambda c: (abs(int(c) - y // 100), -int(c)))] if YEAR else "cardinal"
        if shape == "pairs" and 1000 <= y < 10000 and y % 100:
            return f"{CORE.cardinal(y // 100)} {CORE.cardinal(y % 100)}"
        if shape == "hundreds" and hundred and 1000 <= y < 10000 and (y // 100) % 10:   # ten hundred is a thousand
            return f"{CORE.cardinal(y // 100)} {hundred}" + (f" {CORE.cardinal(y % 100)}" if y % 100 else "")
        return CORE.cardinal(y)

    def lg_code(s, groups=None):
        """a code or phone number: digits with the language's digit words, letters by their English names, + with the
        language's word for plus; a pause between the written groups"""
        s = s or ""
        segs, i = [], 0
        for n in (groups or [len(s)]):
            segs.append(s[i:i + n])
            i += n
        if i < len(s):
            segs.append(s[i:])
        out = []
        for seg in segs:
            ws = []
            for c in seg:
                if c.isdigit():
                    ws.append(CORE.NUM[int(c)])
                elif c == "+":
                    ws.append(WORDS.get("code.plus") or WORDS.get("sheet.plus") or "plus")   # + before a country code
                elif c.isalpha():
                    ws.append(c.upper())
            if ws:
                out.append(" ".join(ws))
        return ", ".join(out)

    return {
        "lg_word": lg_word,
        "lg_month": lg_month,
        "lg_weekday": lg_weekday,
        "lg_part": lg_part,
        "lg_part_first": lg_part_first,
        "tidy": tidy,
        "lg_comb_last": lg_comb_last,
        "lg_hx": lg_hx,
        "lg_attr": lg_attr,
        "lg_qw": lg_qw,
        "lg_ordinal_written": lg_ordinal_written,
        "lg_dp": lg_dp,
        "lg_mark": lg_mark,
        "lg_noun": lg_noun,
        "lg_unless_next": lg_unless_next,
        "lg_unless": lg_unless,
        "lg_unless_written": lg_unless_written,
        "lg_hour_unit": lg_hour_unit,
        "lg_clock_written": lg_clock_written,
        "lg_ap": lg_ap,
        "lg_dayform": lg_dayform,
        "lg_scale_comb": lg_scale_comb,
        "lg_scale": lg_scale,
        "lg_mult": lg_mult,
        "lg_cur": lg_cur,
        "lg_currency": lg_currency,
        "lg_unit": lg_unit,
        "lg_year": lg_year,
        "lg_code": lg_code,
    }
