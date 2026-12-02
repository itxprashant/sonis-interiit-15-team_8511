"""The questions the language builder asks, the same for every language (only the language's name and script are filled
in). Every instance question is a designed, language-neutral written form (digits, ₹, English abbreviations) whose meaning
is known, so an answer is checked and aligned against that meaning, never against a model's own statement of it. No form
comes from an eval set.

    python -m eval.experiments.questionnaire.langgen.ask --langs hi,ta,te,kn     # writes inputs/lg_<code>.jsonl

Formats (set "lg.<code>", key "lg.<code>|<fmt>|<item>"; every question also as 3 samples at T = 0.8, key + "|s"):
    N   a number said aloud (0-100, the multiples and first followers of every scale, check numbers)
    Q   a quantity with a fraction (1.5, 2.5 ...) and a few decimals
    O   an ordinal before a noun (the 5th floor)
    L   a word: the decision sheet's rows, months, weekdays, scale and currency words, units, parts of the day
    W   how romanised replies spell a word the parser must recognise (the clock word, rupees, lakh, the range words ...)
    C   a designed written form of one class (time, date, year, amount, range, percent, measure, code), said aloud
Round 13 adds KB (a batch of seed words), KL (a recall list), LN (a letter name) and CK (a designed code form); see questions13
below and langgen/seeds.py. Round 12 (C12: the split decisions asked again, durations written like a clock, numbers in names)
is questions12.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from eval.experiments.questionnaire.langgen.spec import LANGS, Lang
from eval.experiments.questionnaire.sheet import QUESTIONS as SHEET

INPUTS = Path(__file__).resolve().parents[1] / "inputs"
JSON_SPOKEN = 'Answer with one JSON object only: {"spoken": "<the words>", "alternatives": ["..."]}'
JSON_WORD = 'Answer with one JSON object only: {"answer": "<word or words>", "alternatives": ["..."]}'


# ------------------------------------------------------------------------------------------------------------ numbers
def numbers():
    """(number, role): 'core' numbers build the number core; 'check' numbers are never used to build it."""
    core = list(range(101))
    core += [k * 100 for k in range(2, 10)] + [k * 100 + 1 for k in range(1, 10)] + [k * 100 + 50 for k in (1, 2, 5)]
    core += [k * 1000 for k in list(range(1, 21)) + [25, 30, 40, 50, 60, 70, 80, 90, 99]]
    core += [k * 1000 + 1 for k in (1, 2, 5, 10, 25, 99)] + [1100, 2500]
    core += [k * 10 ** 5 for k in (1, 2, 3, 5, 10, 15, 20, 25, 50, 99)] + [k * 10 ** 5 + 1 for k in (1, 2, 25)] + [150000]
    core += [k * 10 ** 7 for k in (1, 2, 3, 5, 10, 25, 100)] + [k * 10 ** 7 + 1 for k in (1, 2, 25)] + [15000000]
    core = sorted(set(core))
    rnd = random.Random(29)
    check = sorted({rnd.randint(101, 999) for _ in range(8)} | {rnd.randint(1001, 99999) for _ in range(10)}
                   | {rnd.randint(100001, 9999999) for _ in range(8)} | {rnd.randint(10 ** 7 + 1, 99 * 10 ** 7) for _ in range(6)})
    return [(n, "core") for n in core] + [(n, "check") for n in check if n not in core]


QTY = ["1.5", "2.5", "3.5", "4.5", "7.5", "10.5", "12.5", "0.5", "3.25", "7.75", "2.4", "0.05", "15.6"]
ORDINALS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20, 21, 25, 30, 31]

# ------------------------------------------------------------------------------------------------------------ words
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
UNITS = [("km", "kilometres (as in 5 km)"), ("kg", "kilograms (as in 2 kg)"), ("g", "grams (as in 500 g)"),
         ("l", "litres (as in 3 litres)"), ("m", "metres (as in 200 m)"), ("cm", "centimetres (as in 30 cm)"),
         ("minute", "minutes (as in 45 minutes)"), ("hour", "hours (as in 2 hours)"), ("day", "days (as in 10 days)"),
         ("month", "months (as in 6 months)"), ("year", "years (as in 3 years)"), ("second", "seconds (as in 30 seconds)")]
WORDS = ([(f"sheet.{k}", q) for k, _, q in SHEET]
         + [(f"month.{i + 1}", f"the name of the month {m}") for i, m in enumerate(MONTHS)]
         + [(f"weekday.{i + 1}", f"the name of the day {d}") for i, d in enumerate(WEEKDAYS)]
         + [(f"scale.{w}", f"the number word '{w}' (as in 2 {w})") for w in ("hundred", "million", "billion")]
         + [(f"currency.{c}", f"the currency word '{w}' (as in {ex})") for c, w, ex in
            (("USD", "dollars", "50 dollars"), ("EUR", "euros", "50 euros"), ("GBP", "pounds", "50 pounds"))]
         + [(f"unit.{u}", f"the word for {w}") for u, w in UNITS]
         + [("part.afternoon", "the word for the part of the day said before an afternoon clock time (as in '2 in the afternoon')"),
            ("part.night", "the word for the part of the day said before a clock time at night (as in '10 at night')"),
            ("word.minutes", "the word for minutes said after the minutes of a clock time, if a speaker says one"),
            ("word.half_past", "how 'half past' is said before an hour (as in 'half past four'), if the language has a word for it"),
            ("word.quarter_past", "how 'quarter past' is said before an hour (as in 'quarter past four'), if it has a word"),
            ("word.quarter_to", "how 'quarter to' is said before an hour (as in 'quarter to five'), if it has a word")])

# the written side: how replies written in Latin letters spell the words a parser must recognise
WRITTEN = [("clock_word", "the word said after the hour of a clock time (like English o'clock), as in '4 ___'"),
           ("rupees", "the word for rupees after an amount"), ("paise", "the word for paise"),
           ("hundred", "the word for hundred"), ("thousand", "the word for thousand"), ("lakh", "the word for lakh"),
           ("crore", "the word for crore"), ("range_to", "the word between the two ends of a range, as in '5 ___ 7 days'"),
           ("range_close", "the word that closes a range or a deadline, as in 'from 5 to 7 ___' or 'by 5 pm ___' (until)"),
           ("date_noun", "the word for 'date' said after a day number, as in 'the 5th ___'"),
           ("morning", "the word for morning before a clock time"), ("afternoon", "the word for afternoon before a clock time"),
           ("evening", "the word for evening before a clock time"), ("night", "the word for night before a clock time"),
           ("minutes", "the word for minutes"), ("hours", "the word for hours (a duration)"), ("days", "the word for days"),
           ("half_past", "the word for 'half past' before an hour (as in 'half past 4'), if there is one"),
           ("quarter_past", "the word for 'quarter past' before an hour, if there is one"),
           ("quarter_to", "the word for 'quarter to' before an hour, if there is one"),
           ("one_and_half", "the word for one and a half, if there is one"), ("two_and_half", "the word for two and a half, if there is one"),
           ("percent", "the word for percent")]

# ------------------------------------------------------------------------------------------------------------ forms
# (class, written form, meaning): designed, language-neutral forms; the meaning is what an answer must say
FORMS = [
    ("time", "9 am", {"h": 9, "m": 0, "ap": "am"}), ("time", "4 pm", {"h": 4, "m": 0, "ap": "pm"}),
    ("time", "11 am", {"h": 11, "m": 0, "ap": "am"}), ("time", "8 pm", {"h": 8, "m": 0, "ap": "pm"}),
    ("time", "9:30 am", {"h": 9, "m": 30, "ap": "am"}), ("time", "4:30 pm", {"h": 4, "m": 30, "ap": "pm"}),
    ("time", "7:15 pm", {"h": 7, "m": 15, "ap": "pm"}), ("time", "10:15 am", {"h": 10, "m": 15, "ap": "am"}),
    ("time", "10:45 am", {"h": 10, "m": 45, "ap": "am"}), ("time", "5:45 pm", {"h": 5, "m": 45, "ap": "pm"}),
    ("time", "6:05 pm", {"h": 6, "m": 5, "ap": "pm"}), ("time", "8:40 pm", {"h": 8, "m": 40, "ap": "pm"}),
    ("time", "2:20 pm", {"h": 2, "m": 20, "ap": "pm"}), ("time", "11:50 am", {"h": 11, "m": 50, "ap": "am"}),
    ("time", "1:30", {"h": 1, "m": 30}), ("time", "2:30", {"h": 2, "m": 30}), ("time", "3:30", {"h": 3, "m": 30}),
    ("time", "6:30", {"h": 6, "m": 30}), ("time", "7:00", {"h": 7, "m": 0}), ("time", "18:20", {"h": 18, "m": 20}),
    ("time", "21:00", {"h": 21, "m": 0}), ("time", "12:10 pm", {"h": 12, "m": 10, "ap": "pm"}),
    ("time", "5:25", {"h": 5, "m": 25}), ("time", "4:15", {"h": 4, "m": 15}), ("time", "8:45", {"h": 8, "m": 45}),
    ("date", "15 Nov", {"d": 15, "mo": 11}), ("date", "2nd March", {"d": 2, "mo": 3}), ("date", "21 Oct", {"d": 21, "mo": 10}),
    ("date", "31 Dec", {"d": 31, "mo": 12}), ("date", "5th June 2024", {"d": 5, "mo": 6, "y": 2024}),
    ("date", "1 January 2026", {"d": 1, "mo": 1, "y": 2026}), ("date", "15/08/2025", {"d": 15, "mo": 8, "y": 2025}),
    ("date", "03/04/2026", {"d": 3, "mo": 4, "y": 2026}), ("date", "March 2026", {"mo": 3, "y": 2026}),
    ("date", "12 Sep", {"d": 12, "mo": 9}), ("date", "8th July", {"d": 8, "mo": 7}), ("date", "25 Dec 2025", {"d": 25, "mo": 12, "y": 2025}),
    ("year", "2025", {"y": 2025}), ("year", "1998", {"y": 1998}), ("year", "2010", {"y": 2010}), ("year", "1947", {"y": 1947}),
    ("amount", "₹500", {"v": 500, "cur": "INR"}), ("amount", "₹1,250", {"v": 1250, "cur": "INR"}),
    ("amount", "₹45,000", {"v": 45000, "cur": "INR"}), ("amount", "₹1,25,000", {"v": 125000, "cur": "INR"}),
    ("amount", "₹2.5 lakh", {"v": 2.5, "scale": "lakh", "cur": "INR"}), ("amount", "₹15 lakh", {"v": 15, "scale": "lakh", "cur": "INR"}),
    ("amount", "₹3 crore", {"v": 3, "scale": "crore", "cur": "INR"}), ("amount", "₹1.2 crore", {"v": 1.2, "scale": "crore", "cur": "INR"}),
    ("amount", "₹99.50", {"v": 99.5, "cur": "INR"}), ("amount", "₹750", {"v": 750, "cur": "INR"}),
    ("amount", "₹10,000", {"v": 10000, "cur": "INR"}), ("amount", "Rs. 300", {"v": 300, "cur": "INR"}),
    ("amount", "₹0.50", {"v": 0.5, "cur": "INR"}), ("amount", "$200", {"v": 200, "cur": "USD"}),
    ("amount", "€50", {"v": 50, "cur": "EUR"}), ("amount", "₹4,999", {"v": 4999, "cur": "INR"}),
    ("range", "10-12 Nov", {"lo": {"d": 10, "mo": 11}, "hi": {"d": 12, "mo": 11}}),
    ("range", "₹500-1000", {"lo": {"v": 500}, "hi": {"v": 1000}, "cur": "INR"}),
    ("range", "4-7 pm", {"lo": {"h": 4}, "hi": {"h": 7}, "ap": "pm"}),
    ("range", "5 to 10 days", {"lo": {"v": 5}, "hi": {"v": 10}, "unit": "day"}),
    ("range", "2-3 hours", {"lo": {"v": 2}, "hi": {"v": 3}, "unit": "hour"}),
    ("range", "₹2-3 lakh", {"lo": {"v": 2}, "hi": {"v": 3}, "scale": "lakh", "cur": "INR"}),
    ("range", "9 am to 5 pm", {"lo": {"h": 9, "ap": "am"}, "hi": {"h": 5, "ap": "pm"}}),
    ("range", "10-15%", {"lo": {"v": 10}, "hi": {"v": 15}, "unit": "percent"}),
    ("percent", "7.5%", {"v": 7.5, "unit": "percent"}), ("percent", "12%", {"v": 12, "unit": "percent"}),
    ("percent", "50%", {"v": 50, "unit": "percent"}),
    ("measure", "5 km", {"v": 5, "unit": "km"}), ("measure", "2.5 kg", {"v": 2.5, "unit": "kg"}),
    ("measure", "45 minutes", {"v": 45, "unit": "minute"}), ("measure", "3 litres", {"v": 3, "unit": "l"}),
    ("measure", "500 g", {"v": 500, "unit": "g"}), ("measure", "2 hours", {"v": 2, "unit": "hour"}),
    ("ordinal", "3rd floor", {"n": 3}), ("ordinal", "21st birthday", {"n": 21}), ("ordinal", "1st prize", {"n": 1}),
    ("code", "PIN 742625", {"s": "742625"}), ("code", "OTP 5512", {"s": "5512"}),
    ("code", "98765 43210", {"s": "9876543210"}), ("code", "PNR 4521093", {"s": "4521093"}),
]
DESC = {"time": "a clock time", "date": "a date", "year": "a year", "amount": "an amount of money",
        "range": "a range (two values with a dash or 'to' between them)", "percent": "a percentage",
        "measure": "a measurement", "ordinal": "an ordinal before a noun", "code": "a code or phone number, said digit by digit",
        "duration": "a duration (how long something takes) in hours and minutes",
        "model": "a product, model or medicine name with a number in it"}


def head(lg: Lang) -> str:
    return f"You are helping build the speech front end of a {lg.pair_name} voice agent.\n"


def in_script(lg: Lang) -> str:
    return f"Write the whole reading in {lg.script} script, never digits"


def indian(n):
    """Indian digit grouping (2,00,00,000), the way the replies write lakhs and crores"""
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + groups + [tail])


def number_prompt(lg, n):
    return (head(lg) + f"How is the number {indian(n)} said aloud in {lg.name}, as a voice agent reading it out? "
            f"{in_script(lg)}. If several forms are common, give the most common as spoken and the others as "
            f"alternatives.\n{JSON_SPOKEN}")


def qty_prompt(lg, x):
    return (head(lg) + f"How is the quantity {x} (as in '{x} kilos') said aloud in {lg.name}, without the unit? "
            f"{in_script(lg)}. If several forms are common, give the most common as spoken and the others as "
            f"alternatives.\n{JSON_SPOKEN}")


def ordinal_prompt(lg, n):
    sfx = {1: "st", 2: "nd", 3: "rd"}.get(n % 10 if n % 100 not in (11, 12, 13) else 0, "th")
    return (head(lg) + f"How is the ordinal '{n}{sfx}' said in {lg.name} before a noun, as in 'the {n}{sfx} floor'? "
            f"Give only the ordinal word(s), not the noun. {in_script(lg)}.\n{JSON_SPOKEN}")


def word_prompt(lg, what):
    return (head(lg) + f"In {lg.name}, what is {what}, as an agent would say it aloud?\nWrite it in {lg.script} script. "
            f"If several are common, give the most common as the answer and the others as alternatives.\n{JSON_WORD}")


def written_prompt(lg, what):
    return (head(lg) + f"In {lg.pair_name} chat messages written in Latin letters (romanised {lg.name}), how is {what} "
            f"usually written? Give the most common spelling as the answer and the other common spellings as "
            f"alternatives (Latin letters only).\n{JSON_WORD}")


def form_prompt(lg, cls, surface):
    return (head(lg) + f"A reply in {lg.name} contains the written form \"{surface}\", which is {DESC[cls]}. How does the "
            f"agent say it aloud for a {lg.name} listener?\n{in_script(lg)}: {lg.name} words in {lg.name}, and any part "
            f"normally said in English (letters, symbols, a word kept in English) as those English words written in "
            f"{lg.script} script. Say every value the form shows. If several readings are common, give the most common "
            f"as spoken and the others as alternatives.\n{JSON_SPOKEN}")


def questions(lg: Lang):
    qs = []
    for n, role in numbers():
        qs.append({"fmt": "N", "family": role, "item": f"N{n}", "surface": str(n), "prompt": number_prompt(lg, n)})
    for x in QTY:
        qs.append({"fmt": "Q", "family": "qty", "item": f"Q{x}", "surface": x, "prompt": qty_prompt(lg, x)})
    for n in ORDINALS:
        qs.append({"fmt": "O", "family": "ordinal", "item": f"O{n}", "surface": str(n), "prompt": ordinal_prompt(lg, n)})
    for key, what in WORDS:
        qs.append({"fmt": "L", "family": key.split(".")[0], "item": key, "surface": key, "prompt": word_prompt(lg, what)})
    for key, what in WRITTEN:
        qs.append({"fmt": "W", "family": "written", "item": f"W.{key}", "surface": key, "prompt": written_prompt(lg, what)})
    for i, (cls, s, meaning) in enumerate(FORMS):
        qs.append({"fmt": "C", "family": cls, "item": f"C{i:03d}", "surface": s, "meaning": meaning, "prompt": form_prompt(lg, cls, s)})
    out = []
    for q in qs:
        base = dict(q, set=f"lg.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|{q['fmt']}|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|{q['fmt']}|{q['item']}|s", n=3, temperature=0.8))
    return out


# ------------------------------------------------------------------------------------------------------------ round 2
# each form asked so that a model mirroring the written form gives itself away: a date in both written orders (a language
# with a fixed order reads both the same), a clock time on the 24-hour clock (no "pm" to read out), ranges with "from"
# written out (how the language marks the start of a range, a separate word or an ending)
FORMS2 = [
    ("date", "15 Nov", {"d": 15, "mo": 11}, "a"), ("date", "Nov 15", {"d": 15, "mo": 11}, "b"),
    ("date", "2nd March", {"d": 2, "mo": 3}, "a"), ("date", "March 2nd", {"d": 2, "mo": 3}, "b"),
    ("date", "21 October 2025", {"d": 21, "mo": 10, "y": 2025}, "a"), ("date", "October 21, 2025", {"d": 21, "mo": 10, "y": 2025}, "b"),
    ("date", "8 July", {"d": 8, "mo": 7}, "a"), ("date", "July 8", {"d": 8, "mo": 7}, "b"),
    ("date", "31 Dec 2026", {"d": 31, "mo": 12, "y": 2026}, "a"), ("date", "Dec 31, 2026", {"d": 31, "mo": 12, "y": 2026}, "b"),
    ("date", "5 June", {"d": 5, "mo": 6}, "a"), ("date", "June 5", {"d": 5, "mo": 6}, "b"),
    ("time", "16:00", {"h": 16, "m": 0}, "h24"), ("time", "09:30", {"h": 9, "m": 30}, "h24"),
    ("time", "20:15", {"h": 20, "m": 15}, "h24"), ("time", "13:45", {"h": 13, "m": 45}, "h24"),
    ("time", "07:00", {"h": 7, "m": 0}, "h24"), ("time", "18:30", {"h": 18, "m": 30}, "h24"),
    ("time", "11:15", {"h": 11, "m": 15}, "h24"), ("time", "22:10", {"h": 22, "m": 10}, "h24"),
    ("range", "from 5 to 7 days", {"lo": {"v": 5}, "hi": {"v": 7}, "unit": "day"}, "from"),
    ("range", "from 10 to 12 November", {"lo": {"d": 10, "mo": 11}, "hi": {"d": 12, "mo": 11}}, "from"),
    ("range", "from ₹500 to ₹800", {"lo": {"v": 500}, "hi": {"v": 800}, "cur": "INR"}, "from"),
    ("range", "from 4 pm to 7 pm", {"lo": {"h": 4, "ap": "pm"}, "hi": {"h": 7, "ap": "pm"}}, "from"),
    ("range", "from 3 to 4 hours", {"lo": {"v": 3}, "hi": {"v": 4}, "unit": "hour"}, "from"),
    ("range", "from 20 to 25 people", {"lo": {"v": 20}, "hi": {"v": 25}}, "from"),
]
STRUCT = [("date_order", ("When a date such as '15 November' is said aloud in {name}, which is said first: the day or the "
                         "month? Answer with one JSON object only: {{\"answer\": \"day\" or \"month\"}}"))]
BIG = sorted({n for n, _ in numbers() if n >= 10 ** 5})


def scale_hint(n):
    for name, size in (("crore", 10 ** 7), ("lakh", 10 ** 5)):
        if n >= size:
            if n % (size // 100):                       # not a whole number of hundredths of the scale: no hint
                return None
            q = n / size
            return f"{int(q) if q == int(q) else q} {name}"
    return None


# round 3 (29 Nov), designed after round 2's reading: 24-hour times asked the everyday 12-hour way, with the part of the
# day where one is used. The writing shows no part of the day, so which part goes with an hour and where it is put
# cannot be copied from it. Dates written with ordinals and alone ('22nd', 'the 3rd'): how the day is said before or
# without a month.
FORMS3 = [("time", f"{h:02d}:{m:02d}", {"h": h, "m": m}, "part") for h, m in
          ((0, 30), (2, 0), (4, 0), (5, 30), (6, 0), (7, 15), (8, 0), (10, 30), (11, 0), (12, 0), (12, 30), (13, 0),
           (14, 15), (15, 0), (16, 30), (17, 0), (18, 0), (19, 0), (19, 45), (20, 0), (21, 0), (21, 30), (22, 0), (23, 0))] + [
    ("date", "15th November", {"d": 15, "mo": 11}, "a"), ("date", "November 15th", {"d": 15, "mo": 11}, "b"),
    ("date", "1st January", {"d": 1, "mo": 1}, "a"), ("date", "January 1st", {"d": 1, "mo": 1}, "b"),
    ("date", "28th Feb 2026", {"d": 28, "mo": 2, "y": 2026}, "a"), ("date", "Feb 28th, 2026", {"d": 28, "mo": 2, "y": 2026}, "b"),
    ("date", "the 9th of May", {"d": 9, "mo": 5}, "a"), ("date", "22nd", {"d": 22}, "day"), ("date", "the 3rd", {"d": 3}, "day"),
    ("date", "12th", {"d": 12}, "day")]
PART_NUDGE = (" Say it the everyday 12-hour way, with the {name} word for the part of the day (morning, afternoon, "
              "evening, night) where {name} speakers use one.")


# round 4 (29 Nov), designed after rounds 2-3: classes round 1 asked once or twice. Decimal amounts (round 1: ₹99.50
# only), amounts under a rupee, decimal scaled amounts (₹2.5 lakh and ₹1.2 crore only: the models split between keeping
# the scale and saying the whole number), plain clock times with odd minutes and 24-hour ones. Values are seeded, by
# structure (two decimals, one or two scale digits, minutes not 0/15/30/45), never from an eval set.
def _forms4(seed=4):
    import random
    r = random.Random(seed)
    out = []
    for v in sorted({round(r.randint(2, 9999) + r.choice([5, 10, 20, 25, 40, 75, 80, 95]) / 100, 2) for _ in range(6)}):
        out.append(("amount", f"₹{v:,.2f}", {"v": v, "cur": "INR"}, "decimal"))
    for v in (0.75, 0.2):
        out.append(("amount", f"₹{v:.2f}", {"v": v, "cur": "INR"}, "paise"))
    for v, sc in ((3.5, "lakh"), (1.25, "crore"), (4.8, "lakh"), (12.5, "lakh"), (2.75, "crore"), (6.2, "lakh"),
                  (7.5, "crore"), (1.4, "lakh")):
        out.append(("amount", f"₹{v:g} {sc}", {"v": v, "scale": sc, "cur": "INR"}, "scaled"))
    hs = r.sample(range(1, 13), 6)
    for h in hs:
        m = r.choice([5, 10, 20, 25, 35, 40, 50, 55])
        out.append(("time", f"{h}:{m:02d}", {"h": h, "m": m}, "plain"))
    for _ in range(3):
        h, m = r.randint(13, 23), r.choice([5, 10, 20, 25, 35, 40, 50, 55])
        out.append(("time", f"{h}:{m:02d}", {"h": h, "m": m}, "h24"))
    return out


FORMS4 = _forms4()


def questions4(lg: Lang):
    out = []
    for i, (cls, s, meaning, tag) in enumerate(FORMS4):
        q = {"fmt": "C4", "family": cls, "item": f"C4{i:03d}", "surface": s, "meaning": meaning, "written": tag,
                 "prompt": form_prompt(lg, cls, s)}
        base = dict(q, set=f"lg4.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|C4|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|C4|{q['item']}|s", n=3, temperature=0.8))
    return out


# round 5 (29 Nov): round 4 showed decimal scaled amounts said two ways, and only two of its forms had two written
# decimals (₹1.25 crore, ₹2.75 crore). Two written decimals may be said otherwise than one (the whole number), so these
# are asked apart: seeded, by ending (a written trailing zero, a quarter, any other two digits).
def _forms5(seed=5):
    import random
    r = random.Random(seed)
    out = []
    for kind in ("zero", "zero", "zero", "quarter", "quarter", "other", "other", "other", "other"):
        a = r.randint(1, 19)
        b = {"zero": r.choice([10, 20, 30, 40, 60, 70, 80, 90]), "quarter": r.choice([25, 75]),
             "other": r.choice([5, 15, 35, 45, 55, 65, 85, 95, 12, 38])}[kind]
        sc = r.choice(["lakh", "lakh", "crore"])
        out.append(("amount", f"₹{a}.{b:02d} {sc}", {"v": round(a + b / 100, 2), "scale": sc, "cur": "INR"}, "scaled2"))
    return out


FORMS5 = _forms5()


def questions5(lg: Lang):
    out = []
    for i, (cls, s, meaning, tag) in enumerate(FORMS5):
        q = {"fmt": "C5", "family": cls, "item": f"C5{i:03d}", "surface": s, "meaning": meaning, "written": tag,
                 "prompt": form_prompt(lg, cls, s)}
        base = dict(q, set=f"lg5.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|C5|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|C5|{q['item']}|s", n=3, temperature=0.8))
    return out


# round 6 (29 Nov): '+' was asked out of context ('the word for plus') and Tamil answered with the arithmetic word;
# in a phone number it starts the country code. Phone numbers with a country code, said digit by digit.
FORMS6 = [("code", s, {"s": s}, "phone") for s in ("+91 98450 12763", "+91-7012345698", "+44 20 7946 0958",
                                                   "+1 415 555 0132")]


def questions6(lg: Lang):
    out = []
    for i, (cls, s, meaning, tag) in enumerate(FORMS6):
        q = {"fmt": "C6", "family": cls, "item": f"C6{i:03d}", "surface": s, "meaning": meaning, "written": tag,
                 "prompt": form_prompt(lg, cls, s)}
        base = dict(q, set=f"lg6.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|C6|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|C6|{q['item']}|s", n=3, temperature=0.8))
    return out


# round 8 (29 Nov): round 3's lone days ('22nd', 'the 3rd', '12th') were answered with English ordinals written in the
# script (ట్వెల్ఫ్త్), which the question allows; the native reading appeared only in samples. Lone days asked again, with
# the language's words asked for (as round 3 asked for the part of the day); which form (a cardinal with the date noun,
# an ordinal, a day form) is left to the answers. Days seeded.
def _forms8(seed=8):
    import random
    days = sorted(random.Random(seed).sample(range(1, 32), 8))
    suf = lambda d: "th" if 11 <= d % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d % 10, "th")
    return [("date", (f"the {d}{suf(d)}" if i % 3 == 2 else f"{d}{suf(d)}"), {"d": d}, "dayn") for i, d in enumerate(days)]


FORMS8 = _forms8()
DAY_NUDGE = (" Say it with {name} words, not English ones, the way a {name} speaker says a day of the month.")


def questions8(lg: Lang):
    out = []
    for i, (cls, s, meaning, tag) in enumerate(FORMS8):
        prompt = form_prompt(lg, cls, s).replace("?\n", "?" + DAY_NUDGE.format(name=lg.name) + "\n", 1)
        q = {"fmt": "C8", "family": cls, "item": f"C8{i:03d}", "surface": s, "meaning": meaning, "written": tag, "prompt": prompt}
        base = dict(q, set=f"lg8.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|C8|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|C8|{q['item']}|s", n=3, temperature=0.8))
    return out


# round 9 (29 Nov): an ending the reply glues to a code (336491ஐ) was said glued to the last digit word (ஒன்றுஐ), a form
# the language never writes. Only where the language's real text glues endings to long digit strings (Tamil: ல, க்கு, ஐ,
# இன்; Hindi and Telugu: none), codes ending in each digit are asked with each such ending (langgen/joins.forms9).
def questions9(lg: Lang):
    from eval.experiments.questionnaire.langgen.joins import forms9
    out = []
    for i, (cls, s, meaning, tag) in enumerate(forms9(lg.code, lg)):
        q = {"fmt": "C9", "family": cls, "item": f"C9{i:03d}", "surface": s, "meaning": meaning, "written": tag,
                 "prompt": form_prompt(lg, cls, s)}
        base = dict(q, set=f"lg9.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|C9|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|C9|{q['item']}|s", n=3, temperature=0.8))
    return out


# round 10 (29 Nov): marks before a value (more than, less than, about, plus or minus) had no question; the generated
# languages dropped them (>₹50,000 said as ₹50,000). Two forms per mark, on amounts, percentages and measures.
FORMS10 = [
    ("amount", ">₹50,000", {"mark": "gt", "v": 50000, "inner": "amount"}, "gt"),
    ("percent", "> 90%", {"mark": "gt", "v": 90, "inner": "percent"}, "gt"),
    ("amount", "<₹1,000", {"mark": "lt", "v": 1000, "inner": "amount"}, "lt"),
    ("measure", "< 5 km", {"mark": "lt", "v": 5, "inner": "km"}, "lt"),
    ("amount", "~₹2,500", {"mark": "approx", "v": 2500, "inner": "amount"}, "approx"),
    ("measure", "~3 hours", {"mark": "approx", "v": 3, "inner": "hour"}, "approx"),
    ("percent", "±2%", {"mark": "plus_minus", "v": 2, "inner": "percent"}, "plus_minus"),
    ("measure", "±5 kg", {"mark": "plus_minus", "v": 5, "inner": "kg"}, "plus_minus"),
]


def questions10(lg: Lang):
    out = []
    for i, (cls, s, meaning, tag) in enumerate(FORMS10):
        q = {"fmt": "C10", "family": cls, "item": f"CA{i:03d}", "surface": s, "meaning": meaning, "written": tag,
                 "prompt": form_prompt(lg, cls, s)}
        base = dict(q, set=f"lg10.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|CA|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|CA|{q['item']}|s", n=3, temperature=0.8))
    return out


# round 12 (30 Nov). B: decisions the answers split on, asked again with new seeded forms, the same in every language
# and chosen by the margins of each language's own votes, never by a gold: scaled amounts with one and two written
# decimals, 24-hour times without and with the part-of-day nudge, dates with a year in both written orders, dates
# written with an ordinal. D: durations written like a clock (3:45 hrs), which no round asked. M: numbers in product,
# model and medicine names (the planner's ID.model since 29 Nov), which no round asked; common names, none from an
# eval set (checked when written).
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]


# surfaces that occur in an eval text (validation, test, dev-R, hand-written, hard): skipped so the forms stay
# disjoint from every eval set (found by checking the drawn forms, never used to choose a value)
SKIP12 = frozenset(['00:45', '03:30', '05:00', '06:00', '10:30', '11:00', '11:15', '11:30', '12th April', '13:00', '15th August', '16:00', '16:15', '16:30', '18th June', '19:30', '1st May', '20:45', '21:30', '23:50', '4:20 hours', '4th September', '6th April', '8:15 hrs', '8th March', '8th October'])


def _forms12(seed=12, skip=SKIP12):
    import random
    r = random.Random(seed)
    b, seen = [], set(skip)

    def draw(n, make):
        k = 0
        while k < n:
            f = make()
            if f[1] not in seen:
                seen.add(f[1])
                b.append(f)
                k += 1

    def scaled():
        a, d, sc = r.randint(1, 19), r.randint(1, 9), r.choice(["lakh", "lakh", "crore"])
        return ("amount", f"₹{a}.{d} {sc}", {"v": round(a + d / 10, 1), "scale": sc, "cur": "INR"}, "scaled")

    def scaled2():
        a, d, sc = r.randint(1, 19), r.choice([10, 15, 20, 30, 35, 40, 45, 60, 65, 75, 80, 95]), r.choice(["lakh", "crore"])
        return ("amount", f"₹{a}.{d:02d} {sc}", {"v": round(a + d / 100, 2), "scale": sc, "cur": "INR"}, "scaled2")

    def h24():
        h, m = r.randint(13, 23), r.choice([0, 10, 15, 20, 30, 40, 45, 50])
        return ("time", f"{h:02d}:{m:02d}", {"h": h, "m": m}, "h24")

    def part():
        h, m = r.randint(0, 23), r.choice([0, 15, 30, 45])
        return ("time", f"{h:02d}:{m:02d}", {"h": h, "m": m}, "part")

    def dated():
        d, mo, y = r.randint(1, 28), r.randint(1, 12), r.choice([2025, 2026, 2027])
        return d, mo, y

    def ordinal():
        d, mo = r.randint(1, 28), r.randint(1, 12)
        sfx = {1: "st", 2: "nd", 3: "rd"}.get(d % 10 if d % 100 not in (11, 12, 13) else 0, "th")
        return ("date", f"{d}{sfx} {MONTHS[mo - 1]}", {"d": d, "mo": mo}, "a")
    draw(8, scaled)
    draw(6, scaled2)
    draw(8, h24)
    draw(8, part)
    k = 0
    while k < 3:                                            # both written orders of one date
        d, mo, y = dated()
        fa = ("date", f"{d} {MONTHS[mo - 1]} {y}", {"d": d, "mo": mo, "y": y}, "a")
        fb = ("date", f"{MONTHS[mo - 1][:3]} {d}, {y}", {"d": d, "mo": mo, "y": y}, "b")
        if fa[1] not in seen and fb[1] not in seen:
            seen.update((fa[1], fb[1]))
            b += [fa, fb]
            k += 1
    draw(4, ordinal)
    forms_b, b = b, []

    def dur():
        h, m = r.randint(1, 9), r.choice([10, 15, 20, 30, 40, 45, 50])
        unit = r.choice(["hrs", "hours"])
        return ("duration", f"{h}:{m:02d} {unit}", {"h": h, "m": m}, unit)
    draw(8, dur)
    return forms_b, b


FORMS12B, FORMS12D = _forms12()
# numbers in names: one to four digits, alone or after a letter, with and without a model word after
FORMS12M = [("model", s, {"n": n, "digits": len(n)}, tag) for s, n, tag in (
    ("Pixel 7", "7", "brand"), ("Galaxy S23", "23", "letter"), ("Moto G54", "54", "letter"), ("OnePlus 11R", "11", "suffix"),
    ("Vivo V29 Pro", "29", "word"), ("ThinkPad T14", "14", "letter"), ("Boeing 787", "787", "brand"),
    ("Airbus A350", "350", "letter"), ("Augmentin 625", "625", "medicine"), ("Crocin 500", "500", "medicine"),
    ("Nokia 1100", "1100", "brand"), ("Canon 1500D", "1500", "suffix"))]


def questions12(lg: Lang):
    out = []
    for prefix, forms in (("CB", FORMS12B), ("CD", FORMS12D), ("CM", FORMS12M)):
        for i, (cls, s, meaning, tag) in enumerate(forms):
            prompt = form_prompt(lg, cls, s)
            if tag == "part":
                prompt = prompt.replace("?\n", "?" + PART_NUDGE.format(name=lg.name) + "\n", 1)
            q = {"fmt": "C12", "family": cls, "item": f"{prefix}{i:03d}", "surface": s, "meaning": meaning, "written": tag, "prompt": prompt}
            base = dict(q, set=f"lg12.{lg.code}", pair=lg.pair, lang=lg.code)
            out.append(dict(base, key=f"lg.{lg.code}|C12|{q['item']}", n=1, temperature=0.0))
            out.append(dict(base, key=f"lg.{lg.code}|C12|{q['item']}|s", n=3, temperature=0.8))
    return out


# ------------------------------------------------------------------------------------------------------------ round 13
# (30 Nov, the first round after round 12; docs/plans/rules_decoupling.md section 5.2) the words the planner and the text code used to hold in Python: cue
# families, hour and minute words, function words, titles, letter names, symbol words, units. New formats:
#   KB  a batch of 10 to 15 English seed words in one prompt; answer {"items": {"<seed>": {"script": [...], "latin": [...]}}}
#   KL  a free-recall list; answer {"words": [...], "continuers": [...]}
#   LN  how one letter is named when a code is read aloud (the L answer shape)
# Seeds are general vocabulary written in langgen/seeds.py, never an eval, dev-R or training row. Every question is also asked
# as 3 samples at T = 0.8, like the earlier rounds.
JSON_KB = ('Answer with one JSON object only: {"items": {"<the English word exactly as written>": {"script": ["<main word>", "<other '
           'forms>"], "latin": ["<main spelling>", "<other spellings>"]}}}')
JSON_KL = 'Answer with one JSON object only: {"words": ["..."], "continuers": ["..."]}'


def kb_prompt(lg: Lang, fam, seeds):
    kind = {"word": "", "phrase": " A form may have a space in it where the language writes the word as two words.",
            "ending": " Give only the ending, written with a leading hyphen, not the word it is glued to."}[fam.kind]
    listing = "\n".join(f"{i + 1}. {w}" for i, w in enumerate(seeds))
    return (head(lg) + f"Replies mix {lg.name} and English. Below are English words about {fam.what}. For each, give the {lg.name} "
            f"word a {lg.name} reply uses for it: the most common form first, then other common forms (a plural, a form with a case "
            f"ending, a short form).{kind} {fam.note}\nGive them in {lg.script} script (\"script\") and the way {lg.name} chat written "
            f"in Latin letters spells them (\"latin\"). No digits. Leave a list empty where {lg.name} has no usual word for it "
            f"(the English word is used as it is).\nWords:\n{listing}\n{JSON_KB}")


def kl_prompt(lg: Lang, what):
    return (head(lg) + f"List the 60 most frequent {what} of {lg.name}, in {lg.script} script, one entry per word, most frequent first. "
            f"Words only, no digits. In \"continuers\" repeat those of them that never start a sentence (they always follow another "
            f"word).\n{JSON_KL}")


def letter_prompt(lg: Lang, ch):
    return (head(lg) + f"When a {lg.name} speaker reads a code aloud letter by letter (like \"{ch}12\" or \"AB{ch}\"), how is the "
            f"letter {ch} named? Write it in {lg.script} script, the way it is spoken.\n{JSON_WORD}")


def _pair(out, q, lg, tag, fmt, item):
    base = dict(q, set=f"{tag}.{lg.code}", pair=lg.pair, lang=lg.code)
    out.append(dict(base, key=f"lg.{lg.code}|{fmt}|{item}", n=1, temperature=0.0))
    out.append(dict(base, key=f"lg.{lg.code}|{fmt}|{item}|s", n=3, temperature=0.8))


def questions13(lg: Lang):
    from eval.experiments.questionnaire.langgen import seeds as SD
    out = []
    for fam in SD.FAMILIES:
        for k, seeds in enumerate(fam.batches()):
            _pair(out, {"fmt": "KB", "family": fam.key, "item": f"KB.{fam.key}.{k}", "surface": fam.key, "seeds": seeds,
                            "prompt": kb_prompt(lg, fam, seeds)}, lg, "lg13", "KB", f"KB.{fam.key}.{k}")
    sents = list(SD.DURATION_SENTENCES)
    _pair(out, {"fmt": "KB", "family": "duration", "item": "KB.duration_sent.0", "surface": "duration_sent", "seeds": sents,
                    "prompt": head(lg) + f"Write each English sentence below as a {lg.name} reply would (keep the clock-shaped number as it "
                    f"is). Then list the word or words of your sentence that say the wait, the time taken or the delay: in "
                    f"\"script\" as written in {lg.script} script, in \"latin\" as {lg.name} chat in Latin letters spells them. "
                    f"No digits in the lists.\nSentences:\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(sents)) + "\n" + JSON_KB},
          lg, "lg13", "KB", "KB.duration_sent.0")
    for cat, what in SD.FUNCTION_LISTS:
        _pair(out, {"fmt": "KL", "family": "function", "item": f"KL.{cat}", "surface": cat, "prompt": kl_prompt(lg, what)}, lg, "lg13", "KL", f"KL.{cat}")
    for ch in SD.LETTERS:
        _pair(out, {"fmt": "LN", "family": "letter", "item": f"LN.{ch}", "surface": ch, "prompt": letter_prompt(lg, ch)}, lg, "lg13", "LN", f"LN.{ch}")
    for k, short, _spoken in SD.TITLES:
        _pair(out, {"fmt": "L", "family": "title", "item": f"title.{k}", "surface": short,
                        "prompt": word_prompt(lg, f"the spoken form of the title \"{short}\" before a name (as in \"{short} Rao\"), as an agent would say it aloud")},
              lg, "lg13", "L", f"title.{k}")
        _pair(out, {"fmt": "L", "family": "title", "item": f"title.{k}.short", "surface": short,
                        "prompt": word_prompt(lg, f"the dotted short form of the title \"{short}\" as it is written in {lg.script} script (like \"{short}.\")")},
              lg, "lg13", "L", f"title.{k}.short")
    for k, sym, ex in SD.SYMBOLS:
        _pair(out, {"fmt": "L", "family": "symbol", "item": f"sym.{k}", "surface": sym,
                        "prompt": word_prompt(lg, f"the word an agent says for the symbol \"{sym}\" standing alone between words (as in \"{ex}\")")},
              lg, "lg13", "L", f"sym.{k}")
    for key, name in SD.UNITS11:
        _pair(out, {"fmt": "L", "family": "unit", "item": f"unit13.{key}", "surface": key,
                        "prompt": word_prompt(lg, f"the word for one {name} (as in 1 {name}), singular")}, lg, "lg13", "L", f"unit13.{key}")
        _pair(out, {"fmt": "L", "family": "unit", "item": f"unit13.{key}.pl", "surface": key,
                        "prompt": word_prompt(lg, f"the word for several {name}s (as in 5 {name}s), in the plural form where {lg.name} marks one "
                                               f"(the same word if it does not)")}, lg, "lg13", "L", f"unit13.{key}.pl")
    for code, name in SD.CURRENCIES11:
        _pair(out, {"fmt": "L", "family": "currency", "item": f"cur13.{code}", "surface": code,
                        "prompt": word_prompt(lg, f"the currency word \"{name}\" (as in 50 {name})")}, lg, "lg13", "L", f"cur13.{code}")
    for k in range(0, len(SD.ABBREVIATIONS), 10):
        seeds = SD.ABBREVIATIONS[k:k + 10]
        listing = "\n".join(f"{i + 1}. {w}" for i, w in enumerate(seeds))
        _pair(out, {"fmt": "W", "family": "abbr", "item": f"W.abbr.{k // 10}", "surface": "abbr", "seeds": seeds,
                        "prompt": head(lg) + f"In {lg.pair_name} chat messages written in Latin letters (romanised {lg.name}), people shorten "
                        f"everyday words. For each meaning below, give the full {lg.name} word in {lg.script} script (\"script\") and the "
                        f"short spellings people type for it in Latin letters (\"latin\": skipped vowels, a few letters, a number-free "
                        f"short form). Leave \"latin\" empty when people do not shorten it. No digits.\nMeanings:\n{listing}\n{JSON_KB}"},
              lg, "lg13", "W", f"W.abbr.{k // 10}")
    for i, (cls, surface, meaning, tag) in enumerate(SD.CODE_FORMS):
        _pair(out, {"fmt": "C", "family": cls, "item": f"CK{i:03d}", "surface": surface, "meaning": meaning, "written": tag,
                        "prompt": form_prompt(lg, cls, surface)}, lg, "lg13", "CK", f"CK{i:03d}")
    return out
    return out


def questions3(lg: Lang):
    qs = []
    for i, (cls, s, meaning, tag) in enumerate(FORMS3):
        prompt = form_prompt(lg, cls, s)
        if tag == "part":
            prompt = prompt.replace("?\n", "?" + PART_NUDGE.format(name=lg.name) + "\n", 1)
        qs.append({"fmt": "C3", "family": cls, "item": f"C3{i:03d}", "surface": s, "meaning": meaning, "written": tag, "prompt": prompt})
    out = []
    for q in qs:
        base = dict(q, set=f"lg3.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|{q['fmt']}|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|{q['fmt']}|{q['item']}|s", n=3, temperature=0.8))
    return out


def questions2(lg: Lang):
    qs = []
    for i, (cls, s, meaning, tag) in enumerate(FORMS2):
        qs.append({"fmt": "C2", "family": cls, "item": f"C2{i:03d}", "surface": s, "meaning": meaning, "written": tag,
                       "prompt": form_prompt(lg, cls, s)})
    for key, q in STRUCT:
        qs.append({"fmt": "S", "family": "struct", "item": f"S.{key}", "surface": key,
                       "prompt": head(lg) + q.format(name=lg.name)})
    for n in BIG:
        hint = scale_hint(n)
        what = f"{indian(n)}" + (f" ({hint})" if hint else "")
        qs.append({"fmt": "NI", "family": "number", "item": f"NI{n}", "surface": str(n),
                       "prompt": head(lg) + f"How is the number {what} said aloud in {lg.name}, as a voice agent reading it "
                                         f"out? {in_script(lg)}. If several forms are common, give the most common as "
                                         f"spoken and the others as alternatives.\n{JSON_SPOKEN}"})
    out = []
    for q in qs:
        base = dict(q, set=f"lg2.{lg.code}", pair=lg.pair, lang=lg.code)
        out.append(dict(base, key=f"lg.{lg.code}|{q['fmt']}|{q['item']}", n=1, temperature=0.0))
        out.append(dict(base, key=f"lg.{lg.code}|{q['fmt']}|{q['item']}|s", n=3, temperature=0.8))
    return out


def path(code: str) -> Path:
    return INPUTS / f"lg_{code}.jsonl"


def records():
    """every written question file (inputs/lg_<code>.jsonl), for job.py / openrouter_gen.py"""
    out = []
    for p in sorted(INPUTS.glob("lg_*.jsonl")):
        with open(p, encoding="utf-8") as _fh:
            out += [json.loads(l) for l in _fh if l.strip()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", required=True)
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    for code in a.langs.split(","):
        if a.round == 1:
            qs, out = questions(LANGS[code]), path(code)
        elif a.round == 2:
            qs, out = questions2(LANGS[code]), INPUTS / f"lg_r2_{code}.jsonl"
        elif a.round == 3:
            qs, out = questions3(LANGS[code]), INPUTS / f"lg_r3_{code}.jsonl"
        elif a.round == 4:
            qs, out = questions4(LANGS[code]), INPUTS / f"lg_r4_{code}.jsonl"
        elif a.round == 5:
            qs, out = questions5(LANGS[code]), INPUTS / f"lg_r5_{code}.jsonl"
        elif a.round == 6:
            qs, out = questions6(LANGS[code]), INPUTS / f"lg_r6_{code}.jsonl"
        elif a.round == 8:
            qs, out = questions8(LANGS[code]), INPUTS / f"lg_r8_{code}.jsonl"
        elif a.round == 9:
            qs, out = questions9(LANGS[code]), INPUTS / f"lg_r9_{code}.jsonl"
        elif a.round == 13:
            qs, out = questions13(LANGS[code]), INPUTS / f"lg_r13_{code}.jsonl"
        elif a.round == 12:
            qs, out = questions12(LANGS[code]), INPUTS / f"lg_r12_{code}.jsonl"
        else:
            qs, out = questions10(LANGS[code]), INPUTS / f"lg_r10_{code}.jsonl"
        out.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
        print(code, len(qs), dict(collections.Counter(q["fmt"] for q in qs if q["n"] == 1)), "->", out)


if __name__ == "__main__":
    main()
