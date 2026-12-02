"""Telugu round 6: the classes beyond times and amounts (dates, years, ranges, phone numbers, codes, e-mail / UPI).

    python -m eval.experiments.questionnaire.telugu_classes build     # writes inputs/telugu_round6.jsonl (+ held-out)

Sources. The written forms come from the study's labelled reply data (`eval/data/clean`, `eval/data/handwritten`: Hindi- and
Tamil-English replies, the only labelled replies here). Only forms that carry no Hindi or Tamil (no Indic script, no
romanised Hindi / Tamil cue word) are used: they are what a Telugu-English reply writes too. Per class the distinct forms
are ranked by frequency and alternated into an asked half and a held-out half (as round 3); the held-out half is never
asked and is the scoring set.

Questions (greedy + 3 samples at T = 0.8, as every round):
    L   lexical: month and weekday names, million / billion / trillion, foreign currency words
    C   class instances: "the written form X, which is a <date / year / range / phone number / code / e-mail>, how does the
        agent say it aloud for a Telugu listener?" The reading is asked in Telugu script, English parts (letters, a word
        kept in English) written in Telugu script, so the answers show whether digits and letters are said in Telugu or
        in English
    G   gaps round 5 left: paise, minutes below ten, foreign amounts, million / billion amounts
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from decimal import Decimal
from pathlib import Path

from eval.experiments.questionnaire import prompts as P

ROOT = Path(__file__).resolve().parents[3]
INPUTS = Path(__file__).with_name("inputs")
ROUND6 = INPUTS / "telugu_round6.jsonl"
HELD6 = INPUTS / "telugu_round6_heldout.jsonl"
PAIR, LANG = "te-en", "te"
DATA = [ROOT / "eval" / "data" / "clean" / "final.jsonl", ROOT / "eval" / "data" / "handwritten" / "final.jsonl"]
ASK = {"date": 40, "year": 12, "range": 30, "phone": 16, "id": 24, "email": 12}
DESC = {"date": "a date", "year": "a year", "range": "a range (two values with a dash or 'to' between them)",
        "phone": "a phone number", "id": "a code or identifier (an account, vehicle, booking, PIN or reference number)",
        "email": "an e-mail address or UPI handle", "amount": "an amount of money", "time": "a clock time"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
LEXICAL = ([("month", f"{i + 1}", f"the name of the month {m}") for i, m in enumerate(MONTHS)]
           + [("weekday", d.lower(), f"the name of the day {d}") for d in WEEKDAYS]
           + [("scale", w, f"the number word '{w}' (as in 2 {w})") for w in ("million", "billion", "trillion")]
           + [("currency", c, f"the currency word '{w}' (as in {ex})") for c, w, ex in
              (("USD", "dollars", "50 dollars"), ("USD_minor", "cents", "20 cents"), ("EUR", "euros", "50 euros"),
               ("GBP", "pounds", "50 pounds"), ("GBP_minor", "pence", "20 pence"), ("JPY", "yen", "500 yen"),
               ("AED", "dirhams", "50 dirhams"))])
GAPS = [("amount", s) for s in ("₹99.50", "₹12.75", "₹1,250.25", "₹0.50", "₹5.05", "$120", "$1.5 million", "€50",
                                "£20.50", "$2,500", "₹1.5 million", "₹2 billion")] \
    + [("time", s) for s in ("10:05", "7:08", "11:05 am", "2:01 pm", "9:09 pm", "6:03")]


def hindi_tamil_latin_words():
    """Latin-script cue words of the Hindi and Tamil rules (baje, rupaye, mani ...): a form with one is not neutral."""
    words = set()
    for lang in ("hi", "ta"):
        for f in (ROOT / "frontend" / "common" / "reading" / "rules" / lang).glob("*.star"):
            for lst in re.findall(r'cue\("[a-z_]+", (\[[^\]]*\])', f.read_text(encoding="utf-8")):
                try:
                    words |= {w.lower() for w in json.loads(lst) if w.isascii() and w.isalpha()}
                except json.JSONDecodeError:
                    pass
    return words | {"se", "tak", "ko", "ka", "ki", "ke", "mein", "muthal", "varai", "baje", "rupe"}


def neutral(surface, stop):
    if not all(c.isascii() or c in "₹€£$" for c in surface):
        return False
    return not any(w.lower() in stop for w in re.findall(r"[A-Za-z]+", surface))


def class_of(fact):
    c, v = fact["cls"], fact.get("value") or {}
    if c == "DATETIME":
        return {"date": "date", "year": "year"}.get(v.get("kind"))
    return {"RANGE": "range", "PHONE": "phone", "ID": "id", "EMAIL": "email"}.get(c)


def forms():
    """class -> [(surface, count)] most frequent first, neutral forms only."""
    stop = hindi_tamil_latin_words()
    c = collections.defaultdict(collections.Counter)
    for path in DATA:
        with open(path, encoding="utf-8") as _fh:
            for line in _fh:
                if not line.strip():
                    continue
                for f in json.loads(line)["facts"]:
                    k = class_of(f)
                    if k and neutral(f["surface"], stop):
                        c[k][f["surface"].strip()] += 1
    return {k: v.most_common() for k, v in c.items()}


JSON_SPOKEN = 'Answer with one JSON object only: {"spoken": "<the words>", "alternatives": ["..."]}'
JSON_WORD = 'Answer with one JSON object only: {"answer": "<word or words>", "alternatives": ["..."]}'


def instance_prompt(cls, surface):
    return (f"You are helping build the speech front end of a {P.PAIR_NAME[PAIR]} voice agent.\n"
            f"A reply contains the written form \"{surface}\", which is {DESC[cls]}. How does the agent say it aloud for a "
            "Telugu listener?\nWrite the whole reading in Telugu script: Telugu words in Telugu, and any part normally "
            "said in English (letters, symbols, a word kept in English) as those English words written in Telugu script. "
            "Do not write digits. If several readings are common, give the most common as spoken and the others as "
            f"alternatives.\n{JSON_SPOKEN}")


def lexical_prompt(what):
    return (f"You are helping build the speech front end of a {P.PAIR_NAME[PAIR]} voice agent.\n"
            f"In Telugu, what is {what}, as an agent would say it aloud?\nWrite it in Telugu script. If several are "
            f"common, give the most common as the answer and the others as alternatives.\n{JSON_WORD}")


def build(a):
    qs, held = [], []
    for kind, key, what in LEXICAL:
        qs.append({"fmt": "L", "family": kind, "item": f"te6.L.{kind}.{key}", "surface": key, "prompt": lexical_prompt(what)})
    by = forms()
    for cls, n in ASK.items():
        fs = by.get(cls, [])
        asked = [f for i, f in enumerate(fs) if i % 2 == 0][:n]
        rest = [f for i, f in enumerate(fs) if i % 2 == 1]       # the other half only; the asked half's rest is dev
        for i, (s, _cnt) in enumerate(asked):
            qs.append({"fmt": "C", "family": cls, "item": f"te6.C.{cls}.{i:03d}", "surface": s, "prompt": instance_prompt(cls, s)})
        held += [{"family": cls, "surface": s, "count": cnt} for s, cnt in rest]
    for i, (fam, s) in enumerate(GAPS):
        qs.append({"fmt": "G", "family": fam, "item": f"te6.G.{fam}.{i:03d}", "surface": s, "prompt": instance_prompt(fam, s)})
    ROUND6.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    HELD6.write_text("".join(json.dumps(h, ensure_ascii=False, sort_keys=True) + "\n" for h in held), encoding="utf-8")
    print(f"questions {len(qs)}: {dict(collections.Counter(q['fmt'] for q in qs))}; per class "
          f"{dict(collections.Counter(q['family'] for q in qs if q['fmt'] == 'C'))}; held out {len(held)} "
          f"{dict(collections.Counter(h['family'] for h in held))}")
    for cls in ASK:
        print(f"   {cls}: e.g. {[q['surface'] for q in qs if q['fmt'] == 'C' and q['family'] == cls][:8]}")


# ------------------------------------------------------------------------------------------------------------ round 7
ROUND7 = INPUTS / "telugu_round7.jsonl"
PROBES7 = [("percent", s) for s in ("25%", "12.5%", "100%", "0.5%", "50%", "7.25%")] \
    + [("amount", s) for s in ("₹45.50", "₹250.75", "₹9.99", "₹1,099.50", "$50", "$1,200", "€200", "£75", "$3.99")] \
    + [("date", s) for s in ("Nov 2026", "March 2025", "Jan 2027", "10-14 Dec", "4 to 9 Sep")] \
    + [("range", s) for s in ("2023-24", "2019-20", "2021-22", "10-15%", "5 to 10 kg", "2-3 hours")]
DESC.update({"percent": "a percentage"})


def unit_rows():
    """Distinct units of the unit tables (by English plural), Latin-written only: (table, written forms, en plural)."""
    from frontend.common.reading import tables
    out = collections.OrderedDict()
    for table in ("units", "unit_words"):
        for r in tables.rows(table):
            if re.search(r"[\u0B80-\u0BFF\u0900-\u097F\u0C00-\u0C7F]", r["written"]):   # Tamil / Hindi / Telugu rows
                continue
            out.setdefault((table, r["en_plural"] or r["en_singular"]), []).append(r["written"])
    return out


def build7(a):
    """Round 7: unit words, the residual of the current rules on round 6's asked half (never the held-out half), and
    designed probes for the shapes the reply data has too few of (percent, paise, foreign, month-year, day ranges)."""
    from eval.experiments.questionnaire import te_render as R
    qs = []
    for (table, plural), written in unit_rows().items():
        qs.append({"fmt": "L", "family": "unit", "item": f"te7.L.unit.{table}.{written[0]}", "surface": written[0],
                       "prompt": lexical_prompt(f"the unit '{plural}' as said after a number (as in 5 {written[0]})")})
    with open(ROUND6, encoding="utf-8") as _fh:
        asked = {q["surface"] for q in map(json.loads, _fh)}
    by = forms()
    n_res = collections.Counter()
    for cls, fs in by.items():
        half = [f for i, f in enumerate(fs) if i % 2 == 0 and f[0] not in asked]
        for s, _cnt in half:
            if n_res[cls] >= a.per_class:
                break
            labels = [f"{'B' if i == 0 else 'I'}-{TAG[cls]}.te" for i in range(len(s.split()))]
            t = {}
            try:
                out = R.render(s, labels, "te-en", trace=t)
            except Exception:  # noqa: BLE001 - broad catch kept as in the run
                out = "ERROR"
            ids = [i for x in t.get("rendered", []) for i in (x.get("rules") or [])]
            te = any(re.match(r"te\.(?:[A-Z]+\.)?[a-z_]+#\d+$", i) for i in ids) and not any(i.startswith("en.") for i in ids)
            v = value_ok(cls, s, out) if out != "ERROR" else False
            residual = out == "ERROR" or (cls not in ("phone", "id", "email") and (not te or v is False or
                                                                                  te_share(out) < 0.8))
            if residual:
                n_res[cls] += 1
                qs.append({"fmt": "C", "family": cls, "item": f"te7.C.{cls}.{n_res[cls]:03d}", "surface": s,
                               "prompt": instance_prompt(cls, s)})
    for i, (fam, s) in enumerate(PROBES7):
        qs.append({"fmt": "G", "family": fam, "item": f"te7.G.{fam}.{i:03d}", "surface": s, "prompt": instance_prompt(fam, s)})
    ROUND7.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    print(f"round 7 questions {len(qs)}: {dict(collections.Counter(q['fmt'] for q in qs))}; residual per class {dict(n_res)}")
    for cls in n_res:
        print(f"   {cls}: {[q['surface'] for q in qs if q['fmt'] == 'C' and q['family'] == cls][:12]}")


# ------------------------------------------------------------------------------------------------------------ round 10
ROUND10 = INPUTS / "telugu_round10.jsonl"
HELD10 = INPUTS / "telugu_round10_heldout.jsonl"
ORD_EN = {1: "1st", 2: "2nd", 3: "3rd", 21: "21st", 22: "22nd", 23: "23rd", 31: "31st"}
DESC.update({"ordinal": "an ordinal number", "fraction": "a fraction", "per_unit": "a price per unit",
             "decade": "a decade", "score": "a score", "temperature": "a temperature", "weekday": "a day of the week"})
# asked instance forms (rule building) and held-out designed forms (never asked; scoring), class by class
ASK10 = {
    "ordinal": ["1st", "2nd", "3rd", "4th", "11th", "21st", "1st place", "2nd floor", "3rd class", "5th standard"],
    "fraction": ["1/2", "3/4", "1/3", "2/3", "1/4", "2 1/2", "1 1/2", "5/8", "1/2 kg", "3/4 cup"],
    "per_unit": ["₹50/kg", "₹200 per hour", "₹1,500/month", "₹80 per litre", "₹500/day", "₹12 per km", "₹30,000 per month",
                 "₹2/min"],
    "amount": ["₹10.50", "₹99.90", "₹1.25", "₹0.75", "₹49.99", "₹2,499.50", "₹15.25", "₹7.50"],
    "decade": ["1990s", "80s", "2000s", "1970s"],
    "date": ["15-08-25", "01/01/26", "31.12.24", "5/6/23"],
    "phone": ["1800 200 0000", "99999 88888", "044-2200 3300", "1800-11-0000", "98400 00011"],
    "id": ["KA 05 MN 2345", "TS 09 EA 1234", "ABCDE1234F", "PNR 4521873690", "OTP 482910"],
    "email": ["rahul92@gmail.com", "user_2024@yahoo.in", "9876543210@ybl", "kiran.k@okaxis"],
    "score": ["3-2", "2-1", "1-0 win", "6-4, 6-3"],
    "temperature": ["37.5°C", "98.6°F", "25°C"],
    "weekday": ["Monday", "on Friday", "Sat-Sun"],
}
HELD10_FORMS = {
    "ordinal": ["7th", "13th", "22nd", "30th", "9th floor", "6th class", "2nd prize", "31st"],
    "fraction": ["3/8", "1 3/4", "2/5", "3 1/2", "1/4 litre", "2/3 cup"],
    "per_unit": ["₹60/kg", "₹350 per hour", "₹2,000/month", "₹95 per litre", "₹750/day", "₹18 per km"],
    "amount": ["₹19.75", "₹4.50", "₹149.99", "₹1,299.50", "₹0.25", "₹33.10"],
    "decade": ["1960s", "90s", "1980s"],
    "date": ["20-10-24", "15/03/27", "07.07.25"],
    "phone": ["1800 300 0000", "88888 77777", "080-2200 4400"],
    "id": ["AP 10 BC 5678", "PQRST6789K", "OTP 739215"],
    "email": ["priya88@gmail.com", "ravi_2023@outlook.com"],
    "score": ["4-1", "3-3", "7-5, 6-4"],
    "temperature": ["38.2°C", "100.4°F", "30°C"],
    "weekday": ["Tuesday", "on Saturday", "Mon-Wed"],
}
LEX10 = ([("ordinal", str(n), (f"the ordinal {ORD_EN.get(n, str(n) + 'th')} (as in the {ORD_EN.get(n, str(n) + 'th')} day or the "
           f"{ORD_EN.get(n, str(n) + 'th')} place)")) for n in list(range(1, 32)) + [40, 50, 60, 100]]
         + [("fraction", k, f"the fraction {w} (as in {ex})") for k, w, ex in
            (("1/2", "one half", "1/2 kg"), ("1/4", "one quarter", "1/4 kg"), ("3/4", "three quarters", "3/4 kg"),
             ("1/3", "one third", "1/3 of the amount"), ("2/3", "two thirds", "2/3 of the amount"))]
         + [("unit", "units.°c", "the unit 'degrees Celsius' as said after a number (as in 37°C)"),
            ("unit", "units.°f", "the unit 'degrees Fahrenheit' as said after a number (as in 98°F)"),
            ("unit", "units.°", "the unit 'degrees' as said after a number (as in 90°)"),
            ("word", "per", "the word 'per' in a price per unit (as in Rs 50 per kg)")])


def build10(a):
    qs = []
    for kind, key, what in LEX10:
        qs.append({"fmt": "L", "family": kind, "item": f"te10.L.{kind}.{key}", "surface": key, "prompt": lexical_prompt(what)})
    for cls, fs in ASK10.items():
        for i, s in enumerate(fs):
            qs.append({"fmt": "C", "family": cls, "item": f"te10.C.{cls}.{i:03d}", "surface": s, "prompt": instance_prompt(cls, s)})
    held = [{"family": c, "surface": s} for c, fs in HELD10_FORMS.items() for s in fs]
    assert not {q["surface"] for q in qs} & {h["surface"] for h in held}
    ROUND10.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    HELD10.write_text("".join(json.dumps(h, ensure_ascii=False, sort_keys=True) + "\n" for h in held), encoding="utf-8")
    print(f"round 10: {len(qs)} questions {dict(collections.Counter(q['fmt'] for q in qs))}; held-out designed forms {len(held)}")


# ------------------------------------------------------------------------------------------------------------ round 11
ROUND11 = INPUTS / "telugu_round11.jsonl"
HELD11 = INPUTS / "telugu_round11_heldout.jsonl"
DESC.update({"ussd": "a USSD code dialled on a phone"})
ASK11 = {
    "fraction": ["1/2 kg", "1/2 litre", "1/2 hour", "1/4 kg", "3/4 kg", "1/2 cup", "3/4 litre", "1/4 metre", "1 1/2 hours",
                 "2 1/2 kg", "3/7", "4/5", "7/10", "1/5", "5/6"],
    "per_unit": ["₹40/kg", "₹120 per kg", "₹60 per litre", "₹250/hour", "₹800 per day", "₹10,000/month", "₹25,000 per month",
                 "₹15 per km", "₹5/min", "₹1,200 per year"],
    "amount": ["₹1.50", "₹2.75", "₹5.25", "₹12.50", "₹20.25", "₹99.75", "₹150.50", "₹3.40", "₹8.80", "₹999.90"],
    "decade": ["1950s", "70s", "2010s", "60s", "1880s"],
    "date": ["12-05-24", "03/09/25", "25.12.23", "1/1/24", "30-06-26", "14.02.25"],
    "ussd": ["*99#", "*121#", "*123*1#", "#21#", "*#06#"],
    "email": ["anil.k@gmail.com", "sita_99@yahoo.co.in", "contact@abc123.com", "9123456789@paytm", "rahul.kumar@okicici"],
}
HELD11_FORMS = {
    "fraction": ["1/2 dozen", "3/4 hour", "1/4 cup", "2/5", "3 1/2 kg", "9/10"],
    "per_unit": ["₹70/kg", "₹45 per litre", "₹600 per day", "₹18,000/month", "₹3/min"],
    "amount": ["₹6.50", "₹11.25", "₹75.75", "₹299.50"],
    "decade": ["1940s", "50s", "2020s"],
    "date": ["09-11-24", "21/03/26", "18.08.25"],
    "ussd": ["*222#", "*141#", "*#21#"],
    "email": ["deepa.r@gmail.com", "kumar_77@outlook.com", "9988776655@ybl"],
}


def build11(a):
    qs = [{"fmt": "C", "family": cls, "item": f"te11.C.{cls}.{i:03d}", "surface": s, "prompt": instance_prompt(cls, s)}
          for cls, fs in ASK11.items() for i, s in enumerate(fs)]
    held = [{"family": c, "surface": s} for c, fs in HELD11_FORMS.items() for s in fs]
    asked_before = {q["surface"] for path in (ROUND6, ROUND7, ROUND10) for q in map(json.loads, open(path, encoding="utf-8"))}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    held_before = {json.loads(l)["surface"] for path in (HELD6, HELD10) for l in open(path, encoding="utf-8")}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    assert not {q["surface"] for q in qs} & {h["surface"] for h in held}
    assert not {q["surface"] for q in qs} & held_before, "a round-11 question is a held-out form"
    assert not {h["surface"] for h in held} & asked_before
    ROUND11.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    HELD11.write_text("".join(json.dumps(h, ensure_ascii=False, sort_keys=True) + "\n" for h in held), encoding="utf-8")
    print(f"round 11: {len(qs)} questions; held-out designed forms {len(held)}")


# ------------------------------------------------------------------------------------------------------------ round 12
ROUND12 = INPUTS / "telugu_round12.jsonl"
HELD12 = INPUTS / "telugu_round12_heldout.jsonl"
DESC.update({"military": "a time in 24-hour 'hours' form", "weekday_range": "a range of days of the week"})
LEX12 = ([("letter", c, f"the letter '{c}' as said when spelling out a code such as a vehicle number or PAN (as in {c}{c} 12)")
          for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
         + [("symbol", k, f"the symbol '{c}' as said when reading out {ex}") for k, c, ex in
            (("at", "@", "an e-mail address (name@gmail.com)"), ("dot", ".", "an e-mail or web address (gmail.com)"),
             ("slash", "/", "a web address (site.in/help)"), ("hyphen", "-", "a code (ABC-123)"),
             ("star", "*", "a USSD code (*123#)"), ("hash", "#", "a USSD code (*123#)"),
             ("underscore", "_", "an e-mail address (ravi_k@gmail.com)"))])
ASK12 = {
    "military": ["1500 hours", "0900 hrs", "2100 hrs", "1200 hours", "0630 hrs", "1745 hours"],
    "weekday_range": ["Mon-Thu", "Mon-Sat", "Tue-Thu", "Mon to Fri", "Monday to Friday"],
    "amount": ["₹100 crore", "100 crore", "₹100", "₹100 lakh", "100 కోట్లు", "₹1,00,000"],
}
HELD12_FORMS = {
    "military": ["1800 hours", "0700 hrs", "2230 hrs"],
    "weekday_range": ["Wed-Sun", "Tuesday to Saturday", "Thu-Sat"],
    "amount": ["₹100 thousand", "100 లక్షల రూపాయలు", "₹100 crores"],
    "id": ["MH 14 GH 2290", "XYZQP4455L", "DL 3C AB 7781"],
}


def build12(a):
    qs = [{"fmt": "L", "family": kind, "item": f"te12.L.{kind}.{key}", "surface": key, "prompt": lexical_prompt(what)}
          for kind, key, what in LEX12]
    qs += [{"fmt": "C", "family": cls, "item": f"te12.C.{cls}.{i:03d}", "surface": s, "prompt": instance_prompt(cls, s)}
           for cls, fs in ASK12.items() for i, s in enumerate(fs)]
    held = [{"family": c, "surface": s} for c, fs in HELD12_FORMS.items() for s in fs]
    asked_before = {q["surface"] for path in (ROUND6, ROUND7, ROUND10, ROUND11) for q in map(json.loads, open(path, encoding="utf-8"))}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    held_before = {json.loads(l)["surface"] for path in (HELD6, HELD10, HELD11) for l in open(path, encoding="utf-8")}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    c_qs = {q["surface"] for q in qs if q["fmt"] == "C"}
    assert not c_qs & {h["surface"] for h in held} and not c_qs & held_before, c_qs & held_before
    assert not {h["surface"] for h in held} & (asked_before | c_qs)
    ROUND12.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    HELD12.write_text("".join(json.dumps(h, ensure_ascii=False, sort_keys=True) + "\n" for h in held), encoding="utf-8")
    print(f"round 12: {len(qs)} questions {dict(collections.Counter(q['fmt'] for q in qs))}; held-out designed forms {len(held)}")


# ------------------------------------------------------------------------------------------------------------ round 14
ROUND14 = INPUTS / "telugu_round14.jsonl"
HELD14 = INPUTS / "telugu_round14_heldout.jsonl"
# the register row of the decision sheet, decided by the team (29 Nov): native Telugu for ordinals, scores, weekdays,
# decades and 24-hour times (not English words in Telugu script)
REGISTER = ("Say it in Telugu words: Telugu numbers and Telugu words for days, months and units, not English words "
            "written in Telugu script.")
ASK14 = {
    "military": ["1400 hours", "0800 hrs", "2200 hrs", "1600 hours", "0545 hrs", "1915 hours", "0000 hrs", "1330 hours"],
    "decade": ["1920s", "1950s", "2000s", "40s", "70s", "2010s"],
    "date": ["11-03-25", "28/02/26", "05.06.24", "17-09-23", "02/12/25", "30.01.26"],
    "weekday_range": ["Wed-Fri", "Monday to Saturday", "Thu-Sun"],
    "weekday": ["Friday", "on Wednesday", "every Sunday"],
}
HELD14_FORMS = {
    "military": ["1700 hours", "0600 hrs", "2045 hrs"],
    "decade": ["1930s", "1910s"],
    "date": ["22-04-25", "08/10/26"],
    "weekday": ["Thursday", "on Monday"],
}


def build14(a):
    qs = [{"fmt": "C", "family": cls, "item": f"te14.C.{cls}.{i:03d}", "surface": s, "prompt": instance_prompt(cls, s) + "\n" + REGISTER}
          for cls, fs in ASK14.items() for i, s in enumerate(fs)]
    held = [{"family": c, "surface": s} for c, fs in HELD14_FORMS.items() for s in fs]
    before = {q["surface"] for path in (ROUND6, ROUND7, ROUND10, ROUND11, ROUND12) for q in map(json.loads, open(path, encoding="utf-8"))}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    held_before = {json.loads(l)["surface"] for path in (HELD6, HELD10, HELD11, HELD12) for l in open(path, encoding="utf-8")}  # noqa: SIM115 - handle kept open or lazy (frozen study)
    c_qs = {q["surface"] for q in qs}
    assert not c_qs & held_before and not c_qs & {h["surface"] for h in held}, c_qs & held_before
    assert not {h["surface"] for h in held} & (before | c_qs)
    ROUND14.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    HELD14.write_text("".join(json.dumps(h, ensure_ascii=False, sort_keys=True) + "\n" for h in held), encoding="utf-8")
    print(f"round 14: {len(qs)} questions (native register); held-out designed forms {len(held)}")


# ------------------------------------------------------------------- round 8: an evaluation-only silver reference
ROUND8 = INPUTS / "telugu_round8_eval.jsonl"
DESC.update({"realtext": "a number with the words written after it, from a Telugu news sentence (it may be money, a "
                         "count, a time or a duration)"})
EXTRA_STOP = {"din", "dino", "ghanta", "ghante", "hafte", "mahine", "saal", "baje", "minute", "mins"} - {"minute", "mins"}
N8 = {"realtext_amount": 80, "realtext_time": 40, "date": 60, "year": 13, "range": 50, "phone": 15, "id": 15}


def scored_forms():
    """The held-out forms every score uses: real-text amounts (with a rupee word) and times (round 3's held-out half),
    and round 6's held-out half; romanised Hindi left in a 'neutral' form (din, ghante) is dropped."""
    from eval.experiments.questionnaire.telugu import ROUND3
    from eval.experiments.questionnaire.telugu_realtext import (
        common_prefix,
        currency_words,
    )
    out = collections.defaultdict(list)
    with open(ROUND3.with_name("telugu_heldout_forms.jsonl"), encoding="utf-8") as _fh:
        held3 = sorted((json.loads(l) for l in _fh),
                       key=lambda r: -r["count"])
    stem = common_prefix(currency_words(["sarvam", "gemma4_e4b", "qwen27b"], "outputs/questionnaire/answers"))
    for r in held3:
        if r["family"] == "time" or stem in r["surface"]:
            out["realtext_" + r["family"]].append(r["surface"])
    with open(HELD6, encoding="utf-8") as _fh:
        for h in map(json.loads, _fh):
            if not any(w.lower() in EXTRA_STOP for w in re.findall(r"[A-Za-z]+", h["surface"])):
                out[h["family"]].append(h["surface"])
    return out


def build8(a):
    """Evaluation only: the models read held-out forms (greedy); never used by any compiler (set te8)."""
    by = scored_forms()
    qs = []
    for cls, n in N8.items():
        for i, s in enumerate(by.get(cls, [])[:n]):
            desc = "realtext" if cls.startswith("realtext") else cls
            qs.append({"fmt": "E", "family": cls, "item": f"te8.E.{cls}.{i:03d}", "surface": s, "prompt": instance_prompt(desc, s)})
    ROUND8.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    print(f"round 8 (evaluation only) {len(qs)} questions: {dict(collections.Counter(q['family'] for q in qs))}")


ROUND13 = INPUTS / "telugu_round13_eval.jsonl"


def build13(a):
    """Evaluation only: the designed held-out forms of rounds 10-12, read once by each model (set te13); never read by a
    compiler. Item numbers alternate dev / test as in round 8."""
    qs = []
    for path in (HELD10, HELD11, HELD12):
        with open(path, encoding="utf-8") as _fh:
            for i, h in enumerate(map(json.loads, _fh)):
                qs.append({"fmt": "E", "family": h["family"], "item": f"te13.E.{h['family']}.{path.stem[-12:-8]}{i:03d}",
                               "surface": h["surface"], "prompt": instance_prompt(h["family"], h["surface"])})
    for k, q in enumerate(qs):                       # a running number decides the half
        q["item"] = f"te13.E.{q['family']}.{k:03d}"
    ROUND13.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    print(f"round 13 (evaluation only) {len(qs)} questions: {dict(collections.Counter(q['family'] for q in qs))}")


SILVER_TAG = {"realtext_amount": "MONEY", "realtext_time": "DATETIME", "date": "DATETIME", "year": "DATETIME",
              "range": "RANGE", "phone": "PHONE", "id": "ID"}


def token_accuracy(ours, ref):
    """1 - word error rate of our reading against the reference (Levenshtein over words), floored at 0."""
    a, b = ours.split(), ref.split()
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev, d[j] = d[j], cur
    return max(0.0, 1 - d[len(b)] / max(1, len(b)))


def silver(a):
    """Round 8, evaluation only: a held-out form's silver reading is the reading two of the three models give (greedy,
    Telugu script, no digits). Even items are for diagnosis (dev), odd items for the report (test)."""
    from eval.experiments.questionnaire import te_render as R
    with open(ROUND8 if a.round == "8" else ROUND13, encoding="utf-8") as _fh:
        qs = [json.loads(l) for l in _fh]
    prefix = "te8|" if a.round == "8" else "te13|"
    models = a.models.split(",")
    said = collections.defaultdict(dict)
    for m in models:
        with open(f"{a.run}/{m}/answers.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                x = json.loads(line)
                if x["key"].startswith(prefix):
                    o = P.parse(x["texts"][0]) or {}
                    sp = o.get("spoken")
                    if isinstance(sp, str) and sp.strip() and not re.search(r"\d", sp) and te_share(sp) >= 0.8:
                        said[x["key"].split("|")[2]][m] = norm(sp)
    rows, st = [], collections.defaultdict(collections.Counter)
    acc = collections.defaultdict(list)
    for q in qs:
        half = "dev" if int(q["item"].rsplit(".", 1)[1]) % 2 == 0 else "test"
        if a.half != "all" and half != a.half:
            continue
        cls = q["family"]
        rs = said.get(q["item"], {})
        top = collections.Counter(rs.values()).most_common(1)
        ref = top[0][0] if top and top[0][1] >= 2 else None
        s_ = q["surface"]
        labels = [f"{'B' if i == 0 else 'I'}-{({**TAG10, **SILVER_TAG})[cls]}.te" for i in range(len(s_.split()))]
        try:
            out = norm(R.render(s_, labels, "te-en"))
        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
            out = f"ERROR {type(e).__name__}"
        c = st[cls]
        c["n"] += 1
        c["silver"] += ref is not None
        if ref is not None:
            c["= silver"] += out == ref
            acc[cls].append(token_accuracy(out, ref))
        c["= some model"] += out in rs.values()
        rows.append({"cls": cls, "half": half, "written": s_, "ours": out, "silver": ref, "models": rs})
    print(f"silver ({a.half}): forms with a reference two models agree on; ours = that reference; token accuracy "
          "(1 - WER) against it; ours = any model's reading")
    for cls, c in st.items():
        n, k = c["n"], c["silver"]
        print(f"   {cls:16} n={n:3d}  with silver {k:3d}  ours = silver {c['= silver']:3d}/{k:<3d} "
              f"({100 * c['= silver'] / max(1, k):3.0f}%)  token acc {100 * sum(acc[cls]) / max(1, len(acc[cls])):3.0f}%  "
              f"ours = some model {100 * c['= some model'] / n:3.0f}%")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


# ------------------------------------------------------------------------------------------------------------ compile
TE_LETTER = re.compile(r"[ఀ-౿]")


def questions():
    out = {}
    for path in (ROUND6, ROUND7, ROUND10, ROUND11, ROUND12, ROUND14):
        if path.exists():
            out.update({q["item"]: q for q in (json.loads(l) for l in open(path, encoding="utf-8"))})  # noqa: SIM115 - handle kept open or lazy (frozen study)
    return out


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[.,;:!?\"'()\[\]{}]", " ", s or "")).strip()


def load(models, run):
    """item -> model -> (greedy object, [sample objects]) for round 6."""
    out = collections.defaultdict(dict)
    for m in models:
        g, smp = {}, {}
        with open(f"{run}/{m}/answers.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                x = json.loads(line)
                if not x["key"].startswith(("te6|", "te7|", "te10|", "te11|", "te12|", "te14|")):
                    continue
                if x["key"].endswith("|s"):
                    smp[x["key"].split("|")[2]] = [P.parse(t) or {} for t in x["texts"]]
                else:
                    g[x["key"].split("|")[2]] = P.parse(x["texts"][0]) or {}
        for item, obj in g.items():
            out[item][m] = (obj, smp.get(item, []))
    return out


def te_share(s):
    letters = [c for c in s if c.isalpha()]
    return sum(bool(TE_LETTER.match(c)) for c in letters) / len(letters) if letters else 0


def approved(ans):
    """item -> model -> reading, for instance answers: a reading in Telugu script (>= 0.8 of letters), no digits, and the
    same reading in >= 2 of the 3 samples (the approval of every round)."""
    out = collections.defaultdict(dict)
    for item, per in ans.items():
        for m, (obj, smp) in per.items():
            sp = obj.get("spoken")
            if not isinstance(sp, str) or not sp.strip() or re.search(r"\d", sp) or te_share(sp) < 0.8:
                continue
            same = sum(norm(x.get("spoken") if isinstance(x.get("spoken"), str) else "") == norm(sp) for x in smp)
            if smp and same / len(smp) >= 2 / 3:
                out[item][m] = norm(sp)
    return out


def lexical(ans):
    """(kind, key) -> (agreed answer or None, words offered by >= 2 models). Agreed: >= 2 models give it as the answer."""
    out = {}
    for item, per in ans.items():
        if not item.startswith(("te6.L.", "te7.L.", "te10.L.", "te12.L.")):
            continue
        _, _, kind, key = item.split(".", 3)
        first, offered = collections.Counter(), collections.Counter()
        for (obj, _smp) in per.values():
            a = obj.get("answer")
            if isinstance(a, str) and te_share(a) >= 0.8:
                first[norm(a)] += 1
            words = {norm(x) for x in [a] + list(obj.get("alternatives") or []) if isinstance(x, str) and te_share(x) >= 0.8}
            for w in words:
                offered[w] += 1
        top = first.most_common(1)
        out[(kind, key)] = (top[0][0] if top and top[0][1] >= 2 else None, sorted(w for w, n in offered.items() if n >= 2),
                            sorted(offered))
    return out


def decided(counter):
    """The winner of a vote: >= 2 forms and at least twice the runner-up; else None."""
    if not counter:
        return None
    (w, n), *rest = counter.most_common()
    second = rest[0][1] if rest else 0
    return w if n >= 2 and n >= 2 * second else None


PER_STEM = {}


def per_stem(per, lex):
    """The first three letters of the Telugu word for a per-unit (kilo -> కిలోలు -> కిల), from the unit tables' answers."""
    from frontend.common.reading import tables
    for r in tables.rows("amount_per_units"):
        if r["en"] == per:
            ws = unit_words(lex, r["written"])
            for w in ws:
                if w and te_share(w) >= 0.8:
                    return w[:3]
    return None


def shape(tokens, slots):
    """Reading tokens -> shape: a slot label where a slot's rendering matches (longest first), else the literal word."""
    alts = sorted(((lab, tuple(r.split())) for lab, rs in slots for r in rs if r), key=lambda x: -len(x[1]))
    out, i = [], 0
    while i < len(tokens):
        for lab, seq in alts:
            if tuple(tokens[i:i + len(seq)]) == seq:
                out.append(lab)
                i += len(seq)
                break
        else:
            out.append(tokens[i])
            i += 1
    return tuple(out)


def unit_words(lex, written):
    """Every Telugu word offered for the unit written as ``written`` (any spelling of its table row)."""
    from frontend.common.reading import tables
    if ("unit", f"units.{written}") in lex:
        return lex[("unit", f"units.{written}")][2]
    for table in ("units", "unit_words"):
        rows = {r["written"]: r for r in tables.rows(table)}
        if written in rows:
            plural = rows[written]["en_plural"] or rows[written]["en_singular"]
            for (t, pl), ws in unit_rows().items():
                if t == table and pl == plural:
                    return lex.get(("unit", f"{table}.{ws[0]}"), (None, [], []))[2]
    return []


def slots_of(family, spec, lex):
    from frontend.common.reading.verbalisers import telugu as T
    c = T.cardinal

    def num(x, label):
        """A number slot: label for the plain cardinal, label + 'f' for the combining form (when it differs)."""
        if x is None or not float(x).is_integer():
            return []
        plain, comb = c(int(x)), c(int(x), followed=True)
        return [(label, [plain])] + ([(label + "f", [comb])] if comb != plain else [])

    sl = []
    if spec.get("type") == "date" and spec.get("wd"):
        from frontend.common.reading import tables
        names = tables.weekdays()[0]
        day = {1: "monday", 2: "tuesday", 3: "wednesday", 4: "thursday", 5: "friday", 6: "saturday", 7: "sunday"}
        for key, lab in (("wd", "WD"), ("to_wd", "TWD")):
            if spec.get(key):
                w = spec[key]
                sl.append((lab, sorted({names[w].get("te", "")} | set(lex.get(("weekday", day[w]), (None, [], []))[2]) - {""})))
    if spec.get("type") == "date":
        if spec.get("d"):
            sl += num(spec["d"], "D")
        if spec.get("to_d"):
            sl += num(spec["to_d"], "TD")
        if spec.get("mo"):
            _ag, _off, every = lex.get(("month", str(spec["mo"])), (None, [], []))
            sl.append(("M", every))
        y = spec.get("y")
        if y:
            sl.append(("Yc", [c(y)]))
            sl.append(("Y2", [c(y % 100)] if y % 100 >= 10 else []))
            if 1000 <= y < 2000 and T.FORMS.get(("thousand", "one", "final")):     # 1947 with the final form of 1000
                one_comb = T.FORMS.get(("thousand", "one", "comb"), "")
                variant = c(y).replace(one_comb, T.FORMS[("thousand", "one", "final")], 1) if one_comb else ""
                if variant and variant != c(y):
                    sl.append(("Yk", [variant]))
            if y % 100 >= 10:
                sl.append(("Yp", [c(y // 100) + " " + c(y % 100)]))
        ty = spec.get("to_y")
        if ty:
            sl += [("TYc", [c(ty)]), ("TY2", [c(ty % 100)])]
    elif spec.get("type") == "num" and spec.get("ord"):
        n = int(spec["n"])
        sl += num(n, "A") + [("O", sorted(set(lex.get(("ordinal", str(n)), (None, [], []))[2]) | {T.ordinal(n)}))]
    elif spec.get("type") == "num" and spec.get("fr"):
        w, a_, b_ = spec["fr"]
        sl += (num(w, "W") if w else []) + num(a_, "FA") + num(b_, "FB")
        sl.append(("FW", lex.get(("fraction", f"{a_}/{b_}"), (None, [], []))[2]))
        sl.append(("Q", T.quantity(spec["n"])))
    elif spec.get("type") == "num":
        sl += num(spec.get("n"), "A") + num(spec.get("to"), "B")
        if spec.get("n") is not None and not float(spec["n"]).is_integer():
            sl.append(("Q", T.quantity(spec["n"])))
        if spec.get("unit"):
            sl.append(("U", unit_words(lex, spec["unit"])))
    elif spec.get("type") == "pct":
        for key, lab in (("v", "PV"), ("to", "TPV")):
            x = spec.get(key)
            if x is None:
                continue
            q = T.quantity(x)
            sl.append((lab, [q[0]]))
            if q[-1] != q[0]:
                sl.append((lab + "p", [q[-1]]))
    elif spec.get("type") == "time":
        sl += num(spec.get("h"), "H") + num(spec.get("m"), "Mi") if spec.get("m") else num(spec.get("h"), "H")
        if spec.get("to_h") is not None:
            sl += num(spec.get("to_h"), "TH")
    elif spec.get("type") == "amount":
        sl += num(spec.get("v"), "V") + num(spec.get("paise"), "PS") + num(spec.get("to"), "TV")
        cur = spec.get("cur")
        if cur and cur != "INR":
            _ag, _off, every = lex.get(("currency", cur), (None, [], []))
            sl.append(("CUR", every))
        sc = spec.get("scale")
        if sc in ("million", "billion"):
            _ag, _off, every = lex.get(("scale", sc), (None, [], []))
            sl.append(("SC", every))
    return sl


KIND = {"date": "DATE", "year": "DATE", "range": None, "amount": "AMT", "time": "TIME", "percent": "PCT", "ordinal": "NUM",
        "fraction": "NUM", "per_unit": "AMT", "decade": "DATE", "temperature": "NUM", "military": "TIME",
        "weekday_range": "DATE"}


def spec_of(family, surface):
    from frontend.common.reading import parse as P_
    if KIND.get(family):
        kinds = [KIND[family]]
    elif re.fullmatch(r"(?:19|20)\d\d\s*-\s*\d\d(?:\d\d)?", surface.strip()):
        kinds = ["DATE"]                              # 2026-27: a financial year
    else:                                             # 4-5 parses as a date (4 May) too: numbers before dates
        kinds = ["TIME", "AMT", "PCT", "NUM", "DATE"]
    for k in kinds:
        try:
            sp = P_.parse_fact(k, surface)
        except Exception:  # noqa: BLE001 - broad catch kept as in the run
            sp = None
        if sp:
            return sp
    return None


def evidence(models, run):
    """Votes (one per written form) for every decision round 6 can take."""
    from frontend.common.reading.verbalisers import telugu as T
    ans = load(models, run)
    lex = lexical(ans)
    ok = approved(ans)
    qs = questions()
    ev = {"lex": lex, "shapes": collections.defaultdict(collections.Counter), "digits": collections.Counter(),
              "n_items": collections.Counter(), "n_ok": collections.Counter()}
    digit_words = {T.NUM[d] for d in range(10)}
    for item, q in qs.items():
        if q["fmt"] == "L":
            continue
        fam = q["family"]
        ev["n_items"][fam] += 1
        readings = ok.get(item, {})
        if readings:
            ev["n_ok"][fam] += 1
        if fam in ("phone", "id", "email"):
            nd = len(re.findall(r"\d", q["surface"]))
            votes = set()
            for r in readings.values():
                tel = sum(t in digit_words for t in r.split())
                if nd:
                    votes.add("telugu digits" if tel >= nd / 2 else "other digit words")
            for v in votes:
                ev["digits"][(fam, v)] += 1
            continue
        spec = spec_of(fam, q["surface"])
        if not spec:
            continue
        sub = fam
        if spec.get("type") == "date" and spec.get("wd") and spec.get("to_wd"):
            sub = "weekday range"
        elif spec.get("type") == "date" and spec.get("decade"):
            sub = "decade"
        elif spec.get("type") == "date" and spec.get("d") and spec.get("y") and \
                re.fullmatch(r"\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*\d{2}", q["surface"].strip()):
            sub = "date two-digit year"
        elif spec.get("type") == "date":
            sub = ("year range" if spec.get("to_y") else "year") if spec.get("year") else \
                  ("date day range" if spec.get("to_d") else ("date+year" if spec.get("y") else "date"))
        elif spec.get("type") == "time" and spec.get("hrs"):
            sub = "military whole" if not spec.get("m") else "military minutes"
        elif spec.get("type") == "time":
            sub = "time range" if spec.get("to_h") is not None else ("minutes<10" if 0 < (spec.get("m") or 0) < 10 else "time")
        elif spec.get("type") == "amount":
            sub = "amount range" if spec.get("to") else ("per unit" if spec.get("per") else ("paise" if spec.get("paise") else
                                                         ("foreign" if spec.get("cur") not in (None, "INR") else "amount")))
        elif spec.get("type") == "num" and spec.get("ord"):
            sub = "ordinal"
        elif spec.get("type") == "num" and spec.get("fr"):
            sub = "fraction " + ("mixed" if spec["fr"][0] else f"{spec['fr'][1]}/{spec['fr'][2]}" if
                                 (spec["fr"][1], spec["fr"][2]) in ((1, 2), (1, 4), (3, 4), (1, 3), (2, 3)) else "general")
        elif spec.get("type") == "num":
            sub = ("unit range" if spec.get("unit") else "number range") if spec.get("to") is not None else \
                  ("unit" if spec.get("unit") else "number")
        elif spec.get("type") == "pct":
            sub = "percent range" if spec.get("to") is not None else "percent"
        if sub == "year" and spec.get("y") and 1000 <= spec["y"] < 2000:
            sub = "year 1xxx"
        sl = slots_of(fam, spec, lex)
        if sub != "date two-digit year":                    # a two-digit year slot only where the year is written so
            sl = [x for x in sl if x[0] != "Y2"]
        stem = per_stem(spec["per"], lex) if spec.get("per") else None
        cur_stem = "రూపాయ"
        shapes = set()
        for r in readings.values():
            sh = shape(r.split(), sl)
            # a currency word in any form is one class (రూపాయలు / రూపాయల), a per-unit word with its ending is PER
            sh = tuple("CURW" if isinstance(x, str) and x.startswith(cur_stem) else
                       ("PER" if stem and isinstance(x, str) and x.startswith(stem) else x) for x in sh)
            shapes.add(sh)
        for sh in shapes:
            ev["shapes"][sub][sh] += 1
    return ev


# ----------------------------------------------------------------------------------------------------------- emit
EXPR = {"D": "{cardinal(d)}", "Df": "{cardinal(d, followed = True)}", "TD": "{cardinal(to_d)}",
        "TDf": "{cardinal(to_d, followed = True)}", "M": "{month_name(mo)}", "Yc": "{cardinal(y)}",
        "Yp": "{cardinal(y // 100)} {cardinal(y % 100)}", "TYc": "{cardinal(to_y)}", "TY2": "{cardinal(to_y % 100)}",
        "H": "{cardinal(h)}", "Mi": "{cardinal(m)}", "V": "{cardinal(int(v))}", "Vf": "{cardinal(int(v), followed = True)}",
        "PS": "{cardinal(paise)}", "PSf": "{cardinal(paise, followed = True)}", "CUR": "{currency_words(cur)[0]}",
        "SC": "{scale_word(scale)}", "PV": "{quantity(v)[0]}", "PVp": "{quantity(v)[-1]}", "O": "{ordinal(int(n))}",
        "Y2": "{cardinal(y % 100)}", "CURW": "{currency_words('INR')[0]}", "WD": "{weekday_name(wd)}",
        "TWD": "{weekday_name(to_wd)}", "FA": "{cardinal(a)}", "FB": "{cardinal(b)}", "W": "{cardinal(w)}"}


def with_optional_close(counter, close):
    """Day ranges: shapes that differ only by the language's closing word at the end (వరకు, the sheet's range_close) vote
    together; the template keeps the word when most of those forms say it (3 : 2 split the vote in round 7)."""
    if not counter or not close:
        return decided(counter)
    merged, closed = collections.Counter(), collections.Counter()
    for sh, n in counter.items():
        base = sh[:-1] if sh and sh[-1] == close else sh
        merged[base] += n
        if base != sh:
            closed[base] += n
    w = decided(merged)
    return (w + (close,) if closed[w] * 2 > merged[w] else w) if w else None


def template(sh, need):
    """A shape -> a say template; None unless every needed slot is in it and every slot can be said."""
    if not sh or not all(any(x == n or x == n + "f" for x in sh) for n in need):
        return None
    return " ".join(EXPR.get(x, x) for x in sh)


def connector(ev):
    """The range word: the literal right before the second value of a range (A <word> B), one vote per form; and the
    literal right after it at the end (a closing word)."""
    to, close = collections.Counter(), collections.Counter()
    second = {"B", "Bf", "TH", "TV", "TVf", "TD", "TDf", "TYc", "TY2", "TPV", "TPVp"}
    for sub in ("number range", "time range", "amount range", "date day range", "year range", "unit range",
                "percent range"):
        for sh, n in ev["shapes"].get(sub, {}).items():
            idx = [i for i, x in enumerate(sh) if x in second]
            if idx and idx[0] > 0 and sh[idx[0] - 1] not in EXPR:
                to[sh[idx[0] - 1]] += n
            if idx and idx[0] == len(sh) - 2 and sh[-1] not in EXPR:
                close[sh[-1]] += n
    return to, close


def table_column(name, values, cols):
    """Write (or overwrite) language columns of frontend/data/<name>.tsv: values = {row key: {column: value}}."""
    path = ROOT / "frontend" / "data" / f"{name}.tsv"
    lines = path.read_text(encoding="utf-8").split("\n")
    header_i = next(i for i, l in enumerate(lines) if l.strip() and not l.startswith("# "))
    header = lines[header_i].split("\t")
    for c in cols:
        if c not in header:
            header.append(c)
    lines[header_i] = "\t".join(header)
    key = header[0]
    for i in range(header_i + 1, len(lines)):
        if not lines[i].strip() or lines[i].startswith("# "):
            continue
        cells = lines[i].split("\t")
        cells += [""] * (len(header) - len(cells))
        row = dict(zip(header, cells))
        for c in cols:
            v = values.get(row[key], {}).get(c)
            if v is not None:
                cells[header.index(c)] = v
        lines[i] = "\t".join(cells)
    path.write_text("\n".join(lines), encoding="utf-8")


def compile_extra(models, run, words, write_tables=True):
    """Round 6 -> pieces for telugu_rules: tables written; returns readers (Starlark), language words, flags, cases."""
    from frontend.common.reading.verbalisers import telugu as T
    ev = evidence(models, run)
    lex, sh = ev["lex"], ev["shapes"]
    out = {"report": [], "datetime": "", "id": "", "functions": "", "generated": set(), "words": {}, "flags": {}, "money_cases": [],
               "time_cases": []}
    # tables: an agreed answer, else the English word (a declared gap, counted)
    months = {str(i + 1): {"te": lex.get(("month", str(i + 1)), (None,))[0] or MONTHS[i]} for i in range(12)}
    days = {str(i + 1): {"te": lex.get(("weekday", d.lower()), (None,))[0] or d} for i, d in enumerate(WEEKDAYS)}
    scales = {"lakh": {"te": T.FORMS[("lakh", "one", "final")].split()[-1]},
              "crore": {"te": T.FORMS[("crore", "one", "final")].split()[-1]}}
    for sc in ("million", "billion"):
        scales[sc] = {"te": lex.get(("scale", sc), (None,))[0] or sc}
    cur = {"INR": {"te_major": words["currency_major"], "te_minor": words["currency_minor"]}}
    for code, minor in (("USD", "USD_minor"), ("EUR", None), ("GBP", "GBP_minor"), ("JPY", None), ("AED", None)):
        major = lex.get(("currency", code), (None,))[0]
        if major:
            cur[code] = {"te_major": major, "te_minor": lex.get(("currency", minor), (None,))[0] or "" if minor else ""}
    out["report"].append(f"months agreed {sum(v['te'] != MONTHS[int(k) - 1] for k, v in months.items())}/12, weekdays "
                         f"{sum(v['te'] != WEEKDAYS[int(k) - 1] for k, v in days.items())}/7, million/billion "
                         f"{[scales[x]['te'] for x in ('million', 'billion')]}, currencies {sorted(cur)}")
    # units (round 7): the agreed word for "5 <unit>" in both columns; else English (a declared gap: no crash)
    units = collections.defaultdict(dict)
    n_units = collections.Counter()
    for (table, _plural), written in unit_rows().items():
        lx = lex.get(("unit", f"{table}.{written[0]}"), (None, [], []))
        ag = lx[0] or (lx[1][0] if lx[1] else None)            # agreed answer, else a word two models offer
        n_units["agreed" if ag else "english"] += 1
        from frontend.common.reading import tables as TB
        rows = {r["written"]: r for r in TB.rows(table)}
        for w in written:
            r = rows[w]
            units[table][w] = {"te": ag or r["en_singular"], "te_plural": ag or r["en_plural"] or r["en_singular"]}
    from frontend.common.reading import tables as TB
    for table in ("units", "unit_words"):              # rows not written in Latin (Tamil spellings): English
        for r in TB.rows(table):
            units[table].setdefault(r["written"], {"te": r["en_singular"], "te_plural": r["en_plural"] or r["en_singular"]})
    out["report"].append(f"units: {dict(n_units)}")
    if write_tables:
        table_column("units", units["units"], ["te", "te_plural"])
        table_column("unit_words", units["unit_words"], ["te", "te_plural"])
        table_column("month_names", months, ["te"])
        table_column("weekdays", days, ["te"])
        table_column("scale_readings", scales, ["te"])
        table_column("currencies", cur, ["te_major", "te_minor"])
    # dates and years
    d_sh, dy_sh, y_sh = decided(sh.get("date")), decided(sh.get("date+year")), decided(sh.get("year"))
    fy_sh, dr_sh = decided(sh.get("year range")), with_optional_close(sh.get("date day range"), words.get("range_close"))
    if d_sh is None and dy_sh is not None:
        d_sh = tuple(x for x in dy_sh if x not in ("Yc", "Yp"))
    t_d = template(d_sh, ["D", "M"])
    t_dy = template(dy_sh, ["D", "M"]) if dy_sh and any(x in ("Yc", "Yp") for x in dy_sh) else None
    ystyle = next((x for x in (y_sh or ()) if x in ("Yc", "Yp")), None) or \
        next((x for x in (dy_sh or ()) if x in ("Yc", "Yp")), None)
    if t_d and not t_dy and ystyle:
        t_dy = t_d + " " + EXPR[ystyle]
    lines = ["# ---- round 6: dates and years from the answers (telugu_classes.py; shapes one vote per written form)"]
    if t_d:
        lines.append('reader("date", cases = [\n'
                     + (f"    case(when = \"y\", say = {json.dumps(t_dy, ensure_ascii=False)}),   # {sh['date+year'].get(dy_sh, 0) if dy_sh else 'composed'} forms\n" if t_dy else
                        "    case(when = \"y\", value = \"reader_of('en', 'date')(spec)\"),\n")
                     + f"    case(say = {json.dumps(t_d, ensure_ascii=False)}),   # {sh['date'].get(d_sh, 0)} forms\n])")
        out["generated"].add("date")
        if ystyle:
            yr = {"Yc": '{" " + cardinal(y) if y else ""}',
                  "Yp": '{" " + cardinal(y // 100) + " " + cardinal(y % 100) if y else ""}'}[ystyle]
            lines.append(f'reader("date_month_year", cases = [case(say = {json.dumps("{month_name(mo)}" + yr)})])')
            out["generated"].add("date_month_year")
    t_dr = template(dr_sh, ["D", "TD", "M"])
    if t_dr:
        lines.append(f'reader("date_day_range", cases = [case(say = {json.dumps(t_dr, ensure_ascii=False)})])')
        out["generated"].add("date_day_range")
    t_y = template(y_sh, []) if y_sh and any(x in ("Yc", "Yp") for x in y_sh) else None
    t_fy = template(fy_sh, []) if fy_sh and any(x in ("Yc", "Yp") for x in fy_sh) else None
    yk_sh = decided(sh.get("year 1xxx"))
    if t_y:
        yearish = '(spec.get("year") or (d is None and mo is None and y))'
        cs = []
        if yk_sh == ("Yk",):
            one_comb, one_final = T.FORMS.get(("thousand", "one", "comb"), ""), T.FORMS.get(("thousand", "one", "final"), "")
            cs.append(f"    case(when = {json.dumps(yearish + ' and not to_y and not decade and 1000 <= y and y < 2000')}, "
                      f"say = {json.dumps('{cardinal(y).replace(' + json.dumps(one_comb, ensure_ascii=False) + ', ' + json.dumps(one_final, ensure_ascii=False) + ', 1)}', ensure_ascii=False)}),"
                      f"   # {sh['year 1xxx'][yk_sh]} forms")
        if t_fy:
            cs.append(f"    case(when = {json.dumps(yearish + ' and to_y')}, say = {json.dumps(t_fy, ensure_ascii=False)}),")
        cs.append(f"    case(when = {json.dumps(yearish + ' and not to_y and not decade')}, say = {json.dumps(t_y, ensure_ascii=False)}),")
        cs.append("    case(value = \"reader_of('en', 'date_special')(spec)\"),")
        lines.append('reader("date_special", cases = [\n' + "\n".join(cs) + "\n])")
        out["generated"].add("date_special")
    out["datetime"] = "\n".join(lines) + "\n"
    out["report"].append(f"date {t_d!r}; with year {t_dy!r}; year {t_y!r}; financial year {t_fy!r}; day range {t_dr!r}; "
                         f"years 1000-1999 {yk_sh!r} from {sh.get('year 1xxx', collections.Counter()).most_common(3)}")
    # ranges
    to, close = connector(ev)
    w = decided(to)
    if w:
        out["words"]["range_to"] = w
    out["report"].append(f"range word {w!r} from {dict(to)}; closing {dict(close)}")
    # codes
    dv = collections.Counter()
    for (fam, v), n in ev["digits"].items():
        if fam in ("phone", "id"):
            dv[v] += n
    codes = decided(dv)
    out["report"].append(f"code digits {codes!r} from {dict(dv)}")
    if codes == "telugu digits":
        out["flags"]["reads_codes"] = True
        out["id"] = ('# ---- round 6: codes and phone numbers with Telugu digit words (the answers), letters spelled\n'
                     'reader("identifier", cases = [case(say = "{spell_code_telugu(s, groups)}")])\n')
        out["functions"] = ('"""Telugu rule functions, GENERATED by telugu_classes.py (round 6)."""\n\n\n'
                            "def spell_code_telugu(s, groups=None):\n"
                            '    """A code with Telugu digit words (the answers read codes digit by digit in Telugu)."""\n'
                            "    from frontend.common.reading.tags import identifier\n"
                            "    from frontend.common.reading.verbalisers import telugu as T\n"
                            "    return identifier.spell(s, groups, digit=lambda d: T.NUM[d])\n")
        out["generated"].add("identifier")
    # gaps: paise, minutes below ten, foreign amounts
    p_sh = decided(sh.get("paise"))
    t_p = template(p_sh, ["V", "PS"])
    if t_p:                                    # the rupee is not a row of the currency table: the agreed rupee word
        t_p = t_p.replace("{currency_words('INR')[0]}", words["currency_major"])
    if t_p:
        out["money_cases"].append(("paise", "(not cur or cur == 'INR') and not scale and paise and v and is_int(v)", t_p,
                                   sh["paise"][p_sh]))
    m_sh = decided(sh.get("minutes<10"))
    t_m = template(m_sh, ["H", "Mi"])
    if t_m:
        out["time_cases"].append(("minutes below ten", "not ap and m and m < 10", t_m, sh["minutes<10"][m_sh]))
    f_sh = decided(sh.get("foreign"))
    t_f = template(f_sh, ["V", "CUR"])
    if t_f:
        out["money_cases"].append(("foreign", ("cur and cur != 'INR' and currency_words(cur)[0] and not scale and is_int(v) "
                                   "and not sub"), t_f, sh["foreign"][f_sh]))
    out["report"].append(f"paise {t_p!r}; minutes below ten {t_m!r}; foreign {t_f!r}")
    pc_sh = decided(sh.get("percent"))
    t_pc = template(pc_sh, []) if pc_sh and any(x in ("PV", "PVp") for x in pc_sh) else None
    out["measure"] = ""
    if t_pc:
        out["measure"] = ('# ---- round 7: percent from the answers (telugu_classes.py)\n'
                          f'reader("percent", cases = [case(say = {json.dumps(t_pc, ensure_ascii=False)})])   '
                          f'# {sh["percent"][pc_sh]} forms\n')
        out["generated"].add("percent")
    out["report"].append(f"percent {t_pc!r} from {sh.get('percent', collections.Counter()).most_common(3)}")
    # ---- round 10: ordinals, fractions, prices per unit, decades, two-digit years
    out["ordinal"] = ""
    o_sh = decided(sh.get("ordinal"))
    if o_sh and "O" in o_sh:
        t_o = " ".join(EXPR.get(x, x) for x in o_sh)
        out["ordinal"] = ('# ---- round 10: ordinals from the answers (telugu_classes.py)\n'
                          f'reader("ordinal", cases = [case(say = {json.dumps(t_o, ensure_ascii=False)})])   '
                          f'# {sh["ordinal"][o_sh]} forms\n'
                          'reader("ordinal_before_noun", args = ["n"], cases = [case(say = "{ordinal(n)}")])\n')
        out["generated"] |= {"ordinal", "ordinal_before_noun"}
    out["report"].append(f"ordinal {o_sh!r} from {sh.get('ordinal', collections.Counter()).most_common(3)}")
    fr_cases = []
    for (a_, b_) in ((1, 2), (1, 4), (3, 4), (1, 3), (2, 3)):
        w_ = lex.get(("fraction", f"{a_}/{b_}"), (None, [], []))
        word = w_[0] or (w_[1][0] if w_[1] else None)
        f_sh = decided(sh.get(f"fraction {a_}/{b_}"))
        if word and (f_sh is None or f_sh == ("FW",)):
            fr_cases.append(f'    case(when = "not w and (a, b) == ({a_}, {b_})", say = {json.dumps(word, ensure_ascii=False)}),')
    m_sh = decided(sh.get("fraction mixed"))
    if m_sh == ("Q",):
        fr_cases.append('    case(when = "w and b == 2 and a == 1", say = "{quantity(w + 0.5)[0]}"),   # 2 1/2: the x.5 word')
    # the general fraction shape, pooled over every fraction the answers read with both numbers said (a by b): one
    # vote per form, any fraction (round 11: the same shape on 1/2, 1/4, 2/3, 3/4 and 3/7, one form each)
    pooled = collections.Counter()
    for sub_, c in sh.items():
        if sub_.startswith("fraction") and sub_ != "fraction mixed":
            for shp, n in c.items():
                if shp != ("FW",):                     # each shape competes on its own, as in every other vote
                    pooled[shp] += n
    g_sh = decided(pooled)
    t_g = template(g_sh, ["FA", "FB"]) if g_sh else None
    if t_g:
        fr_cases.append(f'    case(when = "not w", say = {json.dumps(t_g, ensure_ascii=False)}),   # {pooled[g_sh]} forms')
    out["fraction"] = ""
    if fr_cases:
        out["fraction"] = ('# ---- round 10: fractions from the answers (telugu_classes.py)\n'
                           'reader("fraction", args = ["w", "a", "b"], cases = [\n' + "\n".join(fr_cases)
                           + "\n    case(value = \"reader_of('en', 'fraction')(w, a, b)\"),\n])\n")
        out["generated"].add("fraction")
    out["report"].append(f"fraction cases {len(fr_cases)}; mixed {m_sh!r}; general {g_sh!r}")
    # prices per unit: the per word of each unit (two models agree on it), the order from the shapes
    pu_sh = decided(sh.get("per unit"))
    out["amount_per"] = ""
    if pu_sh and "PER" in pu_sh and any(x in ("V", "Vf") for x in pu_sh):
        per_first = pu_sh.index("PER") < min(pu_sh.index(x) for x in pu_sh if x in ("V", "Vf"))
        say = '{amount_unit_word(spec["per"])} {read(core)}' if per_first else '{read(core)} {amount_unit_word(spec["per"])}'
        out["amount_per"] = (f'# ---- round 10: price per unit ({sh["per unit"][pu_sh]} forms: {pu_sh})\n'
                             f'reader("amount_per", args = ["spec", "core"], cases = [case(say = {json.dumps(say)})])\n')
        out["generated"].add("amount_per")
    out["report"].append(f"per unit {pu_sh!r} from {sh.get('per unit', collections.Counter()).most_common(3)}")
    out["per_words"] = ev.get("per_words", {})
    dc_sh = decided(sh.get("decade"))
    out["decade"] = dc_sh
    out["report"].append(f"decade {dc_sh!r} from {sh.get('decade', collections.Counter()).most_common(3)}")
    y2 = collections.Counter()
    for shp, n in sh.get("date two-digit year", {}).items():
        if ("Y2" in shp) != ("Yc" in shp):          # a reading that says both does not vote
            y2["Y2" if "Y2" in shp else "Yc"] += n
    out["two_digit_year"] = decided(y2) == "Y2"
    out["two_digit_votes"] = dict(y2)
    out["report"].append(f"two-digit years said as written: {dict(y2)}")
    # paise with the currency word as one class
    p2 = decided(sh.get("paise"))
    t_p2 = template(p2, ["V", "PS"]) if p2 else None
    if t_p2:                                   # the rupee is not a row of the currency table: the agreed rupee word
        t_p2 = t_p2.replace("{currency_words('INR')[0]}", words["currency_major"])
    # (the paise case itself is emitted once, above, from the same vote)
    out["report"].append(f"paise {p2!r} from {sh.get('paise', collections.Counter()).most_common(3)}")
    # ---- round 12: military times, weekday ranges
    for sub, when in (("military whole", "hrs and not m"), ("military minutes", "hrs and m")):
        m_sh = decided(sh.get(sub))
        t_m2 = template(m_sh, ["H"]) if m_sh else None
        if t_m2:
            out["time_cases"].append((sub, when, t_m2, sh[sub][m_sh]))
    wr = collections.Counter()
    for shp, n in sh.get("weekday range", {}).items():
        if "WD" in shp and "TWD" in shp:
            wr["closed" if shp[-1] == words.get("range_close") else "open"] += n
    out["weekday_close"] = words.get("range_close") if decided(wr) == "closed" else ""
    out["weekday_votes"] = dict(wr)
    out["report"].append(f"military {decided(sh.get('military whole'))!r} / {decided(sh.get('military minutes'))!r}; "
                         f"weekday range closer {dict(wr)}")
    return out


# ------------------------------------------------------------------------------------------------------------ score
TAG = {"date": "DATETIME", "year": "DATETIME", "range": "RANGE", "phone": "PHONE", "id": "ID", "email": "EMAIL"}
EN_DIGITS = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9}


def gold_english():
    """surface -> English readings of the labelled data (for the English baseline: is its reading one of them?)."""
    out = collections.defaultdict(set)
    for path in DATA:
        with open(path, encoding="utf-8") as _fh:
            for line in _fh:
                if line.strip():
                    for f in json.loads(line)["facts"]:
                        out[f["surface"].strip()] |= {norm(r).lower() for r in f["readings"] if r.isascii()}
    return out


def digits_back(reading):
    """Digits said in a reading: Telugu digit words, English digit words, double / triple (English)."""
    from frontend.common.reading.verbalisers import telugu as T
    te = {w: d for d, w in T.NUM.items() if d < 10}
    out, rep = [], 1
    for w in norm(reading).lower().split():
        if w in ("double", "triple"):
            rep = 2 if w == "double" else 3
            continue
        d = te.get(w, EN_DIGITS.get(w))
        if d is not None:
            out += [str(d)] * rep
        rep = 1
    return "".join(out)


def value_ok(cls, surface, reading):
    from eval.experiments.questionnaire.telugu_eval import inverse, read_value
    from frontend.common.reading import tables
    if cls in ("phone", "id"):
        want = "".join(re.findall(r"\d", surface))
        return bool(want) and digits_back(reading) == want
    if cls == "email":
        return None
    spec = spec_of(cls, surface)
    if not spec:
        return None
    inv, pt = inverse()
    nums = [int(x) for x in read_value(reading, inv, pt) if x == int(x)]
    if spec.get("type") == "date":
        months = tables.month_names().get("te", [""] * 13)
        mo_ok = spec.get("mo") is None or (months[spec["mo"]] and months[spec["mo"]] in reading)
        want = [x for x in (spec.get("d"), spec.get("to_d")) if x]
        y, ty = spec.get("y"), spec.get("to_y")
        ys = [y] if y else []
        ok_y = not y or y in nums or (y // 100 in nums and y % 100 in nums)
        ok_ty = not ty or ty in nums or ty % 100 in nums
        return bool(mo_ok and all(w in nums for w in want) and ok_y and ok_ty and (ys or want))
    if spec.get("type") == "num":
        return nums[:2] == [spec["n"], spec["to"]] if spec.get("to") is not None else nums[:1] == [spec["n"]]
    if spec.get("type") == "time":
        return spec.get("h") in nums and (spec.get("to_h") is None or spec["to_h"] in nums)
    if spec.get("type") == "amount":
        return spec.get("v") in nums and (spec.get("to") is None or spec["to"] in nums)
    return None


def score(a):
    from eval.experiments.questionnaire import te_render as R
    with open(HELD6, encoding="utf-8") as _fh:
        held = [json.loads(l) for l in _fh]
    gold = gold_english()
    per = collections.defaultdict(list)
    for h in held:
        per[h["family"]].append(h)
    rows, stats = [], collections.defaultdict(collections.Counter)
    for cls, hs in per.items():
        for h in hs[:a.n]:
            s = h["surface"]
            labels = [f"{'B' if i == 0 else 'I'}-{TAG[cls]}.te" for i in range(len(s.split()))]
            t = {}
            try:
                out = R.render(s, labels, "te-en", trace=t)
            except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
                out = f"ERROR {type(e).__name__}"
            ids = [i for x in t.get("rendered", []) for i in (x.get("rules") or [])]
            te = any(re.match(r"te\.(?:[A-Z]+\.)?[a-z_]+#\d+$", i) for i in ids) and not any(i.startswith("en.") for i in ids)
            v = value_ok(cls, s, out)
            st = stats[cls]
            st["n"] += 1
            st["telugu-read"] += te
            st["no digit"] += not re.search(r"\d", out)
            st["telugu script >= 0.8"] += te_share(out) >= 0.8
            st["value kept"] += bool(v)
            st["value checked"] += v is not None
            st["english = a gold reading"] += norm(out).lower() in gold.get(s, set())
            rows.append({"cls": cls, "written": s, "reading": out, "telugu": te, "value_ok": v})
    for cls, st in stats.items():
        n = st["n"]
        print(f"{cls:6} n={n:3d}  " + "  ".join(f"{k} {100 * st[k] / n:.0f}%" for k in
                                                 ("telugu-read", "no digit", "telugu script >= 0.8", "value kept",
                                                  "english = a gold reading")) + f"  (value checkable {st['value checked']})")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def ordinal_evidence(models, run):
    """Dates written with an ordinal suffix (2nd March): is the day said as an ordinal? And the ordinal endings: for each
    reading whose day differs from the cardinal only in its last word (Telugu script), the pair (cardinal ending, ordinal
    ending) after their common prefix; the sheet's ordinal_5 answer adds one pair. One vote per form."""
    from eval.experiments.questionnaire.telugu_rules import sheet_answers
    from frontend.common.reading.verbalisers import telugu as T
    ans = load(models, run)
    ok, qs, lex = approved(ans), questions(), lexical(ans)
    kinds, endings = collections.Counter(), collections.defaultdict(collections.Counter)

    def pair(card, said):
        k = 0
        while k < min(len(card), len(said)) and card[k] == said[k]:
            k += 1
        return card[k:], said[k:]

    for item, q in qs.items():
        if q["family"] != "date" or not re.search(r"\d(?:st|nd|rd|th)\b", q["surface"], re.IGNORECASE):
            continue
        sp = spec_of("date", q["surface"])
        if not sp or not sp.get("d") or not sp.get("mo"):
            continue
        card = T.cardinal(sp["d"]).split()
        mw = set(lex.get(("month", str(sp["mo"])), (None, [], []))[2])
        ks, ps = set(), set()
        for r in ok.get(item, {}).values():
            toks = r.split()
            mi = [i for i, t in enumerate(toks) if t in mw]
            day = (toks[:mi[0]] if mi[0] > 0 else toks[mi[0] + 1:]) if mi else []
            if not day:
                continue
            if day == card:
                ks.add("cardinal")
            elif len(day) == len(card) and day[:-1] == card[:-1] and te_share(day[-1]) >= 0.8 and day[-1][:2] == card[-1][:2]:
                ks.add("ordinal")
                ps.add(pair(card[-1], day[-1]))
            else:
                ks.add("other")
        for k in ks:
            kinds[k] += 1
        for a, b in ps:
            endings[a][b] += 1
    o5 = sheet_answers(models, run).get("ordinal_5", (None,))[0]
    if o5:
        a, b = pair(T.NUM[5], o5)
        endings[a][b] += 1
    return kinds, endings


def unit_evidence(models, run):
    """A unit written after a number (5-9 hrs): among readings that say the numbers with Telugu number words (as the rules
    do), is the unit the table's Telugu word, or another word (an English unit in Telugu script)? One vote per form."""
    from frontend.common.reading import tables
    ans = load(models, run)
    ok, qs, lex = approved(ans), questions(), lexical(ans)
    rows = {r["written"]: r for t in ("units", "unit_words") for r in tables.rows(t)}
    votes = collections.Counter()
    for item, q in qs.items():
        if q["fmt"] == "L":
            continue
        sp = spec_of(q["family"], q["surface"])
        if not sp or not sp.get("unit") or sp["unit"] not in rows:
            continue
        te = rows[sp["unit"]].get("te_plural") or rows[sp["unit"]].get("te") or ""
        kinds = set()
        for r in ok.get(item, {}).values():
            sh = shape(r.split(), slots_of(q["family"], sp, lex))
            if not any(x in ("A", "Af") for x in sh):          # numbers not said in Telugu: another style of reading
                continue
            kinds.add("telugu word" if r.split()[-1] == te else "other word")
        for k in kinds:
            votes[k] += 1
    return votes


def per_words(models, run):
    """unit (amount_per_units 'en') -> the per word two models give for it in the price questions (కిలోకు)."""
    ans = load(models, run)
    ok, qs, lex = approved(ans), questions(), lexical(ans)
    out = {}
    for item, q in qs.items():
        if q["family"] != "per_unit":
            continue
        sp = spec_of("per_unit", q["surface"])
        if not sp or not sp.get("per"):
            continue
        stem = per_stem(sp["per"], lex)
        c = collections.Counter(t for r in ok.get(item, {}).values() for t in set(r.split()) if stem and t.startswith(stem))
        top = c.most_common(1)
        if top and top[0][1] >= 2:
            out[sp["per"]] = top[0][0]
    return out


def code_weekday_evidence(models, run):
    """(codes: forms whose readings use Telugu digit words for the digits vs other words; weekdays: forms whose readings use
    the table's Telugu weekday name vs another word). Rounds 6, 7, 10; one vote per form."""
    from frontend.common.reading import tables
    from frontend.common.reading.verbalisers import telugu as T
    ans = load(models, run)
    ok, qs = approved(ans), questions()
    digit_words = {T.NUM[d] for d in range(10)}
    names, _short, every = tables.weekdays()
    codes, days = collections.Counter(), collections.Counter()
    for item, q in qs.items():
        rs = ok.get(item, {})
        if q["family"] in ("phone", "id"):
            nd = len(re.findall(r"\d", q["surface"]))
            for v in {"telugu digits" if sum(t in digit_words for t in r.split()) >= nd / 2 else "other" for r in rs.values()}:
                codes[v] += 1
        if q["family"] == "weekday" or (q["family"] == "range" and any(w.lower() in every for w in re.findall(r"[A-Za-z]+", q["surface"]))):
            want = {names[every[w.lower()]].get("te") for w in re.findall(r"[A-Za-z]+", q["surface"]) if w.lower() in every}
            for v in {"telugu name" if any(x in r.split() for x in want) else "other" for r in rs.values()}:
                days[v] += 1
    return codes, days


TAG10 = {"ordinal": "ORDINAL", "fraction": "FRACTION", "per_unit": "MONEY", "amount": "MONEY", "decade": "DATETIME",
         "date": "DATETIME", "phone": "PHONE", "id": "ID", "email": "EMAIL", "score": "SCORE", "temperature": "MEASURE",
         "weekday": "DATETIME", "ussd": "ID", "military": "DATETIME", "weekday_range": "RANGE"}


def value10(cls, surface, reading):
    """Reference-free value check for the round-10 classes (None where no check exists)."""
    from eval.experiments.questionnaire.telugu_eval import inverse, read_value
    from frontend.common.reading import tables
    inv, pt = inverse()
    nums = [x for x in read_value(reading, inv, pt)]
    digits = [int(x) for x in re.findall(r"\d+", surface.replace(",", ""))]
    if cls in ("phone", "id", "ussd"):
        want = "".join(re.findall(r"\d", surface))
        return digits_back(reading) == want
    if cls == "military":
        h, m = int(surface[:2]), int(surface[2:4])
        ints = [int(x) for x in nums if x == int(x)]
        return bool(ints) and ints[0] == h and (not m or m in ints[1:])
    if cls == "weekday_range":
        names, _short, every = tables.weekdays()
        ws = [every[w.lower()] for w in re.findall(r"[A-Za-z]+", surface) if w.lower() in every]
        return len(ws) == 2 and all(names[d].get("te", "~") in reading for d in ws)
    if cls == "ordinal":
        return bool(nums) and nums[0] == digits[0]
    if cls == "per_unit":
        return bool(nums) and nums[0] == digits[0]
    if cls == "amount" and not re.fullmatch(r"₹[\d,]+\.\d\d", surface.strip()):     # 100 before a scale (round 12)
        sp = spec_of("amount", surface)
        mult = {"crore": 10 ** 7, "lakh": 10 ** 5, "thousand": 1000}.get((sp or {}).get("scale"), 1)
        return bool(sp) and bool(nums) and nums[0] == Decimal(str(sp["v"])) * mult
    if cls == "amount":                                   # rupees and paise
        r, p_ = re.fullmatch(r"₹([\d,]+)\.(\d\d)", surface.strip()).groups()
        want = [int(r.replace(",", "")), int(p_)]
        return [int(x) for x in nums if x == int(x)][:2] == [w for w in want if w] or nums[:1] == [Decimal(r.replace(",", "") + "." + p_)]
    if cls == "decade":
        y = digits[0]
        return any(int(x) in (y, y % 100) for x in nums if x == int(x)) or any(int(x) in (y // 10 * 10 % 100,) for x in nums if x == int(x))
    if cls == "date":
        d, mo, y = digits[:3]
        months = tables.month_names().get("te", [""] * 13)
        ints = [int(x) for x in nums if x == int(x)]
        return d in ints and bool(months[mo]) and months[mo] in reading and (y in ints or 2000 + y in ints)
    if cls == "score":
        ints = [int(x) for x in nums if x == int(x)]
        return ints[:len(digits)] == digits
    if cls == "temperature":
        want = Decimal(re.match(r"[\d.]+", surface).group())
        return bool(nums) and nums[0] == want
    if cls == "weekday":
        names, _short, every = tables.weekdays()
        return any(names[every[w.lower()]].get("te", "~") in reading for w in re.findall(r"[A-Za-z]+", surface) if w.lower() in every)
    return None


def score10(a):
    from eval.experiments.questionnaire import te_render as R
    with open({"10": HELD10, "11": HELD11, "12": HELD12, "14": HELD14}[a.set], encoding="utf-8") as _fh:
        held = [json.loads(l) for l in _fh]
    st = collections.defaultdict(collections.Counter)
    rows = []
    for h in held:
        cls, s_ = h["family"], h["surface"]
        labels = [f"{'B' if i == 0 else 'I'}-{TAG10[cls]}.te" for i in range(len(s_.split()))]
        try:
            out = norm(R.render(s_, labels, "te-en"))
        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
            out = f"ERROR {type(e).__name__}"
        try:
            v = value10(cls, s_, out)
        except Exception:  # noqa: BLE001 - broad catch kept as in the run
            v = False
        c = st[cls]
        c["n"] += 1
        c["telugu script >= 0.8"] += te_share(out) >= 0.8
        c["no digit"] += not re.search(r"\d", out)
        c["value kept"] += bool(v)
        c["checked"] += v is not None
        rows.append({"cls": cls, "written": s_, "reading": out, "value_ok": v})
    for cls, c in st.items():
        print(f"   {cls:12} n={c['n']:2d}  telugu script {100 * c['telugu script >= 0.8'] / c['n']:3.0f}%  "
              f"value kept {c['value kept']}/{c['checked']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def ussd_evidence(models, run):
    """USSD codes (*121#): the word said for * (the first word when the code starts with *) and for # (the last word when it
    ends with #), and whether the digits are said one by one with Telugu digit words. One vote per form and word."""
    from frontend.common.reading.verbalisers import telugu as T
    ans = load(models, run)
    ok, qs = approved(ans), questions()
    digit_words = {T.NUM[d] for d in range(10)}
    star, hsh, dig = collections.Counter(), collections.Counter(), collections.Counter()
    for item, q in qs.items():
        k = q["surface"].strip()
        if q["family"] != "ussd" and not re.fullmatch(r"[*#][\d*#]+#", k):
            continue
        st, hs, dg = set(), set(), set()
        nd = len(re.findall(r"\d", k))
        for r in ok.get(item, {}).values():
            toks = r.split()
            if not toks:
                continue
            if k.startswith("*"):
                st.add(toks[0])
            if k.endswith("#"):
                hs.add(toks[-1])
            dg.add("telugu digits" if sum(t in digit_words for t in toks) >= nd else "other")
        for w in st:
            star[w] += 1
        for w in hs:
            hsh[w] += 1
        for v in dg:
            dig[v] += 1
    return star, hsh, dig


def hundred_evidence(models, run):
    """Amounts of exactly 100 before a scale word or a rupee word (₹100 crore, ₹100): the first word of the reading."""
    ans = load(models, run)
    ok, qs = approved(ans), questions()
    votes = collections.Counter()
    for item, q in qs.items():
        if q["fmt"] == "L":
            continue
        sp = spec_of(q["family"], q["surface"]) if q["family"] in KIND else None
        if not sp or sp.get("type") != "amount" or float(sp.get("v") or 0) != 100 or sp.get("paise"):
            continue
        for w in {r.split()[0] for r in ok.get(item, {}).values() if r.split()}:
            votes[w] += 1
    return votes


def letter_table(models, run):
    """Letter -> Telugu name (round 12): the agreed answer (two models give it first), else the name the most models offer
    (answer or alternative, at least two; ties broken by first answers; a remaining tie gives no name)."""
    ans = load(models, run)
    out = {}
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        per = ans.get(f"te12.L.letter.{c}", {})
        first, offered = collections.Counter(), collections.Counter()
        for (obj, _smp) in per.values():
            a = obj.get("answer")
            if isinstance(a, str) and te_share(a) >= 0.8:
                first[norm(a)] += 1
            for w in {norm(x) for x in [a] + list(obj.get("alternatives") or []) if isinstance(x, str) and te_share(x) >= 0.8}:
                offered[w] += 1
        top = first.most_common(1)
        if top and top[0][1] >= 2:
            out[c] = top[0][0]
            continue
        cands = sorted(((offered[w], first[w], w) for w in offered if offered[w] >= 2), reverse=True)
        if cands and (len(cands) == 1 or cands[0][:2] != cands[1][:2]):
            out[c] = cands[0][2]
    return out


def report(ev):
    print(f"approved instance answers (forms with >= 1): {dict(ev['n_ok'])} of {dict(ev['n_items'])}")
    lex = ev["lex"]
    for kind in ("month", "weekday", "scale", "currency"):
        rows = {k: v for k, v in lex.items() if k[0] == kind}
        agreed = sum(v[0] is not None for v in rows.values())
        print(f"lexical {kind}: agreed {agreed} / {len(rows)}: " + ", ".join(f"{k[1]}={v[0] or '-'}" for k, v in sorted(rows.items())))
    print("code digits (forms):", dict(ev["digits"]))
    for sub, c in sorted(ev["shapes"].items()):
        print(f"shapes {sub}: decided {decided(c)}; top {c.most_common(4)}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    e = sub.add_parser("evidence")
    e.add_argument("--run", default="outputs/questionnaire/answers")
    e.add_argument("--models", required=True)
    sub.add_parser("build8")
    sub.add_parser("build13")
    sub.add_parser("build14")
    sub.add_parser("build10")
    sub.add_parser("build11")
    sub.add_parser("build12")
    s10 = sub.add_parser("score10")
    s10.add_argument("--out", default=None)
    s10.add_argument("--set", default="10", choices=("10", "11", "12", "14"), help="the round whose designed held-out forms")
    sv = sub.add_parser("silver")
    sv.add_argument("--run", default="outputs/questionnaire/answers")
    sv.add_argument("--models", default="sarvam,gemma4_e4b,qwen27b")
    sv.add_argument("--half", default="dev", choices=("dev", "test", "all"))
    sv.add_argument("--out", default=None)
    sv.add_argument("--round", default="8", choices=("8", "13"))
    b7 = sub.add_parser("build7")
    b7.add_argument("--per-class", type=int, default=25)
    sc = sub.add_parser("score")
    sc.add_argument("--n", type=int, default=60, help="held-out forms per class (most frequent first)")
    sc.add_argument("--out", default=None)
    a = p.parse_args()
    if a.cmd == "score":
        score(a)
        return
    if a.cmd == "silver":
        silver(a)
        return
    if a.cmd == "score10":
        score10(a)
        return
    if a.cmd == "build12":
        build12(a)
        return
    if a.cmd == "build11":
        build11(a)
        return
    if a.cmd == "build10":
        build10(a)
        return
    if a.cmd == "build14":
        build14(a)
        return
    if a.cmd == "build13":
        build13(a)
        return
    if a.cmd == "build8":
        build8(a)
        return
    if a.cmd == "build7":
        build7(a)
        return
    if a.cmd == "evidence":
        report(evidence(a.models.split(","), a.run))
    else:
        {"build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
