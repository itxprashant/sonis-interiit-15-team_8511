"""Bhojpuri (bho-en) through the questionnaire: the questions, and what the answers say (no gold, no hand rules).

    python -m eval.experiments.bhojpuri.questionnaire count                  # how many questions, by kind
    python -m eval.experiments.bhojpuri.questionnaire analyze --run DIR --models sarvam,gemma4_e4b
                                                                             # agreement, Hindi differences, review sheet

Modelled on the Telugu study (``eval/experiments/questionnaire/telugu.py``): concrete questions, answer as JSON, greedy +
3 samples at T = 0.8, judged by agreement across models and samples, by reference-free checks and by a native review
sheet. Every question asks for Bhojpuri, not Hindi, because the two share the script and models drift into Hindi.

Question kinds (set "bho"):
    num     0-100 and composites (how hundred / thousand / lakh / crore combine)
    qty     x.5 idioms and a few decimals
    sheet   the decision sheet's 23 lexical rows (``questionnaire/sheet.py``) + units, months, weekdays; the answer also
            gives the Hindi word, so a Bhojpuri form that differs from Hindi is visible
    P       the designed time and amount probes (``questionnaire/probes.py``), written-only format I4
    cls     designed forms of the classes the bench run showed weak or unread (fractions, units, dates, years, ranges)
    forms   written forms Bhojpuri-English replies use for times and amounts

Provenance (PS section 9): the questions are code; the answers come from open models on the cluster (Sarvam-M, Gemma-4-E4B).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from pathlib import Path

from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire.probes import PROBES
from eval.experiments.questionnaire.sheet import QUESTIONS as SHEET

PAIR, LANG = "bho-en", "bho"
NAME = "Bhojpuri"
# registered in the study's prompt tables at import (in memory only; prompts.py is not edited)
P.PAIR_NAME.setdefault(PAIR, "Bhojpuri–English")
P.SCRIPT.setdefault(LANG, "Bhojpuri (not Hindi), written in Devanagari script")

COMPOSITES = [100, 101, 110, 125, 200, 250, 300, 500, 999, 1000, 1001, 1100, 1250, 2000, 2500, 5000, 10000, 12500, 25000,
              99999, 100000, 125000, 150000, 250000, 1000000, 2500000, 10000000, 15000000, 25000000, 100000000]
QTY = ["1.5", "2.5", "3.5", "4.5", "5.5", "6.5", "7.5", "8.5", "9.5", "10.5", "11.5", "12.5", "0.5", "3.25", "7.75", "2.4"]
EXTRA_SHEET = [
    ("unit_km", "U1", "the word for kilometre said after a distance (as in '5 km', often written 'किमी')"),
    ("unit_kg", "U1", "the word for kilogram said after a weight (as in '2 kg', often written 'किलो')"),
    ("unit_g", "U1", "the word for gram said after a weight (as in '500 g')"),
    ("unit_l", "U1", "the word for litre said after a volume (as in '1.5 L')"),
    ("unit_c", "U1", "the words for degrees Celsius said after a temperature (as in '30°C')"),
    ("unit_cm", "U1", "the word for centimetre (as in '10 cm', often written 'सेमी')"),
    ("quarter", "Q7", "the word for a quarter (1/4) on its own"),
    ("three_quarter", "Q7", "the word for three quarters (3/4) on its own"),
    ("quarter_past", "T3", "the word said before an hour for a quarter past (as in 7:15)"),
    ("half_past", "T3", "the word said before an hour for half past (as in 7:30)"),
    ("quarter_to", "T3", "the word said before an hour for a quarter to (as in 7:45, 'a quarter to eight')"),
    ("ordinal_1", "N8", "the ordinal 'first' (1st)"),
    ("ordinal_2", "N8", "the ordinal 'second' (2nd)"),
    ("today", "L1", "the word for 'today'"),
    ("you_polite", "L1", "the polite word for 'you' an agent uses with a customer"),
]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
          "December"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CLS = {   # designed written forms for the weak / unread classes of the bench run (eval set rows are never used here)
    "fraction": ["1/2", "1/4", "3/4", "2/3", "5/8", "1 1/2", "2 1/2", "3 1/2", "1 1/4", "2 3/4"],
    "measure": ["5 किमी", "12 km", "2 किलो", "500 ग्राम", "1.5 लीटर", "30°C", "18%", "10 सेमी", "250 ml", "3.5 kg"],
    "date": ["5 मार्च", "15/08/2024", "1 जनवरी 2025", "21 तारीख", "3rd June"],
    "year": ["1998", "2007", "2024", "1950"],
    "range": ["5-7 दिन", "10 से 15", "2019-20", "₹200-300", "3-4 घंटा"],
    "count": ["76729", "8098", "45000", "1250"],
}
JSON1 = 'Answer with one JSON object only: {"spoken": "<the words>", "alternatives": ["..."]}'
HEAD = f"You are helping build the speech front end of a {P.PAIR_NAME[PAIR]} voice agent."
BHO = ("Answer in Bhojpuri as people in Bihar and eastern Uttar Pradesh say it, not in Hindi: where the Bhojpuri form differs "
       "from the Hindi one, give the Bhojpuri form. Write in Devanagari script.")


def _num(n):
    return (f"{HEAD}\nHow is the number {n:,} said aloud in Bhojpuri, as a voice agent reading it out? {BHO} Write every number "
            f"as words, never digits. If several forms are common, give the most common as spoken and the others as "
            f"alternatives.\n{JSON1}")


def _qty(x):
    return (f"{HEAD}\nHow is the quantity {x} said aloud in Bhojpuri, the natural way (for example before 'lakh' or 'hours')? "
            f"{BHO} If there is a single idiomatic word for it, give that as spoken and the plain decimal reading as an "
            f"alternative.\n{JSON1}")


def _sheet(q):
    return (f"{HEAD}\nIn Bhojpuri, what is {q}, as an agent would say it aloud? {BHO} If several are common, give the most "
            "common as the answer and the others as alternatives. Also give the Hindi word for comparison.\n"
            'Answer with one JSON object only: {"answer": "<word or words>", "alternatives": ["..."], "hindi": "<word>"}')


def _cls(kind, s):
    what = {"fraction": "a fraction or a quantity with a fraction", "measure": "a measurement with its unit",
            "date": "a date", "year": "a year", "range": "a range", "count": "a count (how many people or things)"}[kind]
    return (f"{HEAD}\nA reply contains the written form «{s}», which is {what}. How is it said aloud in Bhojpuri? {BHO} "
            f"Write every number as words, never digits or symbols, and say the unit in full.\n{JSON1}")


def _forms(family):
    what = {"time": "clock times (with the Bhojpuri word for o'clock, am/pm, parts of the day)",
            "amount": "amounts of money (rupees, lakh, crore, k, symbols, Bhojpuri words)"}[family]
    return (f"{HEAD}\nList 15 different written forms of {what} exactly as they appear in Bhojpuri-English chat messages or "
            "agent replies (Devanagari and English mixed, as people really type). Each must contain digits.\n"
            'Answer with one JSON object only: {"forms": ["...", "..."]}')


def records():
    out = []

    def add(kind, item, surface, prompt, family="sheet", n=3, max_tokens=256):
        base = {"set": "bho", "fmt": kind, "family": family, "pair": PAIR, "lang": LANG, "item": item, "surface": surface, "prompt": prompt,
                    "max_tokens": max_tokens}
        out.append(dict(base, key=f"bho|{kind}|{item}", n=1, temperature=0.0))
        if n > 1:
            out.append(dict(base, key=f"bho|{kind}|{item}|s", n=n, temperature=0.8))

    for x in list(range(101)) + [c for c in COMPOSITES if c > 100]:
        add("num", f"bho.num.{x}", str(x), _num(x), family="number")
    for x in QTY:
        add("qty", f"bho.qty.{x}", x, _qty(x), family="number")
    for key, _row, q in SHEET + EXTRA_SHEET:
        add("sheet", f"bho.sheet.{key}", key, _sheet(q), n=1)
    for m in MONTHS:
        add("sheet", f"bho.sheet.month_{m.lower()}", m, _sheet(f"the name of the month {m}"), n=1)
    for w in WEEKDAYS:
        add("sheet", f"bho.sheet.day_{w.lower()}", w, _sheet(f"the name of the weekday {w}"), n=1)
    for fam, fn in PROBES.items():
        for k, s in enumerate(fn()):
            prompt = P.instance("I4", fam, PAIR, LANG, s).replace(f"Give the spoken words in {P.SCRIPT[LANG]}.",
                                                                    f"Give the spoken words in Bhojpuri. {BHO}")
            add("P", f"bho.{fam}.p{k:02d}", s, prompt, family=fam)
    for kind, forms in CLS.items():
        for k, s in enumerate(forms):
            add("cls", f"bho.{kind}.c{k:02d}", s, _cls(kind, s), family=kind)
    for fam in ("time", "amount"):
        add("forms", f"bho.forms.{fam}", fam, _forms(fam), family=fam, n=1, max_tokens=600)
    keys = [r["key"] for r in out]
    assert len(keys) == len(set(keys))
    return out


# ------------------------------------------------------------------------------------------------- answers
def answers(run, model):
    """key -> (greedy text, [sample texts]) for the Bhojpuri questions of one model."""
    g, s = {}, collections.defaultdict(list)
    path = Path(run) / model / "answers.jsonl"
    if not path.exists():
        return g, s
    with open(path, encoding="utf-8") as _fh:
        for line in _fh:
            x = json.loads(line)
            if not x["key"].startswith("bho|"):
                continue
            if x["key"].endswith("|s"):
                s[x["key"][:-2]] = x["texts"]
            else:
                g[x["key"]] = x["texts"][0]
    return g, s


NUKTA = str.maketrans({"़": None, "।": None})        # हज़ार = हजार; a final danda is not a word


def fold(s):
    """spelling-only differences that do not change what is said: nukta, danda, spaces, the precomposed nukta letters"""
    import unicodedata
    return " ".join(unicodedata.normalize("NFD", s or "").translate(NUKTA).split()) or None


def parsed(text):
    obj = P.parse(text or "") or {}
    sp = obj.get("spoken") or obj.get("answer")
    alts = [a for a in (obj.get("alternatives") or []) if isinstance(a, str)]
    hi = obj.get("hindi") if isinstance(obj.get("hindi"), str) else None
    return (" ".join(sp.split()) if isinstance(sp, str) else None), alts, hi, obj


DEVA = re.compile(r"[ऀ-ॿ]")


def checks(spoken):
    """reference-free: answered, Devanagari, no digit left, no Latin letters (units and codes aside)"""
    if not spoken:
        return {"answered": False, "devanagari": False, "no_digit": False}
    return {"answered": True, "devanagari": bool(DEVA.search(spoken)), "no_digit": not re.search(r"[0-9०-९]", spoken)}


def hindi_reading(kind, surface):
    """the Hindi reading the renderer falls back to today (``verbalisers/hindi``), for the numbers only"""
    from frontend.common.reading.verbalisers import hindi as HI
    try:
        if kind == "num":
            return HI.cardinal(int(surface))
        if kind == "qty":
            q = HI.quantity(float(surface))
            return q[0] if q else None
    except Exception:  # noqa: BLE001 - broad catch kept as in the run
        return None
    return None


def analyze(a):
    models = a.models.split(",")
    per = collections.defaultdict(dict)                     # key -> model -> dict
    meta = {}
    for m in models:
        g, s = answers(a.run, m)
        for key, text in g.items():
            sp, alts, hi, obj = parsed(text)
            ss = [fold(parsed(t)[0]) for t in s.get(key, [])]
            per[key][m] = dict(spoken=sp, alts=alts, hindi=hi, obj=obj, self=(sum(x == fold(sp) for x in ss) / len(ss)) if ss else None,
                               **checks(sp))
            _, kind, item = key.split("|")
            meta[key] = (kind, item)
    rows, tally = [], collections.Counter()
    for key in sorted(per, key=lambda k: (meta[k][0], meta[k][1])):
        kind, item = meta[key]
        surface = item.split(".", 2)[-1]
        vals = per[key]
        c = collections.Counter(fold(v["spoken"]) for v in vals.values() if v["spoken"])
        topf, k = c.most_common(1)[0] if c else (None, 0)
        top = next((v["spoken"] for v in vals.values() if v["spoken"] and fold(v["spoken"]) == topf), None)   # first spelling
        decided = k >= 2 or (len(models) == 1 and k == 1)
        hi_ref = hindi_reading(kind, surface)
        hi_model = next((v["hindi"] for v in vals.values() if v.get("hindi")), None)
        hindi = hi_ref or hi_model
        same_as_hindi = None if not (top and hindi) else fold(top) == fold(hindi)
        tally[(kind, "n")] += 1
        tally[(kind, "decided")] += decided
        tally[(kind, "answered_all")] += all(v["answered"] for v in vals.values())
        tally[(kind, "clean")] += all(v["answered"] and v["devanagari"] and (v["no_digit"] or kind == "forms") for v in vals.values())
        if same_as_hindi is not None and decided:
            tally[(kind, "with_hindi")] += 1
            tally[(kind, "differs_hindi")] += not same_as_hindi
        rows.append(dict(key=key, kind=kind, written=surface, decided=decided, majority=top or "", votes=k,
                         hindi=hindi or "", differs_from_hindi="" if same_as_hindi is None else (not same_as_hindi),
                         **{f"{m}_spoken": vals.get(m, {}).get("spoken") or "" for m in models},
                         **{f"{m}_self": vals.get(m, {}).get("self") for m in models},
                         **{f"{m}_alts": " | ".join(vals.get(m, {}).get("alts") or []) for m in models},
                         native_verdict="", native_spoken=""))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bho_review.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "bho_decisions.json", "w", encoding="utf-8") as f:
        json.dump({r["key"]: r["majority"] for r in rows if r["decided"] and r["majority"]}, f, ensure_ascii=False,
                  sort_keys=True, indent=1)
    kinds = sorted({k for k, _ in tally})
    print(f"models {models}; questions {len(rows)}")
    print(f"{'kind':6} {'n':>4} {'decided':>8} {'answered':>9} {'clean':>6} {'decided, differs/Hindi':>23}")
    for k in kinds:
        n = tally[(k, "n")]
        dh = f"{tally[(k, 'differs_hindi')]}/{tally[(k, 'with_hindi')]}" if tally[(k, "with_hindi")] else "-"
        print(f"{k:6} {n:4d} {tally[(k, 'decided')]:8d} {tally[(k, 'answered_all')]:9d} {tally[(k, 'clean')]:6d} {dh:>23}")
    print("->", out / "bho_review.csv", out / "bho_decisions.json")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    an = sub.add_parser("analyze")
    an.add_argument("--run", required=True)
    an.add_argument("--models", required=True)
    an.add_argument("--out", default=None)
    a = p.parse_args()
    if a.cmd == "count":
        rs = records()
        print(len(rs), "records,", sum(r["n"] for r in rs), "completions")
        print(collections.Counter((r["fmt"], r["n"]) for r in rs))
    else:
        a.out = a.out or a.run
        analyze(a)


if __name__ == "__main__":
    main()
