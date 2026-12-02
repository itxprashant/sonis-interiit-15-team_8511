"""R1: can a model answer the rulebook's decision sheet (``docs/components/regex_new_language.md``, step 1)? The lexical questions of
the sheet, each with a reference taken from the rulebook's own declarations for Hindi and Tamil.

    records()                        prompt records (set "sheet") for job.py
    python -m eval.experiments.questionnaire.sheet --run outputs/questionnaire/answers --models sarvam,...

Each question asks for the spoken word(s) a voice agent uses, in the language's script, as JSON
{"answer": "...", "alternatives": ["..."]}. An answer counts when its answer or an alternative equals a reference
spelling (NFC, case-folded, spaces collapsed). References: ``rules/<lang>/language.star`` words, cue lists, the
language's numerals (cardinal, quantity, daypart, ordinal). Where the rulebook has one spelling, a model's valid synonym
is a miss here: mismatches are listed for review.
"""
from __future__ import annotations

import argparse
import collections
import json
import unicodedata

from eval.experiments.questionnaire.prompts import PAIR_NAME, SCRIPT, parse

# key, sheet row, question (the language name is filled in)
QUESTIONS = [
    ("decimal_point", "N5", "the word said for the decimal point when reading a number like 2.5"),
    ("range_to", "R1 / T6", "the word said between the two ends of a range, as in '5-7 days' or 'Rs 200-300'"),
    ("range_close", "T6", "the word that closes a time range, as in 'from 3 pm to 5 pm' ('... until')"),
    ("minus", "R2", "the word for minus before a negative number"),
    ("plus", "R2", "the word for plus"),
    ("and_", "D9", "the word for 'and' between two numbers, as in '2nd and 4th Saturday'"),
    ("percent", "Q5", "the word for percent after a number"),
    ("per_annum_pct", "Q6", "what is said after an interest rate written '8% p.a.' (per annum)"),
    ("per_annum_amount", "M8", "what is said after a salary written 'Rs 12 LPA' (per year)"),
    ("currency_major", "M2", "the word for rupees said after an amount"),
    ("currency_minor", "M2", "the word for paise (the minor unit of the rupee)"),
    ("clock_word", "T1", "the word said after the hour in a clock time (like English 'o'clock')"),
    ("night_word", "N11", "the word for night, as in '1 at night'"),
    ("date_noun", "D5", "the noun meaning 'date' said after a day number when no month is given (as in 'on the 5th')"),
    ("morning", "N11", "the word for the part of the day said before a morning clock time (as in '9 in the morning')"),
    ("evening", "N11", "the word for the part of the day said before an evening clock time (as in '6 in the evening')"),
    ("thousand", "N2", "the word for thousand"),
    ("lakh", "N2", "the word for lakh (100,000)"),
    ("crore", "N2", "the word for crore (10,000,000)"),
    ("one_and_half", "N6", "the single word for one and a half (1.5) as a quantity"),
    ("two_and_half", "N6", "the single word for two and a half (2.5) as a quantity"),
    ("half", "Q7", "the word for a half (1/2) on its own"),
    ("ordinal_5", "N8", "the ordinal 'fifth' (5th)"),
]
LANGS = {"hi-en": "hi", "ta-en": "ta"}


def records():
    out = []
    for pair, lang in LANGS.items():
        for key, _row, q in QUESTIONS:
            prompt = (f"You are helping build the speech front end of a {PAIR_NAME[pair]} voice agent.\n"
                      f"In {SCRIPT[lang].split(',')[0]}, what is {q}, as an agent would say it aloud?\n"
                      f"Write it in {SCRIPT[lang].split(', written in ')[1]}. If several are common, give the most common "
                      "as the answer and the others as alternatives.\n"
                      'Answer with one JSON object only: {"answer": "<word or words>", "alternatives": ["..."]}')
            out.append({"set": "sheet", "fmt": "S", "family": "sheet", "pair": pair, "lang": lang, "item": f"{pair}.{key}",
                            "surface": key, "key": f"sheet|S|{pair}.{key}", "n": 1, "temperature": 0.0, "prompt": prompt})
    return out


def references():
    """key -> lang -> set of accepted spellings, from the rulebook and the languages' numerals."""
    from frontend.common.reading.rulebook.loader import build
    from frontend.common.reading.verbalisers import hindi as HI
    from frontend.common.reading.verbalisers import tamil as TA
    rb = {L["code"]: L for L in build()["languages"]}
    ref = collections.defaultdict(dict)
    for lang, mod in (("hi", HI), ("ta", TA)):
        L = rb[lang]
        w = L.get("words", {})
        for k in ("decimal_point", "range_to", "range_close", "minus", "plus", "and_", "percent", "per_annum_pct",
                  "per_annum_amount", "currency_major", "currency_minor"):
            if w.get(k):
                ref[k][lang] = {w[k]}
        cues = L.get("cues", {})
        for k in ("clock_word", "night_word", "date_noun"):
            ref[k][lang] = {c for c in cues.get(k, []) if not any(ch in c for ch in "\\.?*+()[]|")}
        if lang == "hi":
            ref["morning"][lang], ref["evening"][lang] = {mod.daypart(9, "am")}, {mod.daypart(6, "pm")}
        else:
            ref["morning"][lang], ref["evening"][lang] = {mod.daypart(9).strip()}, {mod.daypart(18).strip()}
        ref["thousand"][lang] = {mod.cardinal(1000).split()[-1]}
        ref["lakh"][lang] = {mod.cardinal(100000).split()[-1]}
        ref["crore"][lang] = {mod.cardinal(10 ** 7).split()[-1]}
        ref["one_and_half"][lang] = {mod.quantity(1.5)[0]}
        ref["two_and_half"][lang] = {mod.quantity(2.5)[0]}
        ref["ordinal_5"][lang] = {mod.ordinal(5)}
    ref["half"]["hi"], ref["half"]["ta"] = {"आधा"}, {"அரை"}          # the fraction readers (rules/<lang>/FRACTION.star)
    return ref


def norm(s):
    return " ".join(unicodedata.normalize("NFC", str(s)).casefold().split())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="outputs/questionnaire/answers")
    p.add_argument("--models", required=True)
    a = p.parse_args()
    ref = references()
    print("references:", {k: {l: sorted(v) for l, v in d.items()} for k, d in ref.items()})
    for model in a.models.split(","):
        raw = {}
        with open(f"{a.run}/{model}/answers.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                x = json.loads(line)
                if x["key"].startswith("sheet|"):
                    raw[x["key"].split("|")[2]] = x["texts"][0]
        if not raw:
            continue
        tot = collections.Counter()
        miss = []
        for pair, lang in LANGS.items():
            for key, row, _q in QUESTIONS:
                if lang not in ref.get(key, {}):
                    continue
                obj = parse(raw.get(f"{pair}.{key}", "")) or {}
                got = [obj.get("answer")] + list(obj.get("alternatives") or [])
                got = [norm(g) for g in got if isinstance(g, str) and g.strip()]
                want = {norm(r) for r in ref[key][lang]}
                first = bool(got) and got[0] in want
                anyok = any(g in want for g in got)
                tot[(lang, "first")] += first
                tot[(lang, "any")] += anyok
                tot[(lang, "n")] += 1
                if not anyok:
                    miss.append((lang, row, key, got[:3], sorted(want)))
        print(f"\n## {model}: " + "  ".join(
            f"{lang}: answer {tot[(lang, 'first')]}/{tot[(lang, 'n')]}, answer or alternative {tot[(lang, 'any')]}/{tot[(lang, 'n')]}"
            for lang in ("hi", "ta")))
        for m in miss:
            print(f"   miss {m[0]} {m[1]:7s} {m[2]:16s} model {m[3]}  rulebook {m[4]}")


if __name__ == "__main__":
    main()
