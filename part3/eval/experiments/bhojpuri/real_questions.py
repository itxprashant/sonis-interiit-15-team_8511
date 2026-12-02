"""Round 2: questions from real Bhojpuri sentences (pool: ``real_text.py build``), and the answers scored against the real reading.

    python -m eval.experiments.bhojpuri.real_questions build               # -> outputs/bhojpuri/questionnaire/real/real_records.jsonl
    python -m eval.experiments.bhojpuri.real_questions score --run DIR --models sarvam,gemma4_e4b

Each question shows a REAL Bhojpuri sentence with one numeral phrase written as digits (the digit form is derived, the sentence and the
reading are the transcriber's). Only the "asked" half is asked; the "heldout" half stays unread for scoring rules later.
The real reading of a form is the most frequent spoken form of that written surface in the corpus: a human-written reference.
Provenance (PS section 9): the sentences are a licensed human-written corpus; the answers come from open models; this file is code.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
from pathlib import Path

from eval.experiments.bhojpuri.questionnaire import BHO, HEAD, LANG, PAIR, fold, parsed
from shared.paths import outputs_for

OUT = outputs_for("bhojpuri") / "questionnaire" / "real"
WHAT = {"time": "a time of day", "amount": "an amount of money", "count": "a count of things (how many)",
        "duration": "a length of time", "qty": "a quantity"}
JSON1 = 'Answer with one JSON object only: {"spoken": "<the words for the marked form only>", "alternatives": ["..."]}'


def prompt(r):
    s = r["surface"]
    text = r["sentence_written"]
    i = text.find(s)
    marked = text if i < 0 else text[:i] + "«" + s + "»" + text[i + len(s):]
    return (f"{HEAD}\nAn agent reply contains the written form «{s}»:\n\n{marked}\n\n"
            f"In this reply, «{s}» is {WHAT[r['family']]}. How is it said aloud in Bhojpuri? {BHO}\n"
            f"Say exactly the marked form, including any word that is part of it (for example the word after the number), "
            f"and say nothing outside it. Write every number as words, never digits or symbols.\n{JSON1}")


def build(_a=None):
    with open(OUT / "real_pool.jsonl", encoding="utf-8") as _fh:
        pool = [json.loads(l) for l in _fh]
    recs = []
    for k, r in enumerate(x for x in pool if x["half"] == "asked"):
        item = f"{r['family']}.{k:03d}"
        base = {"set": "bhoR", "fmt": "R", "family": r["family"], "pair": PAIR, "lang": LANG, "item": item, "surface": r["surface"],
                    "prompt": prompt(r), "max_tokens": 200}
        recs.append(dict(base, key=f"bhoR|R|{item}", n=1, temperature=0.0))
        recs.append(dict(base, key=f"bhoR|R|{item}|s", n=3, temperature=0.8))
    with open(OUT / "real_records.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(len(recs), "records,", len(recs) // 2, "questions ->", OUT / "real_records.jsonl")


def records_from_file(path=None):
    return [json.loads(l) for l in open(path or os.environ["BHO_RECORDS_FILE"], encoding="utf-8")]


def real_forms(pool_row):
    """accepted real readings: every spoken variant seen for the written form, folded"""
    return {fold(v) for v in pool_row["spoken_variants"]}


def score(a):
    with open(OUT / "real_pool.jsonl", encoding="utf-8") as _fh:
        pool = [json.loads(l) for l in _fh if '"half": "asked"' in l]
    by_item = {f"{r['family']}.{k:03d}": r for k, r in enumerate(pool)}
    rows, tot = [], collections.Counter()
    models = a.models.split(",")
    for m in models:
        path = Path(a.run) / m / "answers.jsonl"
        ans = {}
        with open(path, encoding="utf-8") as _fh:
            for line in _fh:
                x = json.loads(line)
                if x["key"].startswith("bhoR|"):
                    ans[x["key"]] = x["texts"]
        for item, r in by_item.items():
            g = ans.get(f"bhoR|R|{item}", [None])[0]
            sp, alts, _, _ = parsed(g)
            samples = [fold(parsed(t)[0]) for t in ans.get(f"bhoR|R|{item}|s", [])]
            real = real_forms(r)
            fold(r["spoken_real"])
            ok = bool(sp) and fold(sp) in real
            ok_alt = ok or any(fold(x) in real for x in alts)
            r["spoken_real"].split()
            rows.append({"model": m, "family": r["family"], "written": r["surface"], "real": r["spoken_real"], "real_n": r["n_real"],
                             "answer": sp or "", "alts": " | ".join(alts), "match": ok, "match_or_alt": ok_alt,
                             "self_consistency": (sum(s == fold(sp) for s in samples) / len(samples)) if samples and sp else None,
                             "variants": json.dumps(r["spoken_variants"], ensure_ascii=False), "sentence": r["sentence_written"],
                             "district": r["district"]})
            tot[(m, r["family"], "n")] += 1
            tot[(m, r["family"], "match")] += ok
            tot[(m, r["family"], "alt")] += ok_alt
    out = Path(a.out or a.run)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "real_scores.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{'model':11} {'family':9} {'n':>3} {'= real':>7} {'= real or alt':>14}")
    for m in models:
        for fam in sorted({r['family'] for r in rows}):
            n = tot[(m, fam, "n")]
            print(f"{m:11} {fam:9} {n:3d} {tot[(m, fam, 'match')]:3d} ({100*tot[(m, fam, 'match')]/n:3.0f}%) {tot[(m, fam, 'alt')]:5d} ({100*tot[(m, fam, 'alt')]/n:3.0f}%)")
    print("->", out / "real_scores.csv")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--models", required=True)
    s.add_argument("--out", default=None)
    a = p.parse_args()
    {"build": build, "score": score}[a.cmd](a)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()
