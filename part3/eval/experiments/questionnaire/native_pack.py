"""A native review sheet: pool and probe questions of one pair with the best model answer pre-filled. The reviewer
marks each row ok / edits the spoken words / says unknown; the filled sheet becomes approved answers (source native).

    python -m eval.experiments.questionnaire.native_pack build --pair hi-en --model sarvam --fmt I4 --n 60
    python -m eval.experiments.questionnaire.native_pack read outputs/questionnaire/native/hi-en_review.csv

Rows are chosen like the residual follow-up strategy (one per written shape, most frequent first) plus every probe of
the pair's native language; the reviewer never sees gold readings or the hand regex. Columns: id, family, written,
context, model_spoken, verdict (ok / edit / unknown / not_applicable), corrected_spoken, minutes (fill once, at the
end, in the first row).
"""
from __future__ import annotations

import argparse
import csv
import json

from eval.experiments.questionnaire.answers import load
from eval.experiments.questionnaire.items import POOL
from shared.paths import OUTPUTS

OUT = OUTPUTS / "questionnaire" / "native"


def build(a):
    native = a.pair[:2]
    ans = {x["key"]: x for x in load(a.run, a.model, sets={"pool", "probe"})}
    with open(POOL, encoding="utf-8") as _fh:
        meta = [json.loads(l) for l in _fh]
    rows, shapes = [], set()
    for q in sorted(meta, key=lambda q: -q["shape_count"]):
        if q["pair"] != a.pair or q["lang"] != native or q["shape"] in shapes:
            continue
        x = ans.get(f"pool|{a.fmt}|{q['qid']}")
        if not x or not x["parsed"] or not x["kind_ok"]:
            continue
        shapes.add(q["shape"])
        rows.append({"id": x["key"], "family": q["family"], "written": q["surface"], "context": q["text"][:200],
                         "model_spoken": x["spoken"]})
        if len(rows) >= a.n:
            break
    for k, x in ans.items():
        if k.startswith("probe|") and x["pair"] == a.pair and x["lang"] == native and x["parsed"]:
            rows.append({"id": k, "family": x["family"], "written": x["surface"], "context": "", "model_spoken": x["spoken"]})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{a.pair}_review.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "family", "written", "context", "model_spoken", "verdict",
                                          "corrected_spoken", "minutes"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, verdict="", corrected_spoken="", minutes=""))
    print(path, len(rows))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--pair", default="hi-en")
    b.add_argument("--model", default="sarvam")
    b.add_argument("--fmt", default="I2")
    b.add_argument("--n", type=int, default=60)
    b.add_argument("--run", default=str(OUTPUTS / "questionnaire" / "answers"))
    a = p.parse_args()
    {"build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
