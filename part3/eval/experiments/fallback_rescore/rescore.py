"""Rescore saved fallback-reader outputs (frontend/experiments/escalation/lora/evaluate.py) on the holy spans with the holy Judge.

    python -m eval.experiments.fallback_rescore.rescore [--dir outputs/escalation/rescore]

No GPU and no model: it reads <dir>/<model>.json (eval_lora.json of a run) and <dir>/test_holy.jsonl (data3 of the LoRA bundle).
The hand-added readings cover test-split facts only, so validation is scored without them. Decide on validation.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import eval.scoring.text as T
from eval.runner.score import Judge
from shared.paths import EVAL, OUTPUTS


def facts():
    """-> {(item id, surface): (fact, reviewed readings, split)}"""
    extra = json.loads((EVAL / "experiments/scorer_audit/extra_readings.json").read_text(encoding="utf8"))
    out = {}
    for line in (EVAL / "data/clean/final.jsonl").read_text(encoding="utf8").splitlines():
        it = json.loads(line)
        for k, f in enumerate(it["facts"]):
            out.setdefault((it["id"], f["surface"]), (f, extra.get(f"{it['id']}#{k}", {}).get("add", []), it["split"]))
    return out


def strip(s):
    return " ".join(s.strip(" ,.;:()").split())


def find(F, by_item, item, span):
    """the fact of this span: same surface, else same without edge punctuation, else one surface inside the other"""
    if (item, span) in F: return F[(item, span)]
    fs = by_item.get(item, [])
    return next((F[(item, f)] for f in fs if strip(f) == strip(span)), None) or next((F[(item, f)] for f in fs if strip(f) in strip(span) or strip(span) in strip(f)), ({}, [], "unmatched"))


def ending_only(reading, accepted):
    """the reading is an accepted one that lost only the case ending of its last word (4 மணிக்கு -> நான்கு மணி)"""
    return any(len(reading.split()) == len(a.split()) and T.appears_in(reading, a) for a in accepted)


def score(J, rows, spans, F):
    out, by_item = [], collections.defaultdict(list)
    for i, f in F: by_item[i].append(f)
    for r in rows:
        h = spans[r["id"]]; item = r["id"].rsplit(":", 1)[0]; reading = (r["reading"] or "").strip()
        fact, extra, split = find(F, by_item, item, r["span"])
        readings = list(dict.fromkeys(list(h["accepted"]) + list(fact.get("readings", [])) + list(extra)))
        span = {"cls": r["tag"], "readings": readings, "forbidden": fact.get("forbidden", h.get("forbidden", []))}
        said, bad = J.strict(span, reading) if reading else (False, False)
        pair_ta = r["pair"] == "ta-en"
        out.append(dict(r, split=split, judge=said and not bad, ending=bool(reading) and not (said and not bad) and pair_ta and ending_only(reading, readings) and not bad,
                        value=J.value(dict(fact, cls=r["tag"]), reading) if fact and reading else None, empty=not reading))
    return out


def table(name, S):
    n = len(S) or 1
    pct = lambda k: round(100 * k / n, 1)
    judge = sum(s["judge"] for s in S); ending = sum(s["ending"] for s in S)
    return {"model": name, "n": len(S), "exact": pct(sum(bool(s["ok"]) for s in S)), "judge": pct(judge), "judge_ending": pct(judge + ending),
                "wrong": len(S) - judge - ending, "value_wrong": sum(s["value"] is False and not (s["judge"] or s["ending"]) for s in S),
                "empty": sum(s["empty"] for s in S)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", type=Path, default=OUTPUTS / "escalation/rescore"); a = ap.parse_args()
    T.CONVENTIONS = True
    J, F = Judge(), facts()
    spans = {h["id"]: h for h in map(json.loads, (a.dir / "test_holy.jsonl").read_text(encoding="utf8").splitlines())}
    res, keep = [], {}
    for p in sorted(a.dir.glob("*.json")):
        if p.name == "rescore.json": continue
        S = score(J, json.loads(p.read_text(encoding="utf8"))["sets"]["test_holy"]["rows"], spans, F)
        keep[p.stem] = S
        for sel, q in [("all", S), ("validation", [s for s in S if s["split"] == "validation"]), ("test", [s for s in S if s["split"] == "test"]),
                       ("hi-en", [s for s in S if s["pair"] == "hi-en"]), ("ta-en", [s for s in S if s["pair"] == "ta-en"]),
                       *[(t, [s for s in S if s["tag"] == t]) for t in ("MONEY", "DATETIME", "RANGE")]]:
            res.append(dict(slice=sel, **table(p.stem, q)))
    print(collections.Counter(s["split"] for s in next(iter(keep.values()))))
    for row in res: print(row)
    (a.dir / "rescore.json").write_text(json.dumps({"summary": res, "rows": keep}, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
