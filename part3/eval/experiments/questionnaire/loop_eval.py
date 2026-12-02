"""Score run-4 loops offline: after each round, compile that model's approved answers so far (the same settings the
loop used) and score held-out gold spans; compare with the pool-based follow-ups and a fixed core at equal counts.

    python -m eval.experiments.questionnaire.loop_eval --loops outputs/questionnaire/runs/a4_<model>/out/loop/<model> ...
"""
from __future__ import annotations

import argparse
import collections
import json
from decimal import Decimal
from pathlib import Path

from eval.experiments.questionnaire import gold as G
from eval.experiments.questionnaire.analyze import held_readings, score_pack
from eval.experiments.questionnaire.answers import as_pack_answers
from eval.experiments.questionnaire.loop import REQUIRE
from frontend.questionnaire.pack import Pack

GROUPS = [("hi-en", "time"), ("hi-en", "amount"), ("ta-en", "time"), ("ta-en", "amount")]


def read_loop(d):
    qs = []
    with open(Path(d) / "questions.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            x = json.loads(line)
            if x.get("kind") == "agent_proposals":
                continue
            if x.get("meaning") and x["family"] == "amount":
                x["meaning"] = dict(x["meaning"], v=Decimal(x["meaning"]["v"]))
            qs.append(x)
    return qs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loops", nargs="+", required=True)
    p.add_argument("--run", default="outputs/questionnaire/answers", help="for the fallback readings")
    p.add_argument("--fallback", default="gemma4_e4b")
    p.add_argument("--fallback-fmt", default="I0")
    p.add_argument("--sets", default="validation,devr_hold")
    a = p.parse_args()
    held = {s: G.load(s) for s in a.sets.split(",")}
    fb = held_readings(a.run, a.fallback, a.fallback_fmt)
    for d in a.loops:
        qs = read_loop(d)
        model = qs[0]["model"]
        rounds = sorted({q["round"] for q in qs})
        trig = collections.Counter((q["trigger"], q["approved"]) for q in qs)
        print(f"\n## loop {model}: {len(qs)} questions, approved {sum(q['approved'] for q in qs)}")
        print("   by trigger (asked / approved): " + ", ".join(
            f"{t} {trig[(t, True)] + trig[(t, False)]}/{trig[(t, True)]}" for t in sorted({t for t, _ in trig})))
        for r in rounds:
            upto = [q for q in qs if q["round"] <= r]
            line = [f"r{r} asked {len(upto):4d}"]
            for s, gs in held.items():
                for pair, fam in GROUPS:
                    pk = Pack.build(as_pack_answers([q for q in upto if q["pair"] == pair and q["approved"]],
                                                    require=REQUIRE), min_precision=0.7, min_support=2)
                    sp = [g for g in gs if (g["pair"], g["family"]) == (pair, fam)]
                    res = score_pack(pk, sp, fallback=lambda g: fb.get(g["id"]))
                    n = res["n"]
                    line.append(f"{s[:3]} {pair[:2]} {fam[:4]} {100*res['correct']/n:4.1f}/{100*res['committed']/n:4.1f}"
                                f"/{100*res['correct_fb']/n:4.1f}")
            print("  " + " | ".join(line), flush=True)


if __name__ == "__main__":
    main()
