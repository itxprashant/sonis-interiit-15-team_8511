#!/usr/bin/env python3
"""Check the scorer's output on the stress manifest against the output contract.
  python -m pronunciation.tests.check_stress --dir pronunciation/validation/stress
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    d = Path(ap.parse_args().dir)
    man = pd.read_csv(d / "inputs/manifest.csv", dtype=str, keep_default_na=False)
    exp = pd.read_csv(d / "expect.csv", dtype=str)
    out = pd.read_csv(d / "scores.csv", dtype=str, keep_default_na=False)
    det = pd.read_csv(d / "details.csv", dtype=str, keep_default_na=False)
    info = json.loads((d / "scores.run_info.json").read_text())
    problems = []
    if list(out.columns) != ["clip_id", "criterion", "score", "predicted_word"]:
        problems.append(f"columns {list(out.columns)}")
    if list(out.clip_id) != list(man.clip_id):
        problems.append("rows missing or out of order")
    for (i, o), (_, m), (_, e), (_, x) in zip(out.iterrows(), man.iterrows(), exp.iterrows(), det.iterrows()):
        try:
            ok = math.isfinite(float(o.score))
        except ValueError:
            ok = False
        if not ok:
            problems.append(f"{o.clip_id}: score {o.score!r}")
        pair = bool(m.target_word.strip() or m.contrast.strip())
        if pair and o.predicted_word not in (m.target_word, m.contrast):
            problems.append(f"{o.clip_id}: predicted_word {o.predicted_word!r} not a manifest word")
        if not pair and o.predicted_word:
            problems.append(f"{o.clip_id}: predicted_word on a non-pair row")
        fb = x.status != "ok"
        if e.expect == "ok" and fb:
            problems.append(f"{o.clip_id}: expected a real score, got {x.status}")
        if e.expect == "fallback" and not fb:
            problems.append(f"{o.clip_id}: expected a fallback")
        print(f"{o.clip_id:16} {float(o.score):.4f}  {o.predicted_word:10} {x.engine:14} {x.word_method:22} {x.status[:60]}")
    print(f"\n{len(info['fallbacks'])} fallbacks; neutral by language {info['neutral_by_language']}")
    print("PROBLEMS:\n  " + "\n  ".join(problems) if problems else "ALL CONTRACT CHECKS PASSED")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
