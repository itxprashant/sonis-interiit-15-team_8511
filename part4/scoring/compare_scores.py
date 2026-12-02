"""Compare a Part 4 score CSV with a reference one (for example a re-run against scoring/validation/).

    python -m scoring.compare_scores --scores outputs/part4/system/part4_scores.csv \\
        --reference scoring/validation/partfour_system_scores.csv [--rel_tol 0.02] [--abs_tol 1e-4]

Both files use the output contract (clip_id,criterion,score,predicted_word). Rows are matched on (clip_id, criterion).
A score matches when |a - b| <= abs_tol or |a - b| <= rel_tol * |b| (the judges count a re-run within 2% relative as a
match); predicted_word must be equal. Prints the largest differences per criterion and exits 0 when every row matches
and both files hold the same rows, 1 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def load(path: Path) -> dict[tuple[str, str], dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {(r["clip_id"], r["criterion"]): r for r in csv.DictReader(f)}


def compare(scores: dict, ref: dict, rel_tol: float = 0.02, abs_tol: float = 1e-4) -> dict:
    out = {"missing": sorted(set(ref) - set(scores)), "extra": sorted(set(scores) - set(ref)), "criteria": {}}
    for key in sorted(set(ref) & set(scores)):
        a, b = float(scores[key]["score"]), float(ref[key]["score"])
        c = out["criteria"].setdefault(key[1], {"rows": 0, "max_abs_diff": 0.0, "score_mismatch": [], "word_mismatch": []})
        c["rows"] += 1
        d = abs(a - b)
        c["max_abs_diff"] = max(c["max_abs_diff"], d)
        if not (d <= abs_tol or d <= rel_tol * abs(b)):
            c["score_mismatch"].append(key[0])
        if (scores[key].get("predicted_word") or "") != (ref[key].get("predicted_word") or ""):
            c["word_mismatch"].append(key[0])
    out["ok"] = not out["missing"] and not out["extra"] and all(
        not c["score_mismatch"] and not c["word_mismatch"] for c in out["criteria"].values())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--rel_tol", type=float, default=0.02)
    ap.add_argument("--abs_tol", type=float, default=1e-4)
    a = ap.parse_args(argv)
    res = compare(load(a.scores), load(a.reference), a.rel_tol, a.abs_tol)
    print(f"{a.scores.name} vs {a.reference.name} (rel_tol {a.rel_tol}, abs_tol {a.abs_tol})")
    for crit, c in res["criteria"].items():
        print(f"  {crit:18s} rows {c['rows']:4d}  max |diff| {c['max_abs_diff']:.6g}  score mismatches "
              f"{len(c['score_mismatch'])}  predicted_word mismatches {len(c['word_mismatch'])}"
              + (f"  e.g. {', '.join((c['score_mismatch'] + c['word_mismatch'])[:3])}"
                 if c["score_mismatch"] or c["word_mismatch"] else ""))
    if res["missing"] or res["extra"]:
        print(f"  rows only in the reference: {len(res['missing'])}; only in the scores: {len(res['extra'])}")
    print("RESULT: " + ("MATCH" if res["ok"] else "DIFFERENT"))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
