#!/usr/bin/env python3
"""With the earlier settings (--hindi-model phoneme --aggregate worst10) the package must reproduce the stored
output of the earlier package on PART_4_DS_full (pronunciation/validation/part4full_details.csv): the same score
(|diff| < 1e-6) and the same predicted_word on every clip, in the same order.
  python -m pronunciation.score --input_manifest ../PART_4_DS_full/inputs/manifest.csv --output_scores /tmp/s.csv \
      --details /tmp/d.csv --hindi-model phoneme --aggregate worst10
  python -m pronunciation.tests.check_against_stored --new /tmp/d.csv
"""
import argparse
from pathlib import Path

import pandas as pd

STORED = Path(__file__).resolve().parent.parent / "validation" / "part4full_details.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    old = pd.read_csv(STORED, dtype=str, keep_default_na=False).set_index("clip_id")
    new = pd.read_csv(ap.parse_args().new, dtype=str, keep_default_na=False).set_index("clip_id")
    if list(old.index) != list(new.index):
        raise SystemExit("REGRESSION FAILED: different clips or order")
    d = (old.score.astype(float) - new.score.astype(float)).abs()
    w = old.predicted_word != new.predicted_word
    print(f"{len(old)} clips: max |score diff| {d.max():.2e}; predicted_word differs on {int(w.sum())}")
    ok = d.max() < 1e-6 and not w.any()
    print("REGRESSION PASSED" if ok else "REGRESSION FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
