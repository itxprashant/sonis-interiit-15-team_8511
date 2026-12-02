#!/usr/bin/env python3
"""The fixed baseline must reproduce the midterm baseline (pronunciation_baseline/) on PART_4_DS:
the same scores, and the same decisions with the word written instead of the column name.
  python -m baselines.tests.check_regression --new baselines/validation/part4ds_scores.csv \
      --manifest ../PART_4_DS/inputs/manifest.csv
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    man = pd.read_csv(a.manifest, dtype=str, keep_default_na=False).set_index("clip_id")
    old = pd.read_csv("pronunciation_baseline/baseline_pronunciation_scores.csv", dtype=str,
                      keep_default_na=False).set_index("clip_id")
    new = pd.read_csv(a.new, dtype=str, keep_default_na=False).set_index("clip_id").loc[old.index]
    diff = np.abs(new.score.astype(float) - old.score.astype(float))
    mapped = [man.target_word[c] if w == "target_word" else man.contrast[c] if w == "contrast" else w
              for c, w in old.predicted_word.items()]
    words_ok = (new.predicted_word.values == np.array(mapped))
    print(f"{len(old)} clips; max |score difference| {diff.max():.2e}; "
          f"predicted_word equal after mapping column names to words: {words_ok.sum()}/{len(old)}")
    bad = int((diff > 1e-5).sum()) + int((~words_ok).sum())
    print("REGRESSION PASSED" if bad == 0 else f"REGRESSION FAILED ({bad} mismatches)")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
