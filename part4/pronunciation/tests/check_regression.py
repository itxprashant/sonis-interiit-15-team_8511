#!/usr/bin/env python3
"""The package must reproduce the validated experiment outputs on PART_4_DS_full:
  Hindi rows: ../pronunciation_phoneme_hindi/results/part4full_phon.csv   (xnpx phonemes, Nov 2)
  Tamil rows: ../pronunciation_scorer/validation/part4ds_scores.csv       (MMS letters, Oct 31; TTS rows)
Scores must agree to 1e-4 (CPU float32; the stored runs used the same versions).
predicted_word may differ only where the old scripts answered "unclear" (word not found, or the two
texts identical for the model): the package answers the word written in the text instead.

  python -m pronunciation.tests.check_regression --new pronunciation/validation/part4full_details.csv
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, help="details.csv of the package run on PART_4_DS_full")
    new = pd.read_csv(ap.parse_args().new, dtype=str, keep_default_na=False).set_index("clip_id")
    hi = pd.read_csv("pronunciation_phoneme_hindi/results/part4full_phon.csv", dtype=str, keep_default_na=False)
    ta = pd.read_csv("pronunciation_scorer/validation/part4ds_scores.csv", dtype=str, keep_default_na=False)
    ta = ta[ta.clip_id.map(new.language) == "Tamil"]
    bad = 0
    for name, old in (("Hindi phonemes", hi), ("Tamil letters", ta)):
        old = old.set_index("clip_id")
        n = new.loc[old.index]
        diff = np.abs(n.score.astype(float) - old.score.astype(float))
        word_diff = old.predicted_word != n.predicted_word
        allowed = word_diff & (old.predicted_word == "unclear")
        print(f"{name}: {len(old)} clips; max |score difference| {diff.max():.2e}; "
              f"predicted_word differs on {word_diff.sum()} ({allowed.sum()} were 'unclear' before)")
        for c in old.index[word_diff]:
            print(f"   {c}: old {old.predicted_word[c]!r} -> new {n.predicted_word[c]!r} ({n.word_method[c]})")
        bad += int((diff > 1e-4).sum()) + int((word_diff & ~allowed).sum())
        if (diff > 1e-4).any():
            print("   score mismatches:", list(old.index[diff > 1e-4][:10]))
    print("REGRESSION PASSED" if bad == 0 else f"REGRESSION FAILED ({bad} mismatches)")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
