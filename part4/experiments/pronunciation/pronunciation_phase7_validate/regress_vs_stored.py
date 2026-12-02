#!/usr/bin/env python3
"""Phase 7 check A5: with the earlier settings (--hindi-model phoneme --aggregate worst10) the option C package
reproduces the stored output of the earlier package on PART_4_DS_full (pronunciation/validation/part4full_details.csv,
committed on part4/final-best): same score (|diff| < 1e-6) and same predicted_word on every clip.
  python regress_vs_stored.py results/old_settings_details.csv
"""
import sys
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent
old = pd.read_csv(R / "TTSCOMP/pronunciation/validation/part4full_details.csv", dtype=str, keep_default_na=False).set_index("clip_id")
new = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False).set_index("clip_id")
assert list(old.index) == list(new.index), "different clips or order"
d = (old.score.astype(float) - new.score.astype(float)).abs()
w = old.predicted_word != new.predicted_word
print(f"{len(old)} clips: max |score diff| {d.max():.2e}; predicted_word differs on {int(w.sum())}; "
      f"engines {dict(new.engine.value_counts())}")
ok = d.max() < 1e-6 and not w.any()
print("REGRESSION PASSED" if ok else "REGRESSION FAILED")
sys.exit(0 if ok else 1)
