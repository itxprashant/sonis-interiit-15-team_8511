#!/usr/bin/env python3
"""Check B4: one-error AUC of the frozen package on the rebuilt T2 must equal the numbers recorded before the loss
(phase 3 sweep, ears at worst/min1: Hindi IndicConformer 0.589, Tamil MMS 0.619; printed_results/ in recalled_docs).
Tolerance 0.0005 (the recorded values are rounded to 3 decimals)."""
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent
m = pd.read_csv(H / "../pronunciation_audio_errors/data/manifest.csv", dtype=str, keep_default_na=False)
s = pd.read_csv(H / "results/t2_optionC.csv").set_index("clip_id").score
m["score"] = m.clip_id.map(s)
ok = True
for lang, want in (("Hindi", 0.589), ("Tamil", 0.619)):
    d = m[m.language == lang]
    a, b = d[d.audio_variant == "k0"].score.to_numpy(), d[d.audio_variant == "k1"].score.to_numpy()
    auc = ((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())
    good = abs(auc - want) <= 0.0005
    ok &= good
    print(f"{lang}: package T2 one-error AUC {auc:.4f}  recorded {want:.3f}  {'OK' if good else 'MISMATCH'}")
print("B4 PASSED" if ok else "B4 FAILED")
