#!/usr/bin/env python3
"""Check C: one-error AUC of the package output on T2 must equal the phase-3 numbers for the chosen ears at worst1
(Hindi IndicConformer 0.589, Tamil MMS 0.619; pronunciation_phase3_studies/results/sweep.csv)."""
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parent.parent
m = pd.read_csv(R / "pronunciation_audio_errors/data/manifest.csv", dtype=str, keep_default_na=False)
s = pd.read_csv(Path(__file__).resolve().parent / "results/t2_optionC.csv").set_index("clip_id").score
sw = pd.read_csv(R / "pronunciation_phase3_studies/results/sweep.csv")
m["score"] = m.clip_id.map(s)
for lang, ear in (("Hindi", "ic"), ("Tamil", "mms")):
    d = m[m.language == lang]
    a, b = d[d.audio_variant == "k0"].score.to_numpy(), d[d.audio_variant == "k1"].score.to_numpy()
    auc = ((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())
    want = sw[(sw.language == lang) & (sw.ear == ear) & (sw.frac == "worst") & (sw["min"] == 1)].T2.iloc[0]
    print(f"{lang}: package T2 one-error AUC {auc:.4f}  phase-3 {want:.4f}  {'OK' if abs(auc - want) < 1e-3 else 'MISMATCH'}")
