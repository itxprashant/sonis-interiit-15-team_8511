#!/usr/bin/env python3
"""Phase 7 check A4: the package's IndicConformerEngine computes exactly what the declared baseline computes
(baselines/pron_indicconformer_gop.py, the code whose GOPs were evaluated in phases 2-3), on every Hindi clip of
PART_4_DS_full: same number of checked sounds and the same clip score for mean, worst10 and worst1 (|diff| < 1e-6).
  ../TTSCOMP/pronunciation/.venv/bin/python equiv_ic_p4.py
"""
import sys
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "TTSCOMP"))
from baselines.pron_indicconformer_gop import IndicConformerCTC  # noqa: E402
from pronunciation.models import IndicConformerEngine  # noqa: E402

M = R / "PART_4_DS_full/inputs/manifest.csv"
man = pd.read_csv(M, dtype=str, keep_default_na=False)
man = man[man.language.str.lower().isin(["hindi", "hi"])]
base, eng = IndicConformerCTC(), IndicConformerEngine("Hindi")
bad = rows = 0
for r in man.itertuples(index=False):
    p = M.parent / r.audio_path
    try:
        b = {h: base.score(p, r.text, "Hindi", how=h)[:2] for h in ("mean", "worst10", "worst1")}
        e = {h: eng.score(p, r.text, how=h)[:2] for h in ("mean", "worst10", "worst1")}
    except Exception as err:
        print(f"{r.clip_id}: error {type(err).__name__}: {err}"); bad += 1; continue
    rows += 1
    for h in b:
        (bs, bn), (es, en) = b[h], e[h]
        same = (bs is None and es is None) or (bs is not None and es is not None and abs(bs - es) < 1e-6 and bn == en)
        if not same:
            bad += 1; print(f"MISMATCH {r.clip_id} {h}: baseline {bs} ({bn}) vs package {es} ({en})")
print(f"{rows} Hindi clips x 3 aggregations: " + ("ALL IDENTICAL" if bad == 0 else f"{bad} MISMATCHES"))
sys.exit(1 if bad else 0)
