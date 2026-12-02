#!/usr/bin/env python3
"""Phase 7 check A: the package's new IndicConformerEngine equals the declared baseline's IndicConformerCTC and the
phase-2 dump on the same clips.
  1. engine.score(how="mean")   == baseline score(how="mean")          (same model, tokenizer, GOP)
  2. engine.score(how="worst10")== baseline score(how="worst10")
  3. engine.score(how="worst1") == min sigmoid(GOP) of the phase-2 dump for that clip (what phase 3 evaluated)
On the first 15 Hindi T2 clips (k0, k1, k3 of 5 sentences).
  ../TTSCOMP/pronunciation/.venv/bin/python equiv_ic.py   (run from this folder)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "TTSCOMP"))
from baselines.pron_indicconformer_gop import IndicConformerCTC  # noqa: E402
from pronunciation.models import IndicConformerEngine  # noqa: E402

T2 = R / "pronunciation_audio_errors/data/manifest.csv"
man = pd.read_csv(T2, dtype=str, keep_default_na=False)
man = man[man.language == "Hindi"].sort_values("audio_path", kind="stable").head(15)
dump = pd.read_csv(R / "pronunciation_phase2_dump/results/ic_Hindi_sounds.csv.gz")
dump = dump[dump.set == "T2"]
base, eng = IndicConformerCTC(), IndicConformerEngine("Hindi")
bad = 0
for r in man.itertuples(index=False):
    p = (T2.parent / r.audio_path).resolve()
    bm, _, _ = base.score(p, r.text, "Hindi", how="mean")
    b10, _, _ = base.score(p, r.text, "Hindi", how="worst10")
    em, n, _ = eng.score(p, r.text, how="mean")
    e10, _, _ = eng.score(p, r.text, how="worst10")
    e1, _, ex = eng.score(p, r.text, how="worst1", explain=True)
    g = dump[dump.clip_id == r.clip_id].gop.to_numpy()
    d1 = float(np.min(1 / (1 + np.exp(-g))))
    ok = abs(bm - em) < 1e-6 and abs(b10 - e10) < 1e-6 and abs(d1 - e1) < 1e-6 and n == len(g)
    bad += not ok
    print(f"{r.clip_id:24} mean {em:.6f}/{bm:.6f}  w10 {e10:.6f}/{b10:.6f}  worst1 {e1:.6f}/dump {d1:.6f}  "
          f"n {n}/{len(g)}  flags {len(ex)}  {'OK' if ok else 'MISMATCH'}", flush=True)
print("ALL OK" if bad == 0 else f"{bad} MISMATCHES")
