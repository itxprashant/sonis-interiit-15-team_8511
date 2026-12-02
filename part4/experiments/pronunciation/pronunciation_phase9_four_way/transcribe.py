#!/usr/bin/env python3
"""MMS round-trip baseline (baselines/pron_mms_roundtrip.py, the midterm baseline) on the D/T sets: transcribe every
distinct clip ONCE with the baseline's own Recogniser (facebook/mms-1b-all @ 3d33597e, greedy CTC), so the four-way
comparison (compare.py) can score each manifest row with the baseline's own cer() and predict_word().
Sets: D2, T1, T2, T4, D3 (manifests as in ../pronunciation_phase2_dump/dump.py). Kathbath word ID (KH, T5) is not
transcribed (audio lives in parquet; about 1 h more). Resumable: rows already in results/transcripts.csv are skipped.
  ../TTSCOMP/pronunciation/.venv/bin/python transcribe.py
"""
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "TTSCOMP"))
from baselines.pron_mms_roundtrip import Recogniser  # noqa: E402

SETS = {"D2": R / "pronunciation_data_v2/data/d2_manifest.csv", "T1": R / "pronunciation_baseline_unseen/data/manifest.csv",
        "T2": R / "pronunciation_audio_errors/data/manifest.csv", "T4": R / "pronunciation_data_v2/data/t4_manifest.csv",
        "D3": R / "pronunciation_data_v2/data/d3_manifest.csv"}
OUT = HERE / "results/transcripts.csv"
OUT.parent.mkdir(exist_ok=True)

todo = []
for s, p in SETS.items():
    m = pd.read_csv(p, dtype=str, keep_default_na=False)
    for lang, ap in m[["language", "audio_path"]].drop_duplicates().itertuples(index=False):
        todo.append(dict(set=s, language=lang, audio_path=ap, path=str((p.parent / ap).resolve())))
todo = pd.DataFrame(todo).drop_duplicates(["set", "language", "audio_path"]).sort_values(["language", "set", "audio_path"])
done = set()
if OUT.exists():
    d = pd.read_csv(OUT, dtype=str, keep_default_na=False)
    done = set(zip(d.set, d.language, d.audio_path))
todo = todo[[(a, b, c) not in done for a, b, c in zip(todo.set, todo.language, todo.audio_path)]]
print(f"{len(todo)} clips to transcribe ({len(done)} done)", flush=True)
rec, t0 = Recogniser("cpu"), time.time()
first = not OUT.exists()
for n, r in enumerate(todo.itertuples(index=False), 1):
    try:
        tr = rec.transcribe(r.path, r.language)
    except Exception as err:
        tr = f"__ERROR__ {type(err).__name__}"
    pd.DataFrame([dict(set=r.set, language=r.language, audio_path=r.audio_path, transcript=tr)]).to_csv(
        OUT, mode="a", header=first, index=False)
    first = False
    if n % 100 == 0:
        print(f"{n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
print("done", flush=True)
