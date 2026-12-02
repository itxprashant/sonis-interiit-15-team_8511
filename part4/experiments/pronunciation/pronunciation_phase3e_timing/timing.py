#!/usr/bin/env python3
"""Phase 3e (Pareto): speed and memory of each ear with the same GOP recipe, on the same 20 clips.

Clips: the first 20 correct (k0) T2 clips of the language (FLEURS test sentences, MMS-TTS audio), sorted by path.
Per ear, one process (one heavy model at a time): model load time, then per clip the forward pass (log-probs) and
the GOP pass (all rivals), 3 CPU threads as in the phase-2 dump. First clip is a warm-up and is not counted.
Reports: real-time factor (compute s / audio s), s per 10 s of audio, peak RSS.
Reuses the Ear class of pronunciation_phase2_dump/dump.py (unchanged).
  ../pronunciation_phase2_dump/.venv/bin/python timing.py --ear xnpx --lang Hindi
"""
import argparse, json, resource, sys, time
from pathlib import Path
import pandas as pd, torch

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "pronunciation_phase2_dump"))
import dump  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ear", required=True); ap.add_argument("--lang", required=True)
ap.add_argument("--n", type=int, default=20); a = ap.parse_args()
torch.set_num_threads(3)
man = pd.read_csv(dump.SETS["T2"], dtype=str, keep_default_na=False)
man = man[(man.language == a.lang) & (man.audio_variant == "k0")].sort_values("audio_path", kind="stable").head(a.n + 1)
t = time.time(); ear = dump.Ear(a.ear, a.lang); load_s = time.time() - t
fw, gp, aud = 0.0, 0.0, 0.0
for i, r in enumerate(man.itertuples(index=False)):
    path = (dump.SETS["T2"].parent / r.audio_path).resolve()
    t = time.time(); lp = ear.logp_path(path); t1 = time.time()
    ear.sounds(lp, r.text); t2 = time.time()
    if i == 0:
        continue
    fw += t1 - t; gp += t2 - t1; aud += lp.shape[0] * dump.FRAME_S
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30   # bytes on macOS
out = dict(ear=a.ear, language=a.lang, params_M=dict(xnpx=315, mms=965, ic=600, vak=95)[a.ear], clips=len(man) - 1,
           audio_s=round(aud, 1), load_s=round(load_s, 1), forward_rtf=round(fw / aud, 3), gop_rtf=round(gp / aud, 3),
           total_rtf=round((fw + gp) / aud, 3), s_per_10s=round(10 * (fw + gp) / aud, 2), peak_rss_GB=round(rss, 2))
print(json.dumps(out), flush=True)
with open(Path(__file__).resolve().parent / "results/timing.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
