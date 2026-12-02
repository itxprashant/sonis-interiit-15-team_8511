"""Score v3 cascade systems (omni env): WavLM-SV sim to the enrollment, Whisper-large-v3 CER, pYIN median F0.

Same columns as the L4 v3 eval/scores.csv. Reads V3_OUT/gen/<system>/<key>.wav, writes V3_OUT/<out name>,
cached per file mtime.
  python scoring/score_cascade.py                                 scores_cascade.csv, natzs vc_natzs vc_C3 vc_zs
  python scoring/score_cascade.py scores_pvc.csv pvc_nat pvc_mix  another file name and system list

Change from the L4 version: audio is always peak-normalised before scoring (the L4 read_wav normalised only
files it resampled). Rows scored on the L4 are not exactly comparable to rows scored here.
"""
import gc
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import SR, V3_OUT, cer, load24, load_v3_items, median_f0, norm_text, safe  # noqa: E402

OUT_NAME = sys.argv[1] if len(sys.argv) > 1 else "scores_cascade.csv"
SYSTEMS = sys.argv[2:] or ["natzs", "vc_natzs", "vc_C3", "vc_zs"]


def mtime(p):
    return round(os.path.getmtime(p), 3)


def main():
    items = load_v3_items()
    jobs = [(it, str(V3_OUT / "gen" / s / f"{safe(it['key'])}.wav"), s) for s in SYSTEMS for it in items]
    jobs = [j for j in jobs if Path(j[1]).exists()]
    out_path = V3_OUT / OUT_NAME
    old = {}
    if out_path.exists():
        old = {(r["system"], r["key"]): r for r in pd.read_csv(out_path).to_dict("records")}
    pending = [j for j in jobs if old.get((j[2], j[0]["key"]), {}).get("mtime") != mtime(j[1])]
    print(f"scoring {len(pending)} of {len(jobs)}")

    new = {}
    if pending:
        from scoring.models import Speaker, Whisper
        asr, spk = Whisper(), Speaker(ecapa=False)
        for i, (it, path, system) in enumerate(pending):
            wav = load24(path)
            hyp = asr(path, it["tgt"])
            dur = len(wav) / SR
            new[(system, it["key"])] = {
                "key": it["key"], "speaker": it["speaker"], "gender": it["gender"], "src": it["src"],
                "tgt": it["tgt"], "direction": f"{it['src']}→{it['tgt']}", "dgroup": it["dgroup"],
                "system": system, "sim": spk.sim(path, it["enroll"])[1], "sim_real": np.nan,
                "cer": cer(it["text"], hyp), "f0": median_f0(wav), "dur": dur,
                "cps": len(norm_text(it["text"]).replace(" ", "")) / max(dur, 1e-3),
                "hyp": hyp, "text": it["text"], "path": path, "mtime": mtime(path),
            }
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(pending)}", flush=True)
        del asr, spk
        gc.collect()

    df = pd.DataFrame([new.get((s, it["key"])) or old[(s, it["key"])] for it, _, s in jobs])
    df.to_csv(out_path, index=False)
    print("saved", out_path, len(df))


if __name__ == "__main__":
    main()
