"""STAGE 0 - runs BEFORE everything else: denoise the ENROLLMENT audio with DeepFilterNet 3, so that donor retrieval,
Seed-VC and OmniVoice all work from the cleaned enrollment. Only the enrollment is denoised, never the generated audio.

    python stage0_denoise_enroll.py [--src-dir DIR] [--out DIR] [--atten-lim DB]

  default input   the enrollment files listed in work/enroll_paths.txt (written by make_manifest.py)
  --src-dir DIR   denoise every *.wav in DIR instead
  --out DIR       default enroll_clean/   (same file names, 24 kHz mono PCM16, i.e. the input's own rate)
  --atten-lim DB  maximum suppression in dB; default None = full suppression (the setting used in the benchmark)
Writes results/enroll_noise_stats.csv (noise floor and speech-to-noise of every enrollment before / after).

Needs an interpreter that has deepfilternet (it is NOT in the project's conda/venv environments); known-good set,
Python 3.11:  torch==2.0.1 torchaudio==2.0.2 "numpy<2" deepfilternet==0.5.6 soundfile
CPU is enough (about 0.07 x real time). Model weights are downloaded by deepfilternet on first use (needs internet once).
"""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from df.enhance import enhance, init_df

DE = Path(os.environ.get("DE", Path(__file__).resolve().parent))
F = 0.010          # s, frame for the noise statistics


def stats(x, sr):
    n = int(F * sr)
    d = 10 * np.log10((x[: len(x) // n * n].reshape(-1, n).astype(np.float64) ** 2).mean(1) + 1e-12)
    fl = np.percentile(d[d > -100], 10)                     # background = 10th percentile of frame levels
    sp = d > fl + 12                                        # speech = frames more than 12 dB above it
    return fl, 10 * np.log10(np.mean(10 ** (d[sp] / 10))) - fl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir")
    ap.add_argument("--out", default=str(DE / "enroll_clean"))
    ap.add_argument("--atten-lim", type=float, default=None)
    a = ap.parse_args()
    if a.src_dir:
        files = sorted(Path(a.src_dir).rglob("*.wav"))
    else:
        files = [Path(p) for p in (DE / "work" / "enroll_paths.txt").read_text(encoding="utf-8").split()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, state, _ = init_df()
    rows = []
    for f in files:
        x, sr = sf.read(str(f), dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        up = AF.resample(torch.from_numpy(x)[None], sr, state.sr())
        y = enhance(model, state, up, atten_lim_db=a.atten_lim)
        y = AF.resample(y, state.sr(), sr)[0].numpy()[: len(x)].astype(np.float32)
        sf.write(str(out / f.name), y, sr, subtype="PCM_16")
        f0, s0 = stats(x, sr)
        f1, s1 = stats(y, sr)
        rows.append((f.name, round(f0, 1), round(s0, 1), round(f1, 1), round(s1, 1)))
    stats_path = DE / "results" / "enroll_noise_stats.csv"
    stats_path.parent.mkdir(exist_ok=True)
    with open(stats_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "floor_db_before", "snr_db_before", "floor_db_after", "snr_db_after"])
        w.writerows(rows)
    s0, s1 = np.array([r[2] for r in rows]), np.array([r[4] for r in rows])
    print(f"stage 0: {len(rows)} enrollments denoised -> {out}; speech-to-noise median {np.median(s0):.1f} -> "
          f"{np.median(s1):.1f} dB")


if __name__ == "__main__":
    main()
