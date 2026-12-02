"""Option 2: denoise the bridged output with DeepFilterNet 3 (CPU), after the join fix (V4).

Run with the isolated env (Python 3.11, torch 2.0.1, deepfilternet 0.5.6):
    PYTHONUTF8=1 ../envs/df/Scripts/python.exe denoise_dfn.py

For every folder in out/ab/: V4_trim_tone_smooth.wav (24 kHz) -> resample to 48 kHz -> DeepFilterNet3 -> back to 24 kHz
  V5_dfn_full.wav     full suppression
  V6_dfn_lim15.wav    suppression capped at ATTEN_LIM dB (gentler: keeps a little hiss, fewer artefacts)
Measures (speech / non-speech frames from the V4 clip, so the same frames are compared):
  floor_db       background level of non-speech frames (dBFS)
  speech_db      level of speech frames
  hf_speech_db   4-8 kHz energy of speech frames (consonants; drops first when a denoiser damages speech)
    -> out/denoise_summary.md, out/denoise_clips.csv
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.functional as AF
from df.enhance import enhance, init_df

HERE = Path(__file__).resolve().parent
AB = HERE / "out" / "ab"
SRC = "V4_trim_tone_smooth.wav"
ATTEN_LIM = 15.0
FRAME = 0.010
SPEECH_DB = 12.0


def frame_db(x, sr):
    n = int(FRAME * sr)
    f = x[: len(x) // n * n].reshape(-1, n).astype(np.float64)
    return 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)


def hf_db(x, sr, frames_mask):
    """4-8 kHz power (dB) over the selected frames"""
    n = int(FRAME * sr)
    f = x[: len(x) // n * n].reshape(-1, n)[frames_mask[: len(x) // n]]
    if not len(f):
        return np.nan
    spec = np.abs(np.fft.rfft(f * np.hanning(n), axis=1)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / sr)
    band = (freqs >= 4000) & (freqs <= 8000)
    return 10 * np.log10(spec[:, band].sum(1).mean() + 1e-12)


def level(db):
    return 10 * np.log10(np.mean(10 ** (db / 10))) if len(db) else np.nan


def main():
    model, state, _ = init_df()
    dsr = state.sr()
    rows = []
    t0 = time.time()
    audio_s = 0.0
    for d in sorted(p for p in AB.iterdir() if p.is_dir()):
        x, sr = sf.read(str(d / SRC), dtype="float32", always_2d=False)
        x = x[:, 0] if x.ndim > 1 else x
        audio_s += len(x) / sr
        up = AF.resample(torch.from_numpy(x)[None], sr, dsr)
        outs = {"V4_trim_tone_smooth": x}
        for name, lim in (("V5_dfn_full", None), ("V6_dfn_lim15", ATTEN_LIM)):
            y = enhance(model, state, up, atten_lim_db=lim)
            y = AF.resample(y, dsr, sr)[0].numpy().astype(np.float32)[: len(x)]
            sf.write(str(d / f"{name}.wav"), y, sr)
            outs[name] = y
        db0 = frame_db(x, sr)
        nz = db0[db0 > -100]
        floor0 = np.percentile(nz, 10) if len(nz) else -120
        speech = db0 > floor0 + SPEECH_DB
        quiet = (~speech) & (db0 > -100)
        for name, y in outs.items():
            db = frame_db(y, sr)[: len(db0)]
            rows.append(dict(clip=d.name, voice=d.name.split("__")[2] if d.name.count("__") >= 2 else "",
                             variant=name, floor_db=level(db[quiet]), speech_db=level(db[speech]),
                             hf_speech_db=hf_db(y, sr, speech), peak=float(np.abs(y).max())))
        print(f"  {d.name[:70]}", flush=True)
    el = time.time() - t0
    r = pd.DataFrame(rows)
    r.to_csv(HERE / "out" / "denoise_clips.csv", index=False)
    base = r[r.variant == "V4_trim_tone_smooth"].set_index("clip")
    md = ["# Option 2: DeepFilterNet 3 on the bridged output (after V4)", "",
          f"Clips: {base.shape[0]}; audio {audio_s:.0f} s; CPU time for both variants {el:.0f} s "
          f"(real-time factor {el / audio_s / 2:.2f} per variant)", "",
          "Change vs V4 per clip (dB): median [10th - 90th percentile]. Floor = non-speech frames, "
          "speech = speech frames, HF = 4-8 kHz energy of speech frames.", ""]
    for v in ("V5_dfn_full", "V6_dfn_lim15"):
        g = r[r.variant == v].set_index("clip")
        md.append(f"## {v}")
        for col, lab in (("floor_db", "background floor"), ("speech_db", "speech level"),
                         ("hf_speech_db", "speech 4-8 kHz")):
            dlt = (g[col] - base[col]).dropna()
            md.append(f"- {lab}: {dlt.median():+.1f} dB [{dlt.quantile(.1):+.1f} to {dlt.quantile(.9):+.1f}]")
        snr0 = base.speech_db - base.floor_db
        snr1 = g.speech_db - g.floor_db
        md.append(f"- speech-to-background: {snr0.median():.1f} -> {snr1.median():.1f} dB (median)")
        md.append(f"- clips peaking >= 0.99: {(g.peak >= .99).sum()}")
        md.append("")
    noisy = base[(base.speech_db - base.floor_db) < 30].index
    md.append(f"Noisiest clips (V4 speech-to-background < 30 dB, n={len(noisy)}): "
              "speech 4-8 kHz change, full / limited: " +
              ", ".join(f"{(r[(r.variant == v) & r['clip'].isin(noisy)].set_index('clip').hf_speech_db - base.loc[noisy].hf_speech_db).median():+.1f}"
                        for v in ("V5_dfn_full", "V6_dfn_lim15")) + " dB")
    (HERE / "out" / "denoise_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
