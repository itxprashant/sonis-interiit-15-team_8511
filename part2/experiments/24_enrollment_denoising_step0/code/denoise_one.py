"""Run the V5 (full) / V6 (15 dB cap) DeepFilterNet3 denoising from denoise_dfn.py on one arbitrary audio file.
    PYTHONUTF8=1 ../envs/df/Scripts/python.exe -I denoise_one.py <input> <out_dir>"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from df.enhance import enhance, init_df

sys.path.insert(0, str(Path(__file__).resolve().parent))
from denoise_dfn import ATTEN_LIM, SPEECH_DB, frame_db, hf_db, level  # same settings and measures as the batch run

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
x, sr = sf.read(str(src), dtype="float32", always_2d=True)
print(f"input: {sr} Hz, {x.shape[1]} ch, {len(x) / sr:.2f} s, peak {np.abs(x).max():.3f}; "
      f"channels identical: {np.allclose(x[:, 0], x[:, -1], atol=1e-4)}")
model, state, _ = init_df()
dsr = state.sr()
sf.write(str(out / "original.wav"), x, sr)
res = {"original": x}
for name, lim in (("V5_dfn_full", None), ("V6_dfn_lim15", ATTEN_LIM)):
    chans = []
    for c in range(x.shape[1]):
        up = AF.resample(torch.from_numpy(x[:, c].copy())[None], sr, dsr) if sr != dsr else torch.from_numpy(x[:, c].copy())[None]
        y = enhance(model, state, up, atten_lim_db=lim)
        y = AF.resample(y, dsr, sr)[0].numpy() if sr != dsr else y[0].numpy()
        chans.append(y[: len(x)])
    y = np.stack(chans, 1).astype(np.float32)
    sf.write(str(out / f"{name}.wav"), y, sr)
    res[name] = y
m0 = x.mean(1)
db0 = frame_db(m0, sr)
nz = db0[db0 > -100]
floor0 = np.percentile(nz, 10)
speech = db0 > floor0 + SPEECH_DB
quiet = (~speech) & (db0 > -100)
print(f"\nspeech frames: {speech.sum() * 0.01:.1f} s, background frames: {quiet.sum() * 0.01:.1f} s, "
      f"original background {level(db0[quiet]):.1f} dBFS, speech {level(db0[speech]):.1f} dBFS "
      f"(speech-to-background {level(db0[speech]) - level(db0[quiet]):.1f} dB)")
b = {}
for name, y in res.items():
    m = y.mean(1)
    db = frame_db(m, sr)[: len(db0)]
    b[name] = (level(db[quiet]), level(db[speech]), hf_db(m, sr, speech), float(np.abs(y).max()))
print(f"\n{'':14s} {'background':>11s} {'speech':>8s} {'4-8k speech':>12s} {'peak':>6s}")
for name, (fl, sp, hf, pk) in b.items():
    d = "" if name == "original" else f"   (background {fl - b['original'][0]:+.1f}, speech {sp - b['original'][1]:+.1f}, 4-8k {hf - b['original'][2]:+.1f} dB)"
    print(f"{name:14s} {fl:>8.1f} dB {sp:>6.1f} dB {hf:>9.1f} dB {pk:>6.3f}{d}")
