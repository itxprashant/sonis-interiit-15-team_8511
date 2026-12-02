"""Denoise every *.wav in SRC into OUT exactly as inference step 0: DeepFilterNet 3 (deepfilternet 0.5.6),
atten_lim_db=None (full suppression), resample to the model rate and back, same length, PCM16 at the input rate.
Runs in the DeepFilterNet environment (Python 3.10, torch 2.0.1, torchaudio 2.0.2, numpy < 2; P2_DENOISE_PYTHON) as a
plain script; put a `git` stub that exits 128 first on PATH. The model is the pinned DeepFilterNet3 of step 0
(P2_DF_MODEL_DIR or deepfilternet's cache, SHA-256 checked first: src.inference.denoise).
    $P2_DENOISE_PYTHON src/training/cleaning/denoise_dir.py SRC OUT
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from df.enhance import enhance, init_df

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.inference.denoise import check_model_dir, model_dir  # noqa: E402


def main(src, out):
    import random
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)                   # DeepFilterNet inference is deterministic; seeded for uniformity
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = model_dir()
    check_model_dir(d)
    model, state, _ = init_df(model_base_dir=str(d), log_level="ERROR")
    n = bad = 0
    for f in sorted(Path(src).glob("*.wav")):
        o = out / f.name
        if o.exists():
            continue
        try:
            x, sr = sf.read(str(f), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            up = AF.resample(torch.from_numpy(x)[None], sr, state.sr())
            y = enhance(model, state, up, atten_lim_db=None)
            y = AF.resample(y, state.sr(), sr)[0].numpy()[: len(x)].astype(np.float32)
            sf.write(str(o), y, sr, subtype="PCM_16")
            n += 1
        except Exception as e:
            bad += 1
            print(f"denoise error {f.name}: {e}", flush=True)
    print(f"denoised {n} files ({bad} errors) -> {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder of *.wav to denoise")
    ap.add_argument("out", help="output folder")
    a = ap.parse_args()
    main(a.src, a.out)
