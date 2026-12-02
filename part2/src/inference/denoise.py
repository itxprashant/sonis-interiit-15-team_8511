"""Step 0: denoise the enrollment with DeepFilterNet 3 (deepfilternet 0.5.6), full suppression.

The signal (mono) is resampled to the model's rate, enhanced with atten_lim_db=None, resampled back to the input
rate, cut to the input length and written as PCM16 at the input rate.

DeepFilterNet needs its own environment (requirements-denoise.txt: Python 3.10, torch 2.0.1, torchaudio 2.0.2,
numpy<2). The main pipeline therefore runs the worker below as a subprocess with that environment's Python
(P2_DENOISE_PYTHON), with a stub `git` first on PATH (DeepFilterNet asks git for its own version and crashes
without one).

    <dfn python> -m src.inference.denoise jobs.json [--seed N]     jobs.json = [{"src": in.wav, "out": out.wav}, ...]

The model is the pinned DeepFilterNet3: P2_DF_MODEL_DIR if set, otherwise deepfilternet's own cache folder (fetched
there on first use, or by tools/download_models.py deepfilternet). Before loading, its checkpoint and config.ini
must match include.config.DF_CHECKPOINT_SHA256; any other file stops the run.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from include import config as C  # noqa: E402


def check_model_dir(d):
    """Stop unless the DeepFilterNet folder d holds the pinned files (include.config.DF_CHECKPOINT_SHA256)."""
    bad = []
    for rel, want in C.DF_CHECKPOINT_SHA256.items():
        f = Path(d) / rel
        if not f.is_file():
            bad.append(f'{rel}: missing')
            continue
        h = hashlib.sha256()
        with open(f, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''):
                h.update(b)
        if h.hexdigest() != want:
            bad.append(f'{rel}: SHA-256 {h.hexdigest()}, pinned {want}')
    if bad:
        raise SystemExit(f'step 0 (denoise): {d} is not the pinned {C.DF_MODEL_NAME} ({"; ".join(bad)}). Set '
                         'P2_DF_MODEL_DIR to a folder with the pinned files (tools/download_models.py deepfilternet).')


def model_dir():
    """The DeepFilterNet3 folder: P2_DF_MODEL_DIR, or deepfilternet's cache (what init_df(None) would load)."""
    if C.DF_MODEL_DIR:
        return Path(C.DF_MODEL_DIR)
    from df.enhance import maybe_download_model
    return Path(maybe_download_model(C.DF_MODEL_NAME))


def run_denoise(jobs, python=None, seed=C.SEED):
    """Denoise [{"src", "out"}] in the DeepFilterNet environment (one subprocess, model loaded once). Existing
    outputs are kept."""
    todo = [j for j in jobs if not Path(j['out']).exists()]
    if not todo:
        return
    py = python or C.DENOISE_PYTHON
    C.WORK_DIR.mkdir(parents=True, exist_ok=True)
    jf = C.WORK_DIR / f'denoise_jobs_{os.getpid()}.json'
    jf.write_text(json.dumps(todo, indent=1))
    env = dict(os.environ, PATH=f"{C.GIT_STUB_DIR}{os.pathsep}{os.environ.get('PATH', '')}")
    try:
        r = subprocess.run([py, '-m', 'src.inference.denoise', str(jf), '--seed', str(seed)], cwd=str(C.FINAL), env=env)
    except FileNotFoundError:
        raise SystemExit(f'step 0 (denoise): the DeepFilterNet Python "{py}" was not found. Create the environment of '
                         'requirements-denoise.txt and set P2_DENOISE_PYTHON to its python.') from None
    jf.unlink(missing_ok=True)
    if r.returncode != 0:
        raise SystemExit(f'step 0 (denoise) failed with exit code {r.returncode} (python: {py})')


def main(jobs_file, seed=C.SEED):
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as AF
    from df.enhance import enhance, init_df
    from include.seeding import seed_everything
    seed_everything(seed)
    jobs = json.loads(Path(jobs_file).read_text())
    d = model_dir()
    check_model_dir(d)
    model, state, _ = init_df(model_base_dir=str(d), log_level='ERROR')
    for j in jobs:
        x, sr = sf.read(str(j['src']), dtype='float32')
        if x.ndim > 1:
            x = x.mean(1)
        up = AF.resample(torch.from_numpy(x)[None], sr, state.sr())
        y = enhance(model, state, up, atten_lim_db=C.DF_ATTEN_LIM_DB)
        y = AF.resample(y, state.sr(), sr)[0].numpy()[: len(x)].astype(np.float32)
        Path(j['out']).parent.mkdir(parents=True, exist_ok=True)
        from include.audio import write_wav_atomic
        write_wav_atomic(j['out'], y, sr, 'PCM_16')     # atomic: parallel slices may denoise the same enrollment
        print(f"denoised {Path(j['src']).name}", flush=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('jobs')
    ap.add_argument('--seed', type=int, default=C.SEED)
    a = ap.parse_args()
    main(a.jobs, a.seed)
