"""Paths and helpers shared by every Part 2 cascade script.

Paths default to this folder and can be overridden by environment variables (jobs/env.sh sets them):
  W            the workspace root (models/, data/, third_party/)
  P2C_ASSETS   inputs: v3 items and enrollments, native IndicTTS references, the single-speaker test enrollment, L4 scores
  P2C_OUTPUTS  generated audio, prompts and per-clip scores (git-ignored)
"""
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent
# W = the workspace root (models/, data/, third_party/): the nearest parent holding models/ (the project moved to
# its sub-folder on 2026-11-01, so it is no longer simply ROOT.parent)
W = Path(os.environ.get("W", next((p for p in ROOT.parents if (p / "models").is_dir()), ROOT.parent)))
MODELS = W / "models"
DATA = W / "data"
SEED_VC_DIR = Path(os.environ.get("SEED_VC_DIR", W / "third_party" / "seed-vc"))
ASSETS = Path(os.environ.get("P2C_ASSETS", ROOT / "assets"))
OUTPUTS = Path(os.environ.get("P2C_OUTPUTS", ROOT / "outputs"))
RESULTS = ROOT / "results"

V3 = ASSETS / "v3"            # items.json, clips.json, native_ref.json, enroll/
L4 = V3 / "l4"                # scores computed on the L4 VM (zero-shot, C3 variants, pvc)
NATIVE_DIR = ASSETS / "native"  # native IndicTTS clips and references rebuilt on this cluster
V3_OUT = OUTPUTS / "v3"       # gen/<system>/<key>.wav and scores_*.csv for the v3 cascade

SR = 24000
SEED = 42
GAP = np.zeros(int(0.3 * SR), dtype=np.float32)
MIX_NATIVE_MAX = 10.0         # seconds of converted native clips in a pvc_mix prompt
MALE_F0_MAX = 165.0           # median pYIN F0 below this = male (gender rule for the native voice)
ISO3 = {"hi": "hin", "ta": "tam", "en": "eng", "bn": "ben", "gu": "guj"}


def norm_text(s):
    """PS normalisation before CER: NFC, lowercase, strip punctuation, collapse whitespace."""
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(c for c in s if not unicodedata.category(c).startswith("P"))
    return re.sub(r"\s+", " ", s).strip()


def cer(ref, hyp):
    r, h = norm_text(ref), norm_text(hyp)
    if not r:
        return float(len(h) > 0)
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hc in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc))
        prev = cur
    return prev[-1] / len(r)


def safe(key):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", key)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def seed_for(key):
    """Per-item generation seed, identical across systems: sha1("42|key")."""
    return int(hashlib.sha1(f"{SEED}|{key}".encode()).hexdigest()[:8], 16)


def peak(wav):
    return (wav / (np.max(np.abs(wav)) + 1e-7) * 0.9).astype(np.float32)


def load24(path):
    """Mono, 24 kHz, peak-normalised to 0.9. Every scorer reads audio through this."""
    return peak(librosa.load(str(path), sr=SR)[0])


def load16(path):
    return librosa.resample(load24(path), orig_sr=SR, target_sr=16000)


def boot(a, n=1000, seed=0):
    """Mean and 95% percentile-bootstrap CI."""
    a = np.asarray(a, dtype=float)
    m = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].mean(1)
    return a.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def median_f0(wav, sr=SR):
    y = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    f, v, _ = librosa.pyin(y, fmin=60, fmax=400, sr=16000, frame_length=1024)
    f = f[v & ~np.isnan(f)]
    return float(np.median(f)) if len(f) else float("nan")


def load_v3_items(targets=("hi", "ta")):
    """The v3 eval items, with enrollment paths moved from the VM to ASSETS/v3/enroll."""
    items = json.loads((V3 / "items.json").read_text())
    if targets:
        items = [it for it in items if it["tgt"] in targets]
    for it in items:
        it["enroll"] = str(V3 / "enroll" / Path(it["enroll"]).name)
    return items


def write_concat(paths, out):
    """Join clips with 0.3 s gaps into one 24 kHz file; returns its duration in seconds."""
    import soundfile as sf
    parts = []
    for p in paths:
        parts += [load24(p), GAP]
    wav = np.concatenate(parts[:-1])
    sf.write(out, wav, SR, subtype="PCM_16")
    return len(wav) / SR
