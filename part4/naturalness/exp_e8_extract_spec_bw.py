"""Experiment E8, step 1: bandwidth features and a spectro-temporal artifact branch.

Caches two new files (never overwrites existing data/cache/* files):
  data/cache/bandwidth_stats.npz   rolloff_95, rolloff_99, hf_energy_ratio (>3.4 kHz),
                                    spectral_flatness, spectral_flux, per clip
  data/cache/spec_effnet.npz       pooled multi-window spectro-temporal artifact features

Covers all 1,650+ clips: 1,000 MANGO + 400 noise-augmented-train pool + 400 noisy-test
pool + 250 own-set, plus a Non-Matching-Reference (NMR) bandwidth-augmented pool.

Backend note: the plan calls for a frozen EfficientNetV2 (timm) over multi-window
log-mel spectrograms, as in the VoiceMOS 2024 T05/UTMOSv2 system. Neither `timm` nor
`torchvision` is installed in this environment (CPU-only, offline Windows venv; see
DECISIONS.md). Per the plan's own stated fallback, this uses a multi-scale 2D Gabor
filterbank over multi-window log-mel spectrograms, plus spectral-correlation
statistics, instead -- logged explicitly in data/cache/spec_effnet_backend.json so it
is never silently mistaken for the EfficientNetV2 branch.

Usage: python -m naturalness.exp_e8_extract_spec_bw
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from naturalness.common import load_audio_16k, sha_int
from naturalness.mango import build_table
from naturalness.robust import TEST_SNR, TRAIN_SNR, add_noise, aug_subset, noisy_subset, own_items
from naturalness.strategies import TTS

CACHE = Path("data/cache")
SR = 16_000
FRAME, HOP, NFFT = 400, 160, 512  # 25 ms / 10 ms, matches exp_e1_signal_stats.py
BW_HZ = 3_400.0  # the Tamil phone-recording cutoff documented in DECISIONS.md

WINDOWS = (256, 512, 1024)  # multi-window log-mel, as in UTMOSv2's T05 system
N_MELS = 64
N_NMR = 200  # hash-selected clean TTS clips degraded for NMR bandwidth augmentation


# ------------------------------------------------------------- bandwidth features
def _frames(wave: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if len(wave) < frame:
        wave = np.pad(wave, (0, frame - len(wave)))
    n = 1 + (len(wave) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    return wave[idx] * np.hanning(frame)[None, :]


def bandwidth_features(wave: np.ndarray) -> np.ndarray:
    """[rolloff_95, rolloff_99, hf_energy_ratio, spectral_flatness, spectral_flux]."""
    frames = _frames(wave, FRAME, HOP)
    power = np.abs(np.fft.rfft(frames, NFFT, axis=1)) ** 2  # (n_frames, bins)
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)

    mean_power = power.mean(axis=0)
    cum = np.cumsum(mean_power)
    total = cum[-1] + 1e-12
    rolloff_95 = float(freqs[np.searchsorted(cum, 0.95 * total)])
    rolloff_99 = float(freqs[np.searchsorted(cum, 0.99 * total)])

    hf = float(mean_power[freqs > BW_HZ].sum())
    lf = float(mean_power[freqs <= BW_HZ].sum()) + 1e-12
    hf_energy_ratio = hf / lf

    gmean = np.exp(np.log(power + 1e-12).mean(axis=1))
    amean = power.mean(axis=1) + 1e-12
    spectral_flatness = float(np.mean(gmean / amean))

    logp = np.log(power + 1e-12)
    spectral_flux = float(np.mean(np.sqrt(np.sum(np.diff(logp, axis=0) ** 2, axis=1)))) if len(logp) > 1 else 0.0

    return np.array([rolloff_95, rolloff_99, hf_energy_ratio, spectral_flatness, spectral_flux], dtype=np.float32)


# ------------------------------------------------------------- multi-window log-mel
def _mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None) -> np.ndarray:
    """Slaney-style triangular mel filterbank, (n_mels, n_fft//2 + 1)."""
    fmax = fmax or sr / 2
    to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mel_pts = np.linspace(to_mel(fmin), to_mel(fmax), n_mels + 2)
    hz_pts = to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        lo, mid, hi = bins[m - 1], bins[m], bins[m + 1]
        if mid == lo or hi == mid:
            continue
        fb[m - 1, lo:mid] = (np.arange(lo, mid) - lo) / (mid - lo)
        fb[m - 1, mid:hi] = (hi - np.arange(mid, hi)) / (hi - mid)
    return fb


_MEL_CACHE: dict[int, np.ndarray] = {}


def log_mel(wave: np.ndarray, n_fft: int) -> np.ndarray:
    hop = n_fft // 4
    frames = _frames(wave, n_fft, hop)
    power = np.abs(np.fft.rfft(frames, n_fft, axis=1)) ** 2
    fb = _MEL_CACHE.setdefault(n_fft, _mel_filterbank(SR, n_fft, N_MELS))
    mel = power @ fb.T  # (n_frames, n_mels)
    return np.log(mel.T + 1e-6)  # (n_mels, n_frames), image-like orientation


def _gabor_bank(size: int = 9, orientations=(0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4), scales=(2.0, 4.0)) -> list[np.ndarray]:
    """Small bank of 2D Gabor kernels (the plan's fallback for a learned CNN filter bank)."""
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    kernels = []
    for theta in orientations:
        for sigma in scales:
            xt, yt = x * np.cos(theta) + y * np.sin(theta), -x * np.sin(theta) + y * np.cos(theta)
            g = np.exp(-(xt ** 2 + (yt / 1.5) ** 2) / (2 * sigma ** 2)) * np.cos(2 * np.pi * xt / (sigma * 2.5))
            kernels.append((g - g.mean()).astype(np.float64))
    return kernels


_GABOR = _gabor_bank()


def spec_artifact_features(wave: np.ndarray) -> np.ndarray:
    """Multi-window log-mel spectrogram -> pooled mean/std per mel bin, Gabor-filter
    response statistics (vocoder-artifact texture, standing in for the EfficientNetV2
    branch), and spectral flux/flatness -- concatenated across the 3 window sizes."""
    from scipy.signal import fftconvolve

    feats = []
    for n_fft in WINDOWS:
        img = log_mel(wave, n_fft)  # (n_mels, n_frames)
        feats.append(img.mean(axis=1))
        feats.append(img.std(axis=1))
        for kernel in _GABOR:
            resp = fftconvolve(img, kernel, mode="valid")
            feats.append(np.array([np.mean(np.abs(resp))]))
        if img.shape[1] > 1:
            flux = float(np.mean(np.sqrt(np.sum(np.diff(img, axis=1) ** 2, axis=0))))
        else:
            flux = 0.0
        feats.append(np.array([flux]))
    return np.concatenate(feats).astype(np.float32)


FEATURE_DIM = len(spec_artifact_features(np.zeros(SR, dtype=np.float32)))


# ------------------------------------------------------------- NMR bandwidth augmentation
def nmr_degrade(wave: np.ndarray, key: str) -> np.ndarray:
    """Non-Matching-Reference augmentation: 3.4 kHz 5th-order Butterworth low-pass
    plus 15-35 dB colored noise, labels unchanged. Forces the spectro-temporal branch
    to learn vocoder texture rather than using bandwidth as a naturalness shortcut."""
    sos = butter(5, BW_HZ, btype="low", fs=SR, output="sos")
    filtered = sosfiltfilt(sos, wave).astype(np.float32)
    return add_noise(filtered, key, "nmr", (15.0, 35.0))


def nmr_pool(meta) -> list[int]:
    """Clean, non-REF/ANC MANGO clips selected for NMR augmentation (hash-fixed)."""
    idx = aug_subset(meta)
    tts_idx = [i for i in idx if meta["system"][i] in TTS]
    return sorted(tts_idx, key=lambda i: sha_int(f"nmr_pool|{meta['table'][i]['clip_id']}"))[:N_NMR]


# ------------------------------------------------------------- driver
def _save(path: Path, store: dict) -> None:
    np.savez(path, **store)


def extract_all() -> None:
    started = time.time()
    table = build_table()
    from naturalness.strategies import load as load_mango
    _, meta = load_mango()

    items: list[tuple[str, np.ndarray | str]] = []

    for r in table:
        items.append((r["clip_id"], r["audio_path"]))

    for i in noisy_subset(meta):
        r = table[i]
        items.append((f"noisy/{r['clip_id']}", add_noise(load_audio_16k(r["audio_path"]), r["clip_id"], "test", TEST_SNR)))

    for i in aug_subset(meta):
        r = table[i]
        items.append((f"aug/{r['clip_id']}", add_noise(load_audio_16k(r["audio_path"]), r["clip_id"], "train", TRAIN_SNR)))

    for r in own_items():
        items.append((f"own/{r['clip_id']}", r["path"]))

    for i in nmr_pool(meta):
        r = table[i]
        wave = load_audio_16k(r["audio_path"])
        items.append((f"nmr/{r['clip_id']}", nmr_degrade(wave, r["clip_id"])))

    bw_path, spec_path = CACHE / "bandwidth_stats.npz", CACHE / "spec_effnet.npz"
    bw_store = dict(np.load(bw_path)) if bw_path.exists() else {}
    spec_store = dict(np.load(spec_path)) if spec_path.exists() else {}

    todo = [(k, a) for k, a in items if k not in bw_store or k not in spec_store]
    print(f"{len(items)} total clips, {len(todo)} to extract (resuming from existing cache)")
    for n, (key, audio) in enumerate(todo, 1):
        wave = audio if isinstance(audio, np.ndarray) else load_audio_16k(audio)
        bw_store[key] = bandwidth_features(wave)
        spec_store[key] = spec_artifact_features(wave)
        if n % 50 == 0 or n == len(todo):
            _save(bw_path, bw_store)
            _save(spec_path, spec_store)
            print(f"  {n}/{len(todo)} ({time.time() - started:.0f}s elapsed)", flush=True)

    (CACHE / "spec_effnet_backend.json").write_text(json.dumps({
        "requested_backend": "frozen EfficientNetV2 (timm tf_efficientnetv2_s.in21k_ft_in1k)",
        "actual_backend": "gabor_mel_fallback",
        "reason": "timm and torchvision are not installed in this CPU-only offline venv",
        "window_sizes": list(WINDOWS), "n_mels": N_MELS,
        "n_gabor_kernels": len(_GABOR), "feature_dim": FEATURE_DIM,
    }, indent=2), encoding="utf-8")
    print(f"done in {(time.time() - started) / 60:.1f} min; feature_dim={FEATURE_DIM}")
    print(f"NMR pool size: {len(nmr_pool(meta))} clips")


if __name__ == "__main__":
    extract_all()
