"""Cache loudness, spectral tilt and duration for every clip the joint prosody planner uses.

Uses the same trim as extract_pitch_large.py (16 kHz, top_db=32), so the 10 ms frames line up with the
RMVPE pitch tracks and both are mapped to the planner's 64-point grid the same way.
Tilt follows the project's earlier definition: log power 1-5 kHz minus 50-1000 Hz (here in dB).
"""

import argparse
import json
import os
from pathlib import Path

import librosa
import numpy as np

from tracks import file_for

SR = 16000
HOP = 160
WIN = 400
NFFT = 512


def clip_prosody(wave, rate):
    """Return per-frame dB, tilt dB, active mask and duration, or None if the clip is unusable."""
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != SR:
        wave = librosa.resample(wave, orig_sr=rate, target_sr=SR)
    wave, _ = librosa.effects.trim(wave, top_db=32, frame_length=320, hop_length=80)
    if wave.size < 4000 or not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-4:
        return None
    power = np.abs(librosa.stft(wave, n_fft=NFFT, hop_length=HOP, win_length=WIN)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    low = power[(freqs >= 50) & (freqs < 1000)].sum(0)
    high = power[(freqs >= 1000) & (freqs <= 5000)].sum(0)
    db = 10 * np.log10(power.sum(0) + 1e-10)
    tilt = 10 * np.log10((high + 1e-10) / (low + 1e-10))
    active = db > db.max() - 30
    if active.sum() < 8:
        return None
    return dict(db=db.astype(np.float32), tilt=tilt.astype(np.float32), active=active, dur=np.float32(wave.size / SR))


def cache_file(work, path):
    return work / "prosody" / (file_for(work, path).stem + ".npz")


def load_prosody(work, path):
    """None means the clip was processed and is unusable; a missing cache file is an error."""
    data = np.load(cache_file(work, path), allow_pickle=False)
    if not bool(data["usable"]):
        return None
    return {k: data[k] for k in ("db", "tilt", "active", "dur")}


def split_paths(work, names):
    files = set()
    for name in names:
        manifest = work / f"{name}.json"
        if not manifest.is_file():
            continue
        for row in json.loads(manifest.read_text(encoding="utf-8")):
            files.add(row["path"])
            files.update(row.get("refs", []))
    return sorted(files)


def extract(work, names):
    import soundfile as sf     # only the extraction step needs it; the planner imports load_prosody from here

    paths = split_paths(work, names)
    (work / "prosody").mkdir(exist_ok=True)
    todo = [(p, cache_file(work, p)) for p in paths]
    todo = [(p, dest) for p, dest in todo if not dest.is_file()]
    print(f"Prosody targets: {len(paths)} clips, uncached: {len(todo)}", flush=True)
    bad = 0
    for n, (path, dest) in enumerate(todo, start=1):
        wave, rate = sf.read(path, dtype="float32")
        out = clip_prosody(wave, rate)
        tmp = dest.with_suffix(".tmp.npz")
        if out is None:
            bad += 1
            np.savez(tmp, usable=np.array(False))
        else:
            np.savez(tmp, usable=np.array(True), **out)
        os.replace(tmp, dest)
        if n in (1, 100, len(todo)) or n % 500 == 0:
            print(f"Prosody {n}/{len(todo)} (unusable so far: {bad})", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--splits", nargs="*", default=["en_train", "en_dev", "en_acted", "en_unseen_text", "en_read",
                                                      "hi_train", "hi_acted", "hi_read", "en_reserve", "esd_acted", "esd_unseen_text"])
    a = p.parse_args()
    extract(a.work, a.splits)
