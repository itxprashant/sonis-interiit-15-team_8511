"""Extract pitch from the same trimmed waveform used by the codec."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import librosa
import numpy as np


ROOT = Path("<ROOT>")
PREVIOUS = ROOT / "t1_bench/runs/emo_sprint_20261124"
SR = 24000


def waveform(path):
    y = librosa.load(path, sr=SR, mono=True)[0]
    y, _ = librosa.effects.trim(y, top_db=32, frame_length=480, hop_length=120)
    if len(y) < SR // 4 or np.max(np.abs(y)) < 1e-4:
        raise ValueError(f"Unusable speech in {path}")
    return np.ascontiguousarray(y, dtype=np.float32)


def file_for(work, path):
    key = hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()
    return work / "tracks" / f"{key}.npy"


def load_pitch(work, path):
    return np.load(file_for(work, path), allow_pickle=False)


def usable(hz):
    return (hz >= 50) & (hz <= 550)


def semitones(hz):
    return 12 * np.log2(hz / 100.0)


def median(hz):
    valid = usable(hz)
    if valid.sum() < 8:
        raise ValueError("Fewer than eight voiced frames in the neutral reference")
    return float(np.median(semitones(hz[valid])))


def to_frames(hz, count, centre, clock_ms=None, positions=None):
    """Return speaker-relative semitones and a separate voiced indicator."""
    valid = usable(hz)
    rel = np.zeros(count, dtype=np.float32)
    if not valid.any():
        return np.stack((rel, rel), -1)
    src = np.arange(len(hz), dtype=float)
    x = (np.arange(count) + .5) * len(hz) / count - .5
    if clock_ms:
        x = (np.arange(count) + .5) * (clock_ms / 10)
    if positions is not None:
        x = positions
    x = np.clip(x, 0, len(hz) - 1)
    v = valid[np.rint(x).astype(int)]
    rel[v] = np.clip(np.interp(x[v], src[valid], semitones(hz[valid])) - centre, -15, 15)
    return np.stack((rel, v.astype(np.float32)), -1)


def previous_plain(split, ident):
    return PREVIOUS / split / "plain" / f"{ident}.wav"


def wanted_paths(work, generated_only):
    files = set()
    if generated_only:
        for split in ("dev", "lock"):
            files.update((work / split).glob("*/*.wav"))
    else:
        for split in ("train", "dev", "lock"):
            rows = json.loads((work / f"{split}.json").read_text())
            for row in rows:
                files.update(Path(row[k]) for k in ("ref", "neutral", "emotional"))
                if split != "train":
                    files.add(previous_plain(split, row["id"]))
    return sorted(files)


def extract(work, generated_only, inputs=None):
    sys.path.insert(0, str(ROOT / "third_party/seed-vc"))
    from modules.rmvpe import RMVPE

    model = RMVPE(str(ROOT / "t1_bench/models_x/rmvpe/rmvpe.pt"), is_half=False, device="cuda:0")
    paths = sorted(set(map(Path, json.loads(inputs.read_text())))) if inputs else wanted_paths(work, generated_only)
    todo = [(p, file_for(work, p)) for p in paths]
    todo = [(p, dest) for p, dest in todo if not dest.is_file()]
    (work / "tracks").mkdir(exist_ok=True)
    for n, (path, dest) in enumerate(todo, start=1):
        y = librosa.resample(waveform(path), orig_sr=SR, target_sr=16000)
        hz = np.asarray(model.infer_from_audio(y, thred=0.03), dtype=np.float32).reshape(-1)
        if hz.size < 15 or not np.isfinite(hz).all():
            raise ValueError(f"Invalid RMVPE output for {path}")
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, hz, allow_pickle=False)
        os.replace(tmp, dest)
        if n == 1 or n % 50 == 0 or n == len(todo):
            print(f"pitch tracks {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--generated", action="store_true")
    p.add_argument("--inputs", type=Path, help="JSON list of specific audio paths to extract")
    a = p.parse_args()
    extract(a.work, a.generated, a.inputs)
