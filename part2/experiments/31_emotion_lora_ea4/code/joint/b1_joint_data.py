"""Stage 1 features and supervised targets on the original expanded B1 split."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np


ROOT = Path("<ROOT>/t1_bench/runs")
FIT = ROOT / "b1_pitch_b4_20261129_PrIANM"
V2 = ROOT / "pitch_semantic_v2_20261127"
LABELS = ("neutral", "happy", "angry", "sad")
GRID = 64
VERSION = 2
SPLITS = {
    "train3.json": "79b35ffd30271f9ea191567cc2ad949a3866b9dd98b1093ee934aec4c1b113a9",
    "val3.json": "d391e9e5b590688d0316fcd525f09718376e976f348da3dc60164632e58871ac",
}
TARGETS = ("pitch", "voiced", "loud", "active", "tilt")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def source_rows(source):
    for name, expected in SPLITS.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expanded manifest changed: {source / name}")
    rows = {"train": read(source / "train3.json"), "val": read(source / "val3.json")["val"]}
    train, val = rows.values()
    accepted = read(source / "accepted.json")
    counts = Counter(r["lang"] + "|" + r["emotion"] for r in train)
    if len(train) != 42462 or len(val) != 1152 or counts != accepted["accepted_by_target_label"]:
        raise ValueError("The full expanded training and validation distributions are required")
    if len({r["id"] for r in train + val}) != len(train) + len(val):
        raise ValueError("Duplicate train/validation target ID")
    if {r["emotional"] for r in train} & {r["emotional"] for r in val}:
        raise ValueError("Train and validation share a target recording")
    return rows


def clip_features(path, source):
    """Compute compact 64-point tracks once per distinct cached recording."""
    from plan_frames import reference_stats, on_grid, through_pauses
    from tracks import file_for, median, semitones, usable

    track = file_for(source, path)
    hz = np.load(track, allow_pickle=False)
    with np.load(source / "prosody" / (track.stem + ".npz"), allow_pickle=False) as ar:
        frames = {k: ar[k] for k in ("active", "tilt", "db")}
    db, tilt = reference_stats(frames)
    if not (np.isfinite(hz).all() and np.isfinite(frames["db"]).all() and np.isfinite([db, tilt]).all()):
        raise ValueError(f"Nonfinite source cache for {path}")
    def positions(n):
        return np.clip((np.arange(GRID) + .5) * n / GRID - .5, 0, n - 1)
    pos = positions(len(hz))
    audible = usable(hz)
    voiced = audible[np.rint(pos).astype(int)]
    if audible.any():
        pitch = np.interp(pos, np.flatnonzero(audible), semitones(hz[audible])).astype(np.float32)
    else:
        pitch = None
    register = median(hz) if audible.sum() >= 8 else None
    active = frames["active"][np.rint(positions(len(frames["active"]))).astype(int)]
    loud = on_grid(through_pauses(frames["db"], frames["active"]), GRID).astype(np.float32)
    return register, db, tilt, pitch, voiced, loud, active


def targets(rows, clips, text_ids):
    # Reference summary fields are the only acoustic inputs. Target features
    # live in separate arrays and are never passed into the predictor.
    from plan_frames import LOUD_CLIP, TILT_CLIP

    out = {k: [] for k in ("text_id", "labels", "regs_raw", *TARGETS)}
    for r in rows:
        register, db, ref_tilt = clips[r["ref"]][:3]
        if register is None:
            raise ValueError(f"Accepted enrollment has insufficient voiced frames: {r['id']}")
        _, _, tilt, pitch, voiced, loud, active = clips[r["emotional"]]
        out["text_id"].append(text_ids[r["text"]])
        out["labels"].append(LABELS.index(r["emotion"]))
        out["regs_raw"].append((register, db, ref_tilt))
        # The played recording oracle keeps pitch through pauses, interpolates
        # to codec time, then gates voicing and clips to +/-15 semitones.
        relative = np.zeros(GRID, dtype=np.float32) if pitch is None else np.clip(pitch - register, -24., 24.)
        out["pitch"].append(relative)
        out["voiced"].append(voiced)
        # Native relative dB is centered once, after interpolation to codec time.
        out["loud"].append(np.clip(loud - db, -LOUD_CLIP, LOUD_CLIP))
        out["active"].append(active)
        out["tilt"].append(np.clip(tilt - ref_tilt, -TILT_CLIP, TILT_CLIP))
    return {k: np.asarray(v, dtype=np.int64 if k in ("text_id", "labels") else np.float32) for k, v in out.items()}


def text_features(texts, fit, dest, device):
    from semantic_pitch import ENCODER_NAME, GRID as encoder_grid, embeddings, load_encoder

    if ENCODER_NAME != "gemma-3-270m-it" or encoder_grid != GRID:
        raise ValueError("Expected frozen gemma-3-270m-it on a 64-point grid")
    old_texts = read(fit / "texts.json")
    cache = np.load(fit / "bank.npy", mmap_mode="r", allow_pickle=False)
    if cache.shape[:2] != (len(old_texts), GRID) or cache.dtype != np.float16:
        raise ValueError("Unexpected previous Gemma bank")
    tmp = dest / "bank.part.npy"
    bank = np.lib.format.open_memmap(tmp, "w+", dtype=np.float16, shape=(len(texts), *cache.shape[1:]))
    ix = {t: i for i, t in enumerate(old_texts)}
    missing = []
    for i, t in enumerate(texts):
        if t in ix:
            bank[i] = cache[ix[t]]
        else:
            missing.append(i)
    counts = {"fit_bank": len(texts) - len(missing), "v2_bank": 0}
    previous = V2 / "prosody_context_full.npz"
    if missing and previous.is_file():
        with np.load(previous, allow_pickle=False) as ar:
            old_ix = {t: i for i, t in enumerate(ar["texts"].tolist())}
            hits = [i for i in missing if texts[i] in old_ix]
            if hits:
                if "bf16" not in ar.files:
                    raise ValueError("Unrecognized legacy feature encoding")
                vectors = ar["features"]
                if vectors.shape[1:] != bank.shape[1:]:
                    raise ValueError("Previous Gemma grid or width differs")
                for i in hits:
                    bank[i] = vectors[old_ix[texts[i]]]
                del vectors
                counts["v2_bank"] = len(hits)
                missing = [i for i in missing if texts[i] not in old_ix]
    print("Gemma cache:", counts, "to encode:", len(missing), flush=True)
    counts["newly_required"] = len(missing)
    # Small reusable chunks keep memory bounded and survive interrupted prep.
    chunk_dir = dest / "gemma"
    chunk_dir.mkdir(exist_ok=True)
    encoder = None
    for start in range(0, len(missing), 128):
        indices = missing[start:start + 128]
        subset = [texts[i] for i in indices]
        key = hashlib.sha256(json.dumps(subset, ensure_ascii=False).encode()).hexdigest()
        chunk = chunk_dir / (key + ".npz")
        if not chunk.is_file():
            if encoder is None:
                encoder = load_encoder(device)
            scratch = chunk.with_suffix(".part.npz")
            values = embeddings(subset, device, scratch, encoder=encoder)
            scratch.replace(chunk)
            del values
        with np.load(chunk, allow_pickle=False) as ar:
            if ar["texts"].tolist() != subset or "bf16" not in ar.files:
                raise ValueError(f"Wrong Gemma chunk {chunk}")
            bank[indices] = ar["features"]
        if start % 1024 == 0:
            print("Gemma sentences", start + len(indices), "/", len(missing), flush=True)
    for i in range(0, len(bank), 256):
        if not np.isfinite(bank[i:i + 256]).all():
            raise ValueError("Nonfinite text features")
    bank.flush()
    del bank
    tmp.replace(dest / "bank.npy")
    return counts


def prepare(source, dest, fit, device, workers):
    import fcntl
    rows = source_rows(source)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        metadata = dest / "joint_data.json"
        previous = read(metadata) if metadata.is_file() else None
        if previous and previous["version"] == VERSION:
            JointData(source, dest)
            print("Reusing prepared full dataset", flush=True)
            return
        all_rows = rows["train"] + rows["val"]
        # Evaluation sentences are input-only. No held-out waveform enters fitted statistics.
        texts = sorted({r["text"] for r in all_rows + read(source / "eval_cases.json")})
        text_ids = {t: i for i, t in enumerate(texts)}
        paths = sorted({r[k] for r in all_rows for k in ("ref", "emotional")})
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            tracks = pool.map(partial(clip_features, source=source), paths, chunksize=32)
            if previous:
                if previous["version"] != 1 or previous["splits"] != SPLITS or read(dest / "texts.json") != texts:
                    raise ValueError("Unknown prior data provenance; use a fresh prep directory")
                bank = np.load(dest / "bank.npy", mmap_mode="r", allow_pickle=False)
                if bank.shape[:2] != (len(texts), GRID) or bank.dtype != np.float16:
                    raise ValueError("Unexpected previous Gemma feature dimensions")
                counts = previous["features"]
                print("Reusing verified sentence bank; upgrading only acoustic targets", flush=True)
            else:
                counts = text_features(texts, fit, dest, device)
            clips = dict(zip(paths, tracks, strict=True))
        for name, split in rows.items():
            arrays = targets(split, clips, text_ids)
            if name == "train":
                registers = arrays["regs_raw"][:, 1:].astype(np.float64)
                norm = [registers.mean(0).tolist(), (registers.std(0) + .001).tolist()]
            scratch = dest / (name + ".part.npz")
            np.savez(scratch, **arrays)
            scratch.replace(dest / (name + ".npz"))
        write(dest / "texts.json", texts)
        write(metadata, dict(version=VERSION, splits=SPLITS, rows={k: len(v) for k, v in rows.items()},
                             emotions=LABELS, norm=norm, unique_texts=len(texts), features=counts))
        print("Prepared", read(metadata), flush=True)


class JointData:
    def __init__(self, source, prepared):
        source, prepared = Path(source), Path(prepared)
        self.rows = source_rows(source)
        self.meta = read(prepared / "joint_data.json")
        if (self.meta["version"] != VERSION or self.meta["splits"] != SPLITS or
                tuple(self.meta["emotions"]) != LABELS):
            raise ValueError("Prepared data provenance differs from the required full expanded split")
        self.norm = tuple(np.asarray(x, dtype=np.float32) for x in self.meta["norm"])
        texts = read(prepared / "texts.json")
        self.text_ids = {t: i for i, t in enumerate(texts)}
        self.bank = np.load(prepared / "bank.npy", mmap_mode="r", allow_pickle=False)
        if self.bank.shape[:2] != (len(texts), GRID) or self.bank.dtype != np.float16 or len(self.text_ids) != len(texts):
            raise ValueError("Text feature bank did not match its index")
        self.text_width = self.bank.shape[2]
        self.arrays = {}
        for split, rows in self.rows.items():
            with np.load(prepared / (split + ".npz"), allow_pickle=False) as ar:
                arrays = {k: ar[k] for k in ("text_id", "labels", "regs_raw", *TARGETS)}
            if (any(len(x) != len(rows) for x in arrays.values()) or
                    not np.array_equal(arrays["text_id"], [self.text_ids[r["text"]] for r in rows]) or
                    not np.array_equal(arrays["labels"], [LABELS.index(r["emotion"]) for r in rows])):
                raise ValueError(f"Prepared {split} indexes differ from source")
            self.arrays[split] = arrays

    def _features(self, text_ids, labels, raw_stats, device):
        import torch
        regs = np.asarray(raw_stats, dtype=np.float32).copy()
        regs[:, 0] = (regs[:, 0] - 7) / 8
        regs[:, 1:] = (regs[:, 1:] - self.norm[0]) / self.norm[1]
        return dict(text=torch.as_tensor(self.bank[text_ids], device=device),
                    labels=torch.as_tensor(labels, dtype=torch.long, device=device),
                    regs=torch.as_tensor(regs, device=device))

    def inputs(self, texts, emotions, enrollment_stats, device):
        """Actor-free inputs for prepared sentences and arbitrary actual enrollments."""
        if not len(texts) == len(emotions) == len(enrollment_stats):
            raise ValueError("Each sentence needs its own emotion and enrollment statistics")
        return self._features([self.text_ids[t] for t in texts], [LABELS.index(e) for e in emotions],
                              enrollment_stats, device)

    def batch(self, split, indices, device):
        import torch
        ix = np.asarray(indices, dtype=np.int64).reshape(-1)
        a = self.arrays[split]
        x = self._features(a["text_id"][ix], a["labels"][ix], a["regs_raw"][ix], device)
        y = {k: torch.as_tensor(a[k][ix], device=device) for k in TARGETS}
        return x, y


def supervised_loss(pitch, voicing_logits, loud, tilt, y):
    """Voiced pitch and active loudness in physical units, plus voicing and relative tilt."""
    import torch.nn.functional as F
    def masked(pred, truth, mask, scale):
        error = F.smooth_l1_loss(pred.float() / scale, truth / scale, reduction="none")
        return ((error * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
    return (masked(pitch, y["pitch"], y["voiced"], 8.) +
            F.binary_cross_entropy_with_logits(voicing_logits.float(), y["voiced"]) +
            .5 * masked(loud, y["loud"], y["active"], 6.) +
            .5 * F.smooth_l1_loss(tilt.float().reshape(-1) / 4., y["tilt"] / 4.))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare",))
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--fit", type=Path, default=FIT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.source, args.dest, args.fit, args.device, args.workers)
