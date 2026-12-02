"""Seed-VC training data straight from the dataset parquet files (no WAV export).

With a clean map (round 4: src.training.cleaning.cleanmap, set by --clean_map / CLEAN_MAP) a clip is read from its
processed (denoised + loudness) WAV instead of the parquet bytes.

Random access into parquet is expensive (a row group's whole audio column is read at once), so this is an
IterableDataset: each worker walks row groups in a shuffled order, decodes the selected rows of a row group once,
and feeds a shuffle buffer. Cross-utterance references come from a small per-speaker cache of recently decoded
clips; when a speaker has no other clip at hand the sample falls back to upstream's same-utterance prefix.

Each sample: wave (22.05 kHz float32) = [ref | target] (cross) or [target] (same), and n_ref (samples of ref).
"""
import io
import math
import random
from collections import OrderedDict, defaultdict, deque

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import IterableDataset, get_worker_info

from src.training import settings as S

DATA = S.DATA_DIR

SR = 22050


def decode(blob):
    """Bytes -> mono float32 at 22.05 kHz, or None. wav/flac via soundfile; others via torchaudio (ffmpeg)."""
    try:
        wav, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        wav = torch.from_numpy(wav.mean(1))
    except Exception:
        try:
            w, sr = torchaudio.load(io.BytesIO(blob))
            wav = w.mean(0)
        except Exception:
            return None
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    pk = float(wav.abs().max()) if wav.numel() else 0.0
    if pk <= 1e-4:
        return None
    return (wav / pk * 0.95).numpy()   # mel_spectrogram expects [-1, 1]


class ParquetClips(IterableDataset):
    def __init__(self, manifest: pd.DataFrame, cross_prob=0.5, ref_sec=(3.0, 10.0), max_target_sec=15.0,
                 min_sec=1.5, buffer=256, speaker_cache=4, seed=0):
        m = manifest[(manifest.duration >= min_sec)].copy()
        if "repeat" not in m:
            m["repeat"] = 1
        # a row group of a manifest with repeat r is listed r times, so its clips are visited r times per epoch,
        # at independent positions of the shuffled group order
        self.groups = [(p, int(rg), col, g[["idx", "speaker", "clip_id"]].values.tolist())
                       for (p, rg, col), g in m.groupby(["parquet", "rg", "audio_col"])
                       for _ in range(int(g["repeat"].max()))]
        self.n_clips = int(m["repeat"].sum())
        self.cross_prob, self.ref_sec, self.max_t = cross_prob, ref_sec, max_target_sec
        self.min_sec, self.buffer, self.cache_n, self.seed = min_sec, buffer, speaker_cache, seed
        self.epoch = 0
        self.stats = defaultdict(int)

    def set_epoch(self, e):
        self.epoch = e

    def _clips(self, groups, rng):
        for gi, (p, rg, col, rows) in enumerate(groups):
            if gi % 25 == 0 and gi:
                wi = get_worker_info()
                print(f"[data worker {wi.id if wi else 0}] row groups {gi}/{len(groups)} {dict(self.stats)}",
                      flush=True)
            from src.training.cleaning.cleanmap import by_loc
            cm = by_loc()                      # processed WAVs when CLEAN_MAP is set (else {})
            column = None
            if not all((p, int(rg), int(idx), col) in cm for idx, _, _ in rows):
                try:
                    column = pq.ParquetFile(DATA / p).read_row_group(rg, columns=[col]).column(0)
                except Exception:
                    self.stats["bad_rowgroup"] += 1
                    continue
            rng.shuffle(rows)
            for idx, spk, cid in rows:
                ck = (p, int(rg), int(idx), col)
                if ck in cm:
                    with open(cm[ck], "rb") as fh:
                        a = {"bytes": fh.read()}
                else:
                    a = column[int(idx)].as_py()
                wav = decode(a["bytes"]) if a and a.get("bytes") else None
                if wav is None:
                    self.stats["undecodable"] += 1
                    continue
                if len(wav) < self.min_sec * SR:
                    continue
                yield spk, cid, wav

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = random.Random(self.seed * 1000003 + self.epoch * 101 + wid)
        groups = self.groups[wid::nw]
        rng.shuffle(groups)
        cache = defaultdict(lambda: deque(maxlen=self.cache_n))   # speaker -> recent (clip_id, wav)
        lru = OrderedDict()
        buf = []
        for spk, cid, wav in self._clips(groups, rng):
            tgt = wav[: int(self.max_t * SR)]
            sample = None
            if rng.random() < self.cross_prob:
                others = [w for c, w in cache[spk] if c != cid and len(w) >= self.ref_sec[0] * SR]
                if others:
                    ref = rng.choice(others)
                    n_ref = int(min(len(ref), rng.uniform(*self.ref_sec) * SR))
                    off = rng.randint(0, len(ref) - n_ref)
                    sample = (np.concatenate([ref[off:off + n_ref], tgt]).astype(np.float32), n_ref)
                    self.stats["cross"] += 1
                else:
                    self.stats["cross_unavailable"] += 1
            if sample is None:
                sample = (tgt.astype(np.float32), 0)
                self.stats["same"] += 1
            cache[spk].append((cid, wav[: int(self.ref_sec[1] * SR) * 2]))
            lru[spk] = True
            lru.move_to_end(spk)
            while len(lru) > 512:                       # bound memory: forget the oldest speakers
                old, _ = lru.popitem(last=False)
                cache.pop(old, None)
            buf.append(sample)
            if len(buf) >= self.buffer:
                yield buf.pop(rng.randrange(len(buf)))
        rng.shuffle(buf)
        yield from buf


def collate(batch):
    n = max(len(w) for w, _ in batch)
    waves = torch.zeros(len(batch), n)
    lens = torch.zeros(len(batch), dtype=torch.long)
    n_ref = torch.zeros(len(batch), dtype=torch.long)
    for i, (w, r) in enumerate(batch):
        waves[i, :len(w)] = torch.from_numpy(w)
        lens[i], n_ref[i] = len(w), r
    return waves, lens, n_ref


def load_manifest(path_or_dir, census_smoke=False, limit=None):
    from pathlib import Path
    p = Path(path_or_dir)
    if census_smoke:
        df = pd.concat([pd.read_parquet(f) for f in sorted(p.glob("*.parquet"))], ignore_index=True)
        df = df[df.duration.between(1.5, 15) & df.lang.isin(["hi", "ta", "en"])]
    else:
        df = pd.read_parquet(p)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=0)
    return df


def load_manifests(spec):
    """'path[:repeat],path[:repeat]' -> one manifest with a 'repeat' column."""
    parts = []
    for item in spec.split(","):
        path, _, r = item.partition(":")
        df = pd.read_parquet(path)
        df["repeat"] = int(r or 1)
        parts.append(df)
        print(f"manifest {path}: {len(df)} clips x {int(r or 1)}", flush=True)
    return pd.concat(parts, ignore_index=True)


def steps_per_epoch(n_clips, batch):
    return math.ceil(n_clips / batch)
