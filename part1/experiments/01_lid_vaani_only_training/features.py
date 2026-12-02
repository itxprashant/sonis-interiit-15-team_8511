"""CLSRIL-23 pooled features, computed exactly as the old filter does (src_pipeline_final/lid.py):
mono -> 16 kHz (resample_poly) -> per-clip waveform standardisation -> frozen Wav2Vec2Model (CLSRIL-23) ->
last_hidden_state -> concat(mean, population std) over time = 1,536 float32.

Two sources:  parquet rows (split CSVs: shard + source_row; audio bytes read from the Vaani parquet) and WAV paths.
"""
import io
from math import gcd
from pathlib import Path

import numpy as np

ENCODER = Path('<earlier_run>/vaani_490h/model_final/lid/clsril23-hf')
VAANI = Path('<data>/vaani/audio')


def to_16k(samples, sr):
    from scipy.signal import resample_poly
    samples = samples.mean(axis=1) if samples.ndim > 1 else samples
    if sr != 16000:
        g = gcd(sr, 16000)
        samples = resample_poly(samples, 16000 // g, sr // g)
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    if not samples.size or not np.isfinite(samples).all() or len(samples) < 400:
        raise ValueError('empty, non-finite or < 25 ms audio')
    return samples


class Encoder:
    def __init__(self, path=ENCODER, device='cuda'):
        import torch
        from transformers import Wav2Vec2Model
        self.torch, self.device = torch, device
        self.model = Wav2Vec2Model.from_pretrained(str(path), local_files_only=True).eval().to(device)

    def __call__(self, wav16):
        torch = self.torch
        x = torch.from_numpy(wav16).unsqueeze(0).to(self.device)
        x = (x - x.mean()) / torch.sqrt(x.var(unbiased=False) + 1e-7)
        with torch.inference_mode():
            z = self.model(x).last_hidden_state[0].float().cpu().numpy()
        if z.shape[1] != 768 or not np.isfinite(z).all():
            raise ValueError('bad CLSRIL features')
        return np.concatenate([z.mean(0), z.std(0)]).astype(np.float32)


def parquet_features(rows, enc, log_every=500):
    """rows: DataFrame with config, shard, source_row. Returns (features [N,1536], sample_rates set)."""
    import pyarrow.parquet as pq
    import soundfile as sf
    feats = np.zeros((len(rows), 1536), dtype=np.float32)
    srs, done = set(), 0
    for (config, shard), g in rows.groupby(['config', 'shard'], sort=False):
        table = pq.read_table(VAANI / config / shard, columns=['audio'])
        audio = table.column('audio').to_pylist()
        for pos, r in zip(g.index, g['source_row'].astype(int)):
            x, sr = sf.read(io.BytesIO(audio[r]['bytes']), dtype='float32', always_2d=True)
            srs.add(sr)
            feats[rows.index.get_loc(pos)] = enc(to_16k(x, sr))
            done += 1
            if done % log_every == 0:
                print(f'features {done}/{len(rows)}', flush=True)
        del table, audio
    return feats, srs


def wav_features(paths, enc, log_every=500):
    import soundfile as sf
    feats = np.zeros((len(paths), 1536), dtype=np.float32)
    srs = set()
    for i, path in enumerate(paths):
        x, sr = sf.read(path, dtype='float32', always_2d=True)
        srs.add(sr)
        feats[i] = enc(to_16k(x, sr))
        if (i + 1) % log_every == 0:
            print(f'features {i + 1}/{len(paths)}', flush=True)
    return feats, srs
