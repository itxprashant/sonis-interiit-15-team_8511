"""Small helpers shared by the training stages (pure functions; the audio / text basics come from include/)."""
import io

import numpy as np

from include.audio import GAP, load16, load24, peak  # noqa: F401  (re-exported)
from include.text import hkey, norm_text, safe, sha  # noqa: F401
from include.cer import cer  # noqa: F401
from include.models import unit  # noqa: F401
from src.training import settings as S


def gender3(s):
    """'female'/'male'/'f'/'m'/'0'/'1' -> 'f' | 'm' | 'u' (unknown)."""
    s = str(s or '').lower()
    return {'f': 'f', 'm': 'm', '0': 'f', '1': 'm'}.get(s[:1], 'u')


def gender2(s):
    """'female'/'male'/'f'/'m' -> 'f' | 'm' | None."""
    return {'female': 'f', 'male': 'm', 'f': 'f', 'm': 'm'}.get(str(s or '').lower())


def decode(blob):
    """Audio bytes from a dataset parquet -> (mono float32, sr): soundfile, else librosa."""
    import soundfile as sf
    try:
        wav, sr = sf.read(io.BytesIO(blob), dtype='float32', always_2d=True)
        return wav.mean(1), sr
    except Exception:
        import librosa
        return librosa.load(io.BytesIO(blob), sr=None, mono=True)


def decode24(blob):
    """Bytes -> mono, 24 kHz, peak 0.9 (the decoded-clip cache format)."""
    import librosa
    wav, sr = decode(blob)
    if sr != S.SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=S.SR)
    return peak(wav)


def row_group_column(parquet, rg, col):
    """The audio column of one row group of a dataset parquet (relative to P2_DATA_DIR)."""
    import pyarrow.parquet as pq
    return pq.ParquetFile(S.DATA_DIR / parquet).read_row_group(int(rg), columns=[col]).column(0)


def wav_cache(cid):
    """Decoded 24 kHz clip of a training clip id (shared by both systems)."""
    return S.SHARED / 'wav' / f'{safe(cid)}.wav'


def write_concat(paths, out):
    """Clips joined with 0.3 s gaps, 24 kHz PCM16; returns the duration in seconds."""
    import soundfile as sf
    parts = []
    for p in paths:
        parts += [load24(p), GAP]
    wav = np.concatenate(parts[:-1])
    sf.write(str(out), wav, S.SR, subtype='PCM_16')
    return len(wav) / S.SR


def temperature_targets(hours, max_hours, temperature):
    """Per-language hour targets: share ~ hours ** T of min(total, max_hours * n_lang), capped at each language's
    hours and at max_hours (pandas Series in, Series out)."""
    w = hours ** temperature
    return (w / w.sum() * min(hours.sum(), max_hours * len(hours))).clip(upper=hours).clip(upper=max_hours)


def reps(w, rng):
    """floor(w) copies plus one more with probability frac(w)."""
    n = int(np.floor(w))
    return n + (1 if rng.random() < w - n else 0)


def load_heldout():
    """(normalised held-out texts, held-out speaker ids) from P2_HELDOUT_DIR; empty sets when absent."""
    texts, spk = set(), set()
    t, s = S.HELDOUT_DIR / 'texts.txt', S.HELDOUT_DIR / 'speakers.txt'
    if t.exists():
        texts = {norm_text(x) for x in t.read_text(encoding='utf-8').splitlines()} - {''}
    if s.exists():
        spk = {x.strip() for x in s.read_text(encoding='utf-8').splitlines()} - {''}
    return texts, spk


def heldout_speaker(speakers, ids):
    """Boolean Series: the speaker string equals or ends with a held-out id (eval items name speakers by suffix)."""
    return speakers.astype(str).map(lambda x: any(x == e or x.endswith(e) for e in ids))
