"""Audio helpers shared by every stage.

load24 is how the pipeline reads any clip it feeds a model: mono, resampled to 24 kHz (librosa), peak-normalised to
0.9. load16 resamples that to 16 kHz (speaker and ASR models). pcm16 reproduces a write + read of a 16-bit WAV
exactly, because the pipeline's stages exchange 16-bit files and the quantisation is part of its output.
"""
import io
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from include import config as C

GAP = np.zeros(int(C.GAP_S * C.SR), dtype=np.float32)


def peak(wav, target=C.PEAK):
    """Scale to the given peak (1e-7 guards silence)."""
    return (wav / (np.max(np.abs(wav)) + 1e-7) * target).astype(np.float32)


def load24(path):
    """Mono, 24 kHz, peak-normalised to 0.9."""
    import librosa
    return peak(librosa.load(str(path), sr=C.SR)[0])


def load16(path):
    """load24, then resampled to 16 kHz."""
    import librosa
    return librosa.resample(load24(path), orig_sr=C.SR, target_sr=C.SR_16K)


def read_mono(path):
    """(mono float32 signal, sample rate) at the file's own rate; channels are averaged."""
    x, sr = sf.read(str(path), dtype='float32', always_2d=True)
    return x.mean(axis=1), sr


def write_wav_atomic(path, wav, sr, subtype='PCM_16'):
    """A WAV written under a temporary name in the same folder, then renamed into place: parallel slices of one batch
    share the work folder, so a reader never sees a half-written file (the bytes are those of sf.write to the path)."""
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    sf.write(str(tmp), wav, sr, subtype=subtype, format='WAV')
    os.replace(tmp, path)


def write_pcm16(path, wav, sr=C.SR):
    write_wav_atomic(path, np.asarray(wav, dtype=np.float32), sr, 'PCM_16')


def pcm16(wav, sr=C.SR):
    """The signal after a 16-bit WAV write and read (soundfile, as the stages exchange files)."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(wav, dtype=np.float32), sr, subtype='PCM_16', format='WAV')
    buf.seek(0)
    return sf.read(buf, dtype='float32')[0]


def concat_with_gaps(wavs, gap=GAP):
    """Clips joined with the 0.3 s gap between consecutive ones."""
    parts = []
    for w in wavs:
        parts += [w, gap]
    return np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)
