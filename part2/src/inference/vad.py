"""Silero VAD 5.1.2 speech segments (default settings) on 16 kHz audio."""
import numpy as np

from include import config as C

_VAD = None


def vad_segments(x, sr=C.SR):
    """[(start_s, end_s)] of speech."""
    global _VAD
    import librosa
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    if _VAD is None:
        _VAD = load_silero_vad()
    s16 = librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=sr, target_sr=C.SR_16K)
    ts = get_speech_timestamps(torch.from_numpy(s16), _VAD, sampling_rate=C.SR_16K, return_seconds=True)
    return [(float(t['start']), float(t['end'])) for t in ts]
