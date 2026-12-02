"""Processed (denoised + loudness) audio for the training loaders (round 4).

When the environment variable CLEAN_MAP names a parquet with columns parquet, rg, idx, audio_col, clean_wav (built by
src.training.cleaning.build_map), the loaders (src.training.tokens.*, src.training.seedvc.data) read a clip from its
clean_wav instead of decoding the dataset parquet bytes. PROMPT_MAP (columns wav, clean_wav) does the same for prompt
WAV files. Without them nothing changes.
"""
import os

_LOC, _PROMPT = None, None


def loc_table(d):
    """DataFrame -> {(parquet, rg, idx, audio_col): clean_wav}."""
    return {(a, int(b), int(c), e): w for a, b, c, e, w in zip(d.parquet, d.rg, d.idx, d.audio_col, d.clean_wav)}


def by_loc():
    """{(parquet, rg, idx, audio_col): clean_wav}, or {} when CLEAN_MAP is unset."""
    global _LOC
    if _LOC is None:
        p = os.environ.get('CLEAN_MAP')
        if not p:
            _LOC = {}
        else:
            import pandas as pd
            _LOC = loc_table(pd.read_parquet(p, columns=['parquet', 'rg', 'idx', 'audio_col', 'clean_wav']))
    return _LOC


def prompt_map():
    """{prompt wav: processed wav}, or {} when PROMPT_MAP is unset."""
    global _PROMPT
    if _PROMPT is None:
        p = os.environ.get('PROMPT_MAP')
        if not p:
            _PROMPT = {}
        else:
            import pandas as pd
            d = pd.read_parquet(p, columns=['wav', 'clean_wav'])
            _PROMPT = dict(zip(d.wav, d.clean_wav))
    return _PROMPT


def reset():
    """Forget the cached maps (tests; a new CLEAN_MAP / PROMPT_MAP in the same process)."""
    global _LOC, _PROMPT
    _LOC, _PROMPT = None, None


def read_clean(path):
    """(mono float32, sr) of a processed WAV."""
    import soundfile as sf
    wav, sr = sf.read(path, dtype='float32', always_2d=True)
    return wav.mean(1), sr
