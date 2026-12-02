"""Round-4 CER filter, per cleaning shard (GPU): ASR of the PROCESSED (denoised + loudness) hi / ta / en clips, CER
against the clip's own transcript with the PS normalisation (include.cer).

  python -m src.training.cleaning.asr_filter K      -> final/clean/asr/<K>.parquet (clip_id, lang, asr_hyp, cer)

ASR per language: hi / ta -> indic-transcribe-flex, ONE beam (greedy), native-script prompt; en -> whisper-large-v3.
Bhojpuri is not scored (the Part 1 manifest already filters by ASR confidence). A clip the ASR cannot process gets
cer = NaN and is KEPT by the filter (build_map drops only cer > 0.3).
"""
import argparse

import numpy as np
import pandas as pd

from src.training.cleaning.union import CLEAN
from src.training.common import cer


def to_score(done):
    """Rows of a finished shard that the filter scores: processed hi / ta / en clips."""
    return done[done.ok & done.lang.isin(['hi', 'ta', 'en'])]


def score(rows, asr, langs):
    out = []
    for r in rows[rows.lang.isin(langs)].itertuples():
        try:
            h = asr(r.clean_wav, r.lang)
            out.append((r.clip_id, r.lang, h, cer(r.text, h)))
        except Exception as e:
            out.append((r.clip_id, r.lang, f'ERROR {e}'[:200], np.nan))
    return out


def main(k):
    from include.seeding import seed_everything
    seed_everything(0)
    d = to_score(pd.read_parquet(CLEAN / 'done' / f'{k}.parquet'))
    rows = []
    if d.lang.isin(['hi', 'ta']).any():
        import torch
        from src.training.models import GreedyIndicASR
        asr = GreedyIndicASR()
        rows += score(d, asr, ['hi', 'ta'])
        del asr
        torch.cuda.empty_cache()
    if (d.lang == 'en').any():
        from src.training.models import Whisper
        rows += score(d, Whisper(), ['en'])
    out = pd.DataFrame(rows, columns=['clip_id', 'lang', 'asr_hyp', 'cer'])
    (CLEAN / 'asr').mkdir(exist_ok=True)
    out.to_parquet(CLEAN / 'asr' / f'{k}.parquet', index=False)
    c = out.cer
    print(f'shard {k}: {len(out)} scored; CER median {c.median():.3f}; > 0.3: {(c > 0.3).sum()}; unscored '
          f'{c.isna().sum()}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('shard', help='cleaning shard K (0..239)')
    main(ap.parse_args().shard)
