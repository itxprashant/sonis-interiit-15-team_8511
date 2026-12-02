"""Compute CLSRIL-23 pooled features for the train/valid/test split CSVs (audio read from the Vaani parquet).
Writes <out>/{split}.npy (N x 1536, float32, rows in CSV order) and a copy of each CSV. Skips splits already done."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from features import ENCODER, Encoder, parquet_features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    enc = Encoder(ENCODER)
    info = {}
    for s in ('train', 'valid', 'test'):
        if (a.out / f'{s}.npy').exists():
            print(f'{s}: already extracted', flush=True)
            continue
        rows = pd.read_csv(a.splits / f'{s}.csv')
        feats, srs = parquet_features(rows, enc)
        np.save(a.out / f'{s}.npy', feats)
        shutil.copy(a.splits / f'{s}.csv', a.out / f'{s}.csv')
        info[s] = {'clips': len(rows), 'source_sample_rates': sorted(srs)}
        print(s, info[s], flush=True)
    (a.out / 'extract_info.json').write_text(json.dumps({'encoder': str(ENCODER), **info}, indent=2) + '\n')


if __name__ == '__main__':
    main()
