"""Merge the N shard files into one feature matrix per set, aligned with that set's row table, and check that every
task was computed exactly once. Writes <out>/{train,valid,test,eval500,asrset}.npy + the matching .csv tables."""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from tasks import build_tasks, set_tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', type=Path, required=True)
    p.add_argument('--parts', type=Path, required=True)
    p.add_argument('--n', type=int, required=True)
    a = p.parse_args()
    files = sorted(glob.glob(str(a.parts / f'part_*of{a.n}.npz')))
    if len(files) != a.n:
        raise RuntimeError(f'{len(files)} of {a.n} shard files present')
    tables = set_tables(a.splits)
    n_tasks = len(build_tasks(a.splits))
    out = {s: np.full((len(t), 1536), np.nan, dtype=np.float32) for s, t in tables.items()}
    seen = 0
    for f in files:
        z = np.load(f)
        for s, r, v in zip(z['set'], z['set_row'], z['feats']):
            if not np.isnan(out[s][r, 0]):
                raise RuntimeError(f'duplicate feature for {s} row {r}')
            out[s][r] = v
            seen += 1
    if seen != n_tasks:
        raise RuntimeError(f'{seen} features merged, {n_tasks} tasks expected')
    for s, m in out.items():
        if np.isnan(m).any() or not np.isfinite(m).all():
            raise RuntimeError(f'{s}: missing or non-finite features')
        np.save(a.parts / f'{s}.npy', m)
        tables[s].to_csv(a.parts / f'{s}.csv', index=False)
    print(json.dumps({s: list(m.shape) for s, m in out.items()}), flush=True)


if __name__ == '__main__':
    main()
