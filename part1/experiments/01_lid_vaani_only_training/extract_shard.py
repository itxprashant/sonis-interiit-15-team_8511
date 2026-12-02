"""Compute CLSRIL-23 pooled features for ONE shard (job k of n) of the task list in tasks.py.
Writes <out>/part_{k}of{n}.npz with arrays set, set_row, feats. Re-running a finished shard is a no-op."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from features import ENCODER, VAANI, Encoder, to_16k
from tasks import assign, build_tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f'part_{a.k}of{a.n}.npz'
    if target.exists():
        print('already done', flush=True)
        return
    tasks = build_tasks(a.splits)
    mine = tasks[assign(tasks, a.n) == a.k]
    print(f'shard {a.k}/{a.n}: {len(mine)} of {len(tasks)} clips '
          f'({(mine["kind"] == "parquet").sum()} parquet, {(mine["kind"] == "wav").sum()} wav)', flush=True)
    enc = Encoder(ENCODER)
    feats = np.zeros((len(mine), 1536), dtype=np.float32)
    pos = {i: j for j, i in enumerate(mine.index)}
    srs, done = set(), 0
    for (config, shard), g in mine[mine['kind'] == 'parquet'].groupby(['config', 'shard']):
        audio = pq.read_table(VAANI / config / shard, columns=['audio']).column('audio').to_pylist()
        for i, r in zip(g.index, g['source_row']):
            x, sr = sf.read(io.BytesIO(audio[r]['bytes']), dtype='float32', always_2d=True)
            srs.add(sr)
            feats[pos[i]] = enc(to_16k(x, sr))
            done += 1
        del audio
        print(f'{done}/{len(mine)}', flush=True)
    for i, path in mine.loc[mine['kind'] == 'wav', 'path'].items():
        x, sr = sf.read(path, dtype='float32', always_2d=True)
        srs.add(sr)
        feats[pos[i]] = enc(to_16k(x, sr))
        done += 1
        if done % 500 == 0:
            print(f'{done}/{len(mine)}', flush=True)
    tmp = target.with_suffix('.tmp.npz')
    np.savez(tmp, set=mine['set'].to_numpy().astype(str), set_row=mine['set_row'].to_numpy(), feats=feats)
    tmp.replace(target)
    print(json.dumps({'shard': a.k, 'clips': len(mine), 'sample_rates': sorted(srs)}), flush=True)


if __name__ == '__main__':
    main()
