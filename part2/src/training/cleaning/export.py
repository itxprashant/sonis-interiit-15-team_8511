"""Round-4 cleaning, per shard: export the original audio, and after denoising + loudness collect the results.

  python -m src.training.cleaning.export export K WORK G   -> WORK/orig/<g>/<safe>.wav (mono, PCM16, source rate)
  python -m src.training.cleaning.export finish K WORK     -> final/clean/wav/<K>/<safe>.wav + final/clean/done/<K>.parquet
K = a clip shard (0..239) or a prompt shard (p0..p39). Clips are decoded from the dataset parquet bytes exactly as the
token stage decodes them, split round-robin into G groups for parallel denoising / loudness. Seed-VC-only Hindi /
Tamil clips (roles == "vc") are NOT cleaned (Seed-VC trains on the shared + Bhojpuri + English clips); they get
ok = False and so leave the round-4 manifests. `finish` converts the loudness stage's float output to PCM16.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from src.training.cleaning.union import CLEAN
from src.training.common import decode, row_group_column


def is_prompt_shard(k):
    return str(k).startswith('p')


def cleaned_rows(d):
    """Clip rows the cleaning processes: all but the Seed-VC-only hi / ta clips."""
    return d[~((d.roles == 'vc') & d.lang.isin(['hi', 'ta']))]


def export(k, work, groups):
    work = Path(work)
    n = bad = 0
    if is_prompt_shard(k):
        for r in pd.read_parquet(CLEAN / 'pshards' / f'{k}.parquet').itertuples():
            try:
                wav, sr = sf.read(r.wav, dtype='float32', always_2d=True)
                o = work / 'orig' / str(n % groups) / f'{r.safe}.wav'
                o.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(o), np.clip(wav.mean(1), -1, 1), sr, subtype='PCM_16')
                n += 1
            except Exception as e:
                bad += 1
                print(f'export error {r.wav}: {e}', flush=True)
    else:
        d = cleaned_rows(pd.read_parquet(CLEAN / 'shards' / f'{k}.parquet'))
        for (pf, rg, col), g in d.groupby(['parquet', 'rg', 'audio_col']):
            c = row_group_column(pf, rg, col)
            for r in g.itertuples():
                try:
                    wav, sr = decode(c[int(r.idx)].as_py()['bytes'])
                    o = work / 'orig' / str(n % groups) / f'{r.safe}.wav'
                    o.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(o), np.clip(wav, -1, 1), sr, subtype='PCM_16')
                    n += 1
                except Exception as e:
                    bad += 1
                    print(f'export error {r.clip_id}: {e}', flush=True)
    print(f'shard {k}: exported {n} ({bad} errors)', flush=True)


def finish(k, work):
    d = pd.read_parquet(CLEAN / ('pshards' if is_prompt_shard(k) else 'shards') / f'{k}.parquet')
    out = CLEAN / 'wav' / str(k)
    out.mkdir(parents=True, exist_ok=True)
    loud = {p.stem: p for p in Path(work).glob('loud/*/final/*.wav')}
    paths, ok = [], []
    for s in d.safe:
        p = loud.get(s)
        if p is None:
            paths.append(None)
            ok.append(False)
            continue
        y, sr = sf.read(str(p), dtype='float32')
        o = out / f'{s}.wav'
        sf.write(str(o), np.clip(y, -1, 1), sr, subtype='PCM_16')
        paths.append(str(o))
        ok.append(True)
    d['clean_wav'], d['ok'] = paths, ok
    (CLEAN / 'done').mkdir(exist_ok=True)
    cols = ['wav', 'safe', 'clean_wav', 'ok'] if is_prompt_shard(k) else \
        ['clip_id', 'safe', 'lang', 'dataset', 'roles', 'duration', 'text', 'clean_wav', 'ok']
    d[cols].to_parquet(CLEAN / 'done' / f'{k}.parquet', index=False)
    print(f'shard {k}: {sum(ok)} / {len(d)} processed -> {out}', flush=True)


if __name__ == '__main__':
    from include.seeding import seed_everything
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='step', required=True)
    e = sub.add_parser('export', help='export the original audio of shard K into WORK/orig/<g>/')
    f = sub.add_parser('finish', help='collect the processed audio of shard K into final/clean/')
    for p in (e, f):
        p.add_argument('shard', help='clip shard 0..239 or prompt shard p0..p39')
        p.add_argument('work', help='scratch folder of this shard')
    e.add_argument('groups', type=int, help='number of parallel denoise / loudness groups')
    a = ap.parse_args()
    seed_everything(0)
    if a.step == 'export':
        export(a.shard, a.work, a.groups)
    else:
        finish(a.shard, a.work)
