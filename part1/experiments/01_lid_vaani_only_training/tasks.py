"""The full list of clips whose CLSRIL-23 features are needed, and a deterministic split of it into N GPU shards.

Sets: train / valid / test (parquet rows from the split CSVs), eval500 (the 500 comparison clips) and asrset (the
transcribed ASR clips with per-clip CER), the last two as amplitude-processed WAV paths (what the old filter saw).
Shard assignment: parquet rows are grouped by parquet file (each file is read once, by one job); group g -> job g % N.
WAV rows in blocks of 100 consecutive rows; block b -> job b % N. Every job builds the identical list.
"""
from pathlib import Path

import pandas as pd

M = Path('<earlier_run>')
EVAL500 = M / 'captioner_lid_500/data/manifest.csv'
ASR_DETAILS = Path('<lid_study>/lid_eval/results/preasr_lid_v1/details/asr_with_lid.csv')
LID_REPORT = M / 'vaani_490h/runs/full_1gpu8/lid/lid_report.csv'
SPLITS = ('train', 'valid', 'test')


def set_tables(splits_dir):
    """The row tables of every set, in the order their feature matrices are stored."""
    t = {s: pd.read_csv(Path(splits_dir) / f'{s}.csv') for s in SPLITS}
    t['eval500'] = pd.read_csv(EVAL500, dtype={'idx': str})
    d = pd.read_csv(ASR_DETAILS)
    paths = pd.read_csv(LID_REPORT, usecols=['idx', 'audio_path']).set_index('idx')['audio_path']
    d['amp_audio_path'] = d['idx'].map(paths)
    if d['amp_audio_path'].isna().any():
        raise ValueError('ASR clips without an amplitude-processed WAV')
    t['asrset'] = d
    return t


def build_tasks(splits_dir):
    t = set_tables(splits_dir)
    rows = []
    for s in SPLITS:
        for i, r in t[s].iterrows():
            rows.append({'set': s, 'set_row': i, 'kind': 'parquet', 'config': r['config'], 'shard': r['shard'],
                         'source_row': int(r['source_row']), 'path': ''})
    for s, col in (('eval500', 'audio_path'), ('asrset', 'amp_audio_path')):
        for i, p in enumerate(t[s][col]):
            rows.append({'set': s, 'set_row': i, 'kind': 'wav', 'config': '', 'shard': '', 'source_row': -1, 'path': p})
    return pd.DataFrame(rows)


def assign(tasks, n):
    job = pd.Series(-1, index=tasks.index)
    pq = tasks['kind'] == 'parquet'
    files = sorted(set(zip(tasks.loc[pq, 'config'], tasks.loc[pq, 'shard'])))
    fid = {f: i for i, f in enumerate(files)}
    job[pq] = [fid[(c, s)] % n for c, s in zip(tasks.loc[pq, 'config'], tasks.loc[pq, 'shard'])]
    wav = tasks.index[tasks['kind'] == 'wav']
    job[wav] = [(k // 100) % n for k in range(len(wav))]
    return job
