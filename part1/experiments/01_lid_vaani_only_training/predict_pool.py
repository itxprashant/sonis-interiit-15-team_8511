"""Apply a classifier.joblib to the full Vaani Bhojpuri pool (287,456 amplitude-processed clips of the 490 h run).

shard  (GPU)  clips of lid_report.csv (status kept|filtered) in 16 contiguous blocks; block k -> CLSRIL-23 pooled
              features (saved, float32) + P(hindi). Output: <out>/parts/part_{k}of{n}.npz (idx, feats, p_hindi).
merge  (CPU)  concatenate, join metadata, write pool_predictions.csv (idx, file, district, duration_s, p_hindi,
              old filter label/prob) and pool_summary.json: clips/hours dropped per district at thresholds 0.5/0.7/0.9,
              next to the old filter.
"""
import argparse
import glob
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

LID_REPORT = Path('<earlier_run>/vaani_490h/runs/full_1gpu8/lid/lid_report.csv')
COLS = ['idx', 'file', 'audio_path', 'status', 'duration_s', 'language', 'probability_hindi', 'source_audio_filename']


def pool():
    d = pd.read_csv(LID_REPORT, usecols=COLS)
    d = d[d['status'].isin(['kept', 'filtered'])].sort_values('idx').reset_index(drop=True)
    d['district'] = d['source_audio_filename'].str.split('_').str[3:5].str.join('_')
    return d


def shard(a):
    from features import Encoder, wav_features
    target = a.out / 'parts' / f'part_{a.k}of{a.n}.npz'
    if target.exists():
        print('already done', flush=True)
        return
    d = pool()
    blocks = np.array_split(np.arange(len(d)), a.n)
    mine = d.iloc[blocks[a.k]]
    art = joblib.load(a.classifier)
    enc = Encoder(art['encoder'])
    print(f'shard {a.k}/{a.n}: {len(mine)} clips', flush=True)
    feats, srs = wav_features(mine['audio_path'].tolist(), enc, log_every=2000)
    clf = art['classifier']
    p = clf.predict_proba(feats)[:, list(clf.classes_).index('hindi')]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix('.tmp.npz')
    np.savez(tmp, idx=mine['idx'].to_numpy(), feats=feats, p_hindi=p)
    tmp.replace(target)
    print(json.dumps({'shard': a.k, 'clips': len(mine), 'sample_rates': sorted(srs)}), flush=True)


def merge(a):
    d = pool()
    parts_dir = (a.parts or a.out) / 'parts'
    files = sorted(glob.glob(str(parts_dir / f'part_*of{a.n}.npz')))
    if len(files) != a.n:
        raise RuntimeError(f'{len(files)} of {a.n} parts')
    clf = joblib.load(a.classifier)['classifier'] if a.parts else None   # rescore saved features with a new head
    idx, ph = [], []
    for f in files:
        z = np.load(f)
        idx.append(z['idx'])
        ph.append(clf.predict_proba(z['feats'])[:, list(clf.classes_).index('hindi')] if clf is not None else z['p_hindi'])
    a.out.mkdir(parents=True, exist_ok=True)
    s = pd.Series(np.concatenate(ph), index=np.concatenate(idx))
    if s.index.duplicated().any() or len(s) != len(d):
        raise RuntimeError(f'{len(s)} predictions for {len(d)} clips (duplicates: {s.index.duplicated().sum()})')
    d['p_hindi'] = d['idx'].map(s)
    d.drop(columns=['audio_path']).rename(columns={'language': 'old_label', 'probability_hindi': 'old_p_hindi'}).to_csv(
        a.out / 'pool_predictions.csv', index=False)
    H = d['duration_s'].sum() / 3600
    res = {'classifier': str(a.classifier), 'clips': len(d), 'hours': H,
           'old_filter': {'dropped_clips': int((d['language'] == 'hindi').sum()),
                          'dropped_hours': float(d.loc[d['language'] == 'hindi', 'duration_s'].sum() / 3600)},
           'by_threshold': {}}
    for t in (0.5, 0.7, 0.9):
        drop = d['p_hindi'] > t
        res['by_threshold'][str(t)] = {'dropped_clips': int(drop.sum()), 'dropped_share_clips': float(drop.mean()),
                                       'dropped_hours': float(d.loc[drop, 'duration_s'].sum() / 3600),
                                       'kept_hours': float(d.loc[~drop, 'duration_s'].sum() / 3600),
                                       'agreement_with_old_filter': float((drop == (d['language'] == 'hindi')).mean())}
    dist = d.groupby('district').apply(lambda g: pd.Series({
        'clips': len(g), 'hours': g['duration_s'].sum() / 3600,
        'drop_share_0.5': (g['p_hindi'] > 0.5).mean(), 'drop_share_0.7': (g['p_hindi'] > 0.7).mean(),
        'old_drop_share': (g['language'] == 'hindi').mean()}), include_groups=False).sort_values('hours', ascending=False)
    dist.to_csv(a.out / 'pool_by_district.csv')
    res['by_district'] = dist.round(3).to_dict('index')
    (a.out / 'pool_summary.json').write_text(json.dumps(res, indent=2, default=float) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'by_district'}, indent=2, default=float))
    print(dist.round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cmd', choices=['shard', 'merge'])
    p.add_argument('--classifier', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--parts', type=Path, help='merge only: rescore the saved features in <parts>/parts with --classifier')
    a = p.parse_args()
    {'shard': shard, 'merge': merge}[a.cmd](a)


if __name__ == '__main__':
    main()
