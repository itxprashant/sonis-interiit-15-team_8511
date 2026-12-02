"""Build speaker-disjoint, class-balanced Vaani Hindi vs Vaani Bhojpuri splits (metadata only, no audio decoded).

Hindi    = Vaani 'Hindi' config, Jharkhand shards only (Sahebganj + Jamtara: nearest on-disk Hindi to the Bhojpuri belt).
Bhojpuri = Vaani 'Bhojpuri' config, all 143 shards (all districts), EXCLUDING
           * every clip with a transcript (that set is the held-out ASR-CER evaluation set), and
           * the 500 clips of the captioner/LID comparison set (agreement evaluation).
Label    = the Vaani config the clip comes from (some 'Bhojpuri'-config clips contain Hindi speech: label noise).
Per class: shuffle speakers (seed), assign whole speakers to train/valid/test until 70/15/15 of the per-class target is
reached, take at most --max-per-speaker clips per speaker, clips of 1-30 s only.
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

V = Path('<data>/vaani/audio')
EVAL500 = Path('<earlier_run>/captioner_lid_500/data/manifest.csv')
HINDI_DISTRICTS = {('Jharkhand', 'Sahebganj'), ('Jharkhand', 'Jamtara')}
RATIOS = {'train': 0.70, 'valid': 0.15, 'test': 0.15}


def candidates(config, keep_district, exclude):
    rows = []
    for f in sorted(glob.glob(str(V / config / '*.parquet'))):
        t = pq.read_table(f, columns=['state', 'district', 'speakerID', 'duration', 'isTranscriptionAvailable']).to_pandas()
        t['source_row'] = np.arange(len(t))
        t['shard'] = Path(f).name
        t = t[[keep_district(s, d) for s, d in zip(t['state'], t['district'])]]
        rows.append(t)
    df = pd.concat(rows, ignore_index=True)
    df['transcribed'] = df['isTranscriptionAvailable'].astype(str).str.lower().isin(['yes', 'true', '1'])
    n0 = len(df)
    df = df[~df.apply(lambda r: (r['shard'], int(r['source_row'])) in exclude, axis=1)]
    return df, n0 - len(df)


def assign(df, target, max_per_speaker, rng):
    df = df[(df['duration'] >= 1.0) & (df['duration'] <= 30.0)].copy()
    speakers = df['speakerID'].astype(str).unique()
    rng.shuffle(speakers)
    groups = {s: g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).head(max_per_speaker)
              for s, g in df.groupby(df['speakerID'].astype(str))}
    out, filled = [], {k: 0 for k in RATIOS}
    quota = {k: int(round(target * v)) for k, v in RATIOS.items()}
    for spk in speakers:
        split = next((k for k in RATIOS if filled[k] < quota[k]), None)
        if split is None:
            break
        g = groups[spk].head(quota[split] - filled[split])
        out.append(g.assign(split=split))
        filled[split] += len(g)
    res = pd.concat(out, ignore_index=True)
    if filled != quota:
        raise RuntimeError(f'not enough speakers/clips: filled {filled} of {quota}')
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--per-class', type=int, default=5000)
    p.add_argument('--max-per-speaker', type=int, default=20)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=Path, default=Path('splits/vaani_jh_v1'))
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(f'{a.out} exists; use a new name')
    rng = np.random.default_rng(a.seed)
    # The 500 eval clips are identified by (source_shard, source_row) in the prepared Bhojpuri pool.
    with open(EVAL500, encoding='utf-8-sig') as f:
        exclude = {(r['source_shard'], int(r['source_row'])) for r in csv.DictReader(f)}
    hi, _ = candidates('Hindi', lambda s, d: (s, d) in HINDI_DISTRICTS, set())
    bho, n_eval = candidates('Bhojpuri', lambda s, d: True, exclude)
    n_tr = int(bho['transcribed'].sum())
    bho = bho[~bho['transcribed']]
    parts = []
    for label, df in (('hindi', hi), ('bhojpuri', bho)):
        s = assign(df, a.per_class, a.max_per_speaker, rng)
        s['label'] = label
        s['config'] = 'Hindi' if label == 'hindi' else 'Bhojpuri'
        parts.append(s)
    allrows = pd.concat(parts, ignore_index=True)
    cols = ['split', 'label', 'config', 'shard', 'source_row', 'speakerID', 'state', 'district', 'duration']
    a.out.mkdir(parents=True)
    for split in RATIOS:
        allrows[allrows['split'] == split][cols].to_csv(a.out / f'{split}.csv', index=False)
    spk = allrows.groupby('split')['speakerID'].apply(lambda s: set(s.astype(str)))
    assert not (spk['train'] & spk['valid'] or spk['train'] & spk['test'] or spk['valid'] & spk['test']), 'speaker leak'
    summary = {'per_class': a.per_class, 'max_per_speaker': a.max_per_speaker, 'seed': a.seed,
               'hindi_source': 'Vaani Hindi config, Jharkhand Sahebganj + Jamtara',
               'bhojpuri_source': 'Vaani Bhojpuri config, all districts',
               'bhojpuri_excluded_transcribed_clips': n_tr, 'bhojpuri_excluded_eval500_clips': n_eval,
               'counts': allrows.groupby(['split', 'label']).size().unstack().to_dict(),
               'hours': (allrows.groupby(['split', 'label'])['duration'].sum() / 3600).round(2).unstack().to_dict(),
               'speakers': allrows.groupby(['split', 'label'])['speakerID'].nunique().unstack().to_dict(),
               'districts_per_label': {k: g['district'].value_counts().to_dict() for k, g in allrows.groupby('label')},
               'speaker_disjoint_across_splits': True}
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    main()
