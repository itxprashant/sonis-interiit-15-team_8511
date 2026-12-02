"""Merge the Vaani-LID_v0 full-pool shards and compare with ref_v3 and the old filter.

Vaani-LID score s1 = P(Hindi) / (P(Hindi) + P(Bhojpuri)) (the score that won on held-out speakers); s2 uses
Hindi+Khariboli+Urdu. Writes results/vaani_lid_pool/{pool_predictions.csv, pool_summary.json, pool_by_district.csv}
and listening/pack_v1_scores.csv (pack clip -> Vaani-LID s1/s2/top1, ref_v3 p_hindi, old label; kept OUT of the pack
folder so the pack stays blind).
"""
import glob
import json
from pathlib import Path

import pandas as pd

R = Path('results')
# Shards: 'shard_<k>' = rows k::16, plus 'shard32_<K>' = rows K::32 for the 16-way shards that were re-run as halves
# (k::16 == k::32 + (k+16)::32). Coverage is checked below: every pool clip exactly once.
files = sorted(glob.glob('results/vaani_lid_pool/shard*/vaani_lid.csv'))
v = pd.concat([pd.read_csv(f, usecols=['idx', 'top1', 'top1_prob', 'p_bho_vs_hin', 'p_hindigroup_vs_bho',
                                          'p_Hindi', 'p_Bhojpuri', 'p_Magahi', 'p_Maithili', 'p_Bajjika'])
               for f in files], ignore_index=True)
v['vaani_s1'] = 1 - v['p_bho_vs_hin']
v['vaani_s2'] = v['p_hindigroup_vs_bho']
pool = pd.read_csv(R / 'ref_v3/pool/pool_predictions.csv').rename(columns={'p_hindi': 'ref_v3_p_hindi'})
if v['idx'].duplicated().any() or len(v) != len(pool):
    raise RuntimeError(f'{len(v)} Vaani-LID rows for {len(pool)} pool clips')
d = pool.merge(v, on='idx', how='inner', validate='one_to_one')
d.to_csv(R / 'vaani_lid_pool' / 'pool_predictions.csv', index=False)
hrs = d['duration_s'].sum() / 3600


def drops(mask):
    return {'clips': int(mask.sum()), 'share_clips': float(mask.mean()),
            'hours': float(d.loc[mask, 'duration_s'].sum() / 3600), 'kept_hours': float(d.loc[~mask, 'duration_s'].sum() / 3600)}


res = {'clips': len(d), 'hours': hrs, 'old_filter': drops(d['old_label'] == 'hindi'),
       'vaani_lid_s1': {str(t): drops(d['vaani_s1'] > t) for t in (0.5, 0.7, 0.9)},
       'vaani_lid_s2': {str(t): drops(d['vaani_s2'] > t) for t in (0.5, 0.7)},
       'ref_v3': {str(t): drops(d['ref_v3_p_hindi'] > t) for t in (0.5, 0.7, 0.9)},
       'agreement_vaani_s1_0.5_vs_ref_v3_0.7': float(((d['vaani_s1'] > .5) == (d['ref_v3_p_hindi'] > .7)).mean()),
       'spearman_vaani_s1_vs_ref_v3': float(d['vaani_s1'].corr(d['ref_v3_p_hindi'], method='spearman')),
       'vaani_top1_counts': d['top1'].value_counts().head(15).to_dict(),
       'vaani_top1_neither_hindi_nor_bhojpuri_share': float((~d['top1'].isin(['Hindi', 'Bhojpuri'])).mean())}
dist = d.groupby('district').apply(lambda g: pd.Series({
    'clips': len(g), 'hours': g['duration_s'].sum() / 3600,
    'vaani_drop_0.5': (g['vaani_s1'] > .5).mean(), 'vaani_drop_0.7': (g['vaani_s1'] > .7).mean(),
    'ref_v3_drop_0.7': (g['ref_v3_p_hindi'] > .7).mean(), 'old_drop': (g['old_label'] == 'hindi').mean(),
    'vaani_top1_other_share': (~g['top1'].isin(['Hindi', 'Bhojpuri'])).mean()}), include_groups=False
).sort_values('hours', ascending=False)
dist.to_csv(R / 'vaani_lid_pool' / 'pool_by_district.csv')
res['by_district'] = dist.round(3).to_dict('index')
(R / 'vaani_lid_pool' / 'pool_summary.json').write_text(json.dumps(res, indent=2, default=float) + '\n')
key = pd.read_csv('listening/pack_v1/answer_key.csv', usecols=['clip', 'idx'])
key.merge(d[['idx', 'vaani_s1', 'vaani_s2', 'top1', 'ref_v3_p_hindi', 'old_label']], on='idx', how='left').to_csv(
    'listening/pack_v1_scores.csv', index=False)
print(json.dumps({k: v for k, v in res.items() if k != 'by_district'}, indent=2, default=float))
print(dist.round(3).to_string())
