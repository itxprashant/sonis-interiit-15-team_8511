"""Score Vaani-LID_v0 (zero-shot, 42 classes) against the transcript-marker labels on the transcribed Vaani Bhojpuri
set, side by side with ref_v3 on the SAME held-out test-speaker clips.

Vaani-LID scores: s1 = P(Hindi) / (P(Hindi) + P(Bhojpuri)); s2 = P(Hindi+Khariboli+Urdu) / (that + P(Bhojpuri)).
Reported: ROC AUC (threshold-free, clear Hindi vs clear Bhojpuri), and drop rates (score > t) by original transcript
label (clear Bhojpuri / unclear / clear Hindi) at t = 0.5 / 0.7 / 0.9, plus Vaani-LID's top-1 class counts.
"""
import glob
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

R = Path('results')
vl = pd.concat([pd.read_csv(f) for f in glob.glob('results/vaani_lid_asrset/shard_*/vaani_lid.csv')], ignore_index=True)
vl['s1'] = 1 - vl['p_bho_vs_hin']
vl['s2'] = vl['p_hindigroup_vs_bho']
ref = pd.read_csv(R / 'vaani_jh_v1/ref_labels_v2/ref_labels.csv', usecols=['idx', 'ref_label'])
v3 = pd.read_csv(R / 'ref_v3/pool/pool_predictions.csv', usecols=['idx', 'p_hindi']).rename(columns={'p_hindi': 'ref_v3'})
split = pd.read_csv(R / 'ref_v3/train/split.csv', usecols=['idx', 'split'])
d = vl.merge(ref, on='idx').merge(v3, on='idx').merge(split, on='idx', how='left')
if len(d) != len(vl):
    raise RuntimeError(f'join lost rows: {len(vl)} -> {len(d)}')
res = {'clips': len(d), 'vaani_lid_top1_counts': d['top1'].value_counts().head(12).to_dict()}
for scope, x in (('all_transcribed_clips', d), ('ref_v3_test_speakers', d[d['split'] == 'test'])):
    clear = x[x['ref_label'].isin(['hindi', 'bhojpuri'])]
    y = (clear['ref_label'] == 'hindi').astype(int)
    out = {'clips': len(x), 'auc_clear_hindi_vs_bhojpuri': {c: float(roc_auc_score(y, clear[c])) for c in ('s1', 's2', 'ref_v3')}}
    for c in ('s1', 's2', 'ref_v3'):
        out[f'drop_rate_{c}'] = {g: {str(t): round(float((xx[c] > t).mean()), 4) for t in (0.5, 0.7, 0.9)}
                                 for g, xx in x.groupby('ref_label')}
    res[scope] = out
res['note'] = 'ref_v3 numbers on all_transcribed_clips include its own training clips (optimistic); use test speakers.'
(R / 'vaani_lid_asrset' / 'score.json').write_text(json.dumps(res, indent=2) + '\n')
print(json.dumps(res, indent=2))
