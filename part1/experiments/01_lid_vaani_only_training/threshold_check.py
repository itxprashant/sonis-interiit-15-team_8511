"""How often does ref_v2 drop clips at each threshold, by transcript-marker label, on clips it did NOT train on
(test-split speakers; and all 'unclear' clips, which were never used for training)."""
import json
import pandas as pd
pool = pd.read_csv('results/ref_v2/pool/pool_predictions.csv', usecols=['idx', 'p_hindi'])
ref = pd.read_csv('results/vaani_jh_v1/ref_labels_v2/ref_labels.csv', usecols=['idx', 'ref_label', 'district'])
split = pd.read_csv('results/ref_v2/train/split.csv', usecols=['idx', 'split'])
d = ref.merge(pool, on='idx').merge(split, on='idx', how='left')
d['group'] = d.apply(lambda r: 'unclear (never trained on)' if r['ref_label'] == 'unclear'
                     else (f"{r['ref_label']} - test speakers" if r['split'] == 'test' else None), axis=1)
d = d[d['group'].notna()]
out = {}
for g, x in d.groupby('group'):
    out[g] = {'clips': len(x), **{f'dropped_at_{t}': round(float((x['p_hindi'] > t).mean()), 4) for t in (0.5, 0.7, 0.9)}}
u = d[d['ref_label'] == 'unclear']
out['unclear_by_district_dropped_at_0.5'] = u.groupby('district')['p_hindi'].apply(lambda s: round(float((s > .5).mean()), 3)).to_dict()
print(json.dumps(out, indent=2))
