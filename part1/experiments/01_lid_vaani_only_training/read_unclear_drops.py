"""Print transcripts of 'unclear' (never-trained) clips that ref_v2 drops with P(hindi) > 0.7, and of ones it keeps
with P(hindi) < 0.3, plus duration / word-count comparison, to see whether the drops are Hindi."""
import numpy as np
import pandas as pd
pool = pd.read_csv('results/ref_v2/pool/pool_predictions.csv', usecols=['idx', 'p_hindi'])
ref = pd.read_csv('results/vaani_jh_v1/ref_labels_v2/ref_labels.csv', usecols=['idx', 'ref_label', 'ref_n', 'duration_s', 'district'])
d = ref.merge(pool, on='idx')
d['words'] = d['ref_n'].astype(str).str.split().str.len()
print(d.groupby('ref_label')[['duration_s', 'words']].median().round(1).to_string())
u = d[d['ref_label'] == 'unclear']
rng = np.random.default_rng(1)
for name, g in (('DROPPED (P>0.7)', u[u['p_hindi'] > 0.7]), ('KEPT (P<0.3)', u[u['p_hindi'] < 0.3])):
    print(f'\n===== unclear clips {name}: {len(g)} clips, median {g["duration_s"].median():.1f}s, {g["words"].median():.0f} words')
    for _, r in g.iloc[rng.permutation(len(g))[:30]].iterrows():
        print(f"[P={r['p_hindi']:.2f} {r['duration_s']:.1f}s {r['district']}] {str(r['ref_n'])[:150]}")
