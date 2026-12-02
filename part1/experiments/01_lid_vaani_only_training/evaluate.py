"""Apply a trained classifier.joblib to cached features of (1) the 500 comparison clips and (2) the transcribed ASR
set, and report: agreement with the old filter on the 500, and ASR CER of kept vs dropped clips for the OLD and NEW
filters on the same clips (per-clip CER and PS normalisation from lid_eval/analyze_lid.py).
Features (merge.py output) were computed on the amplitude-processed WAVs the old filter saw in the pipeline.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, '<lid_study>/lid_eval')
from analyze_lid import bootstrap_diff, corpus_rates  # noqa: E402


def predict(artifact, X):
    clf = artifact['classifier']
    prob = clf.predict_proba(X)[:, list(clf.classes_).index('hindi')]
    return prob, np.where(prob > 0.5, 'hindi', 'bhojpuri')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--classifier', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    art = joblib.load(a.classifier)

    e = pd.read_csv(a.features / 'eval500.csv', dtype={'idx': str})
    e['new_p_hindi'], e['new_label'] = predict(art, np.load(a.features / 'eval500.npy'))
    e.to_csv(a.out / 'eval500_predictions.csv', index=False)

    d = pd.read_csv(a.features / 'asrset.csv')
    d['new_p_hindi'], d['new_label'] = predict(art, np.load(a.features / 'asrset.npy'))
    d.to_csv(a.out / 'asr_set_predictions.csv', index=False)
    rows = [{'group': 'all scored clips (no filter)', **corpus_rates(d)}]
    for name, col in (('OLD filter', 'language'), ('NEW filter', 'new_label')):
        rows.append({'group': f'{name}: kept (bhojpuri)', **corpus_rates(d[d[col] == 'bhojpuri'])})
        rows.append({'group': f'{name}: dropped (hindi)', **corpus_rates(d[d[col] == 'hindi'])})
    bands = pd.cut(d['new_p_hindi'], [0, .1, .3, .5, .7, .9, 1.0000001], right=False,
                   labels=['0.0-0.1', '0.1-0.3', '0.3-0.5', '0.5-0.7', '0.7-0.9', '0.9-1.0'])
    for b, g in d.groupby(bands, observed=True):
        rows.append({'group': f'NEW P(hindi) {b}', **corpus_rates(g)})
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out / 'cer_old_vs_new.csv', index=False)
    kept_new, drop_new = d[d['new_label'] == 'bhojpuri'], d[d['new_label'] == 'hindi']
    res = {'classifier': str(a.classifier),
           'eval500': {'clips': len(e), 'agreement_with_old_filter': float((e['new_label'] == e['lid_language']).mean()),
                       'new_says_hindi': float((e['new_label'] == 'hindi').mean()),
                       'crosstab_old_rows_new_cols': pd.crosstab(e['lid_language'], e['new_label']).to_dict()},
           'asr_set': {'clips': len(d), 'new_dropped_share_clips': float((d['new_label'] == 'hindi').mean()),
                       'new_dropped_share_hours': float(drop_new['duration_s'].sum() / d['duration_s'].sum()),
                       'old_dropped_share_clips': float((d['language'] == 'hindi').mean()),
                       'old_new_agreement': float((d['new_label'] == d['language']).mean()),
                       'ci95_CER_all_minus_newkept': bootstrap_diff(d, kept_new),
                       'ci95_CER_newdropped_minus_newkept': bootstrap_diff(drop_new, kept_new) if len(drop_new) > 1 else None,
                       'spearman_new_vs_old_p_hindi': float(d['new_p_hindi'].corr(d['probability_hindi'], method='spearman'))}}
    (a.out / 'eval.json').write_text(json.dumps(res, indent=2, default=str) + '\n')
    print(tab.round(4).to_string(index=False))
    print(json.dumps(res, indent=2, default=str))


if __name__ == '__main__':
    main()
