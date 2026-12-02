"""Per-clip Hindi/Bhojpuri labels from the HUMAN reference transcripts of the transcribed Vaani Bhojpuri set, by
counting grammar markers, and scoring of the audio filters against them.

Markers (whole tokens of the PS-normalised reference: NFC, lowercase, punctuation stripped, whitespace collapsed):
  Bhojpuri: बा बाटे बानी हवे हव रहल गइल कइल हमनी रउआ हमार रहली
  Hindi:    है हैं था थी थे रहा रही गया गयी किया मैं मेरा नहीं
Label: bhojpuri if B >= 2 and B >= 2*H; hindi if H >= 2 and H >= 2*B; otherwise 'unclear' (too few markers or mixed).
Agreed with the user 2026-11-25. These are text-derived labels from Vaani's own transcribers (PS-compliant), used to
(1) judge which audio filter tracks the spoken language, (2) train a Vaani-only audio LID next.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import unicodedata

MARKERS = {
    'v1': ({'बा', 'बाटे', 'बानी', 'हवे', 'हव', 'रहल', 'गइल', 'कइल', 'हमनी', 'रउआ', 'हमार', 'रहली'},
           {'है', 'हैं', 'था', 'थी', 'थे', 'रहा', 'रही', 'गया', 'गयी', 'किया', 'मैं', 'मेरा', 'नहीं'}),
}
# v2 (user, 2026-11-25): both lists expanded after reading 30 'unclear' clips (mostly Bhojpuri with unlisted forms).
MARKERS['v2'] = (MARKERS['v1'][0] | {'लौकत', 'लोकत', 'बाड़ी', 'बाड़े', 'बाड़सन', 'बिया', 'नइखे', 'हउए', 'रहेला', 'लागल',
                                     'लगावल', 'देखत'},
                 MARKERS['v1'][1] | {'हुआ', 'हुई', 'हुए', 'रहे', 'गए', 'लगा', 'की', 'यह'})
BHO, HIN = MARKERS['v1']


def set_markers(version):
    """Select a marker version; NFC-normalise so nukta forms match the NFC-normalised transcripts."""
    global BHO, HIN
    BHO = {unicodedata.normalize('NFC', m) for m in MARKERS[version][0]}
    HIN = {unicodedata.normalize('NFC', m) for m in MARKERS[version][1]}


def counts(text):
    toks = str(text).split()
    return sum(t in BHO for t in toks), sum(t in HIN for t in toks)


def label(b, h):
    if b >= 2 and b >= 2 * h:
        return 'bhojpuri'
    if h >= 2 and h >= 2 * b:
        return 'hindi'
    return 'unclear'


def score(truth, pred):
    m = truth.isin(['hindi', 'bhojpuri'])
    t, p = truth[m], pred[m]
    res = {'clips': int(m.sum()), 'accuracy': float((t == p).mean())}
    for c in ('hindi', 'bhojpuri'):
        tp = int(((t == c) & (p == c)).sum())
        res[f'{c}_recall'] = tp / max(int((t == c).sum()), 1)
        res[f'{c}_precision'] = tp / max(int((p == c).sum()), 1)
    res['balanced_accuracy'] = (res['hindi_recall'] + res['bhojpuri_recall']) / 2
    po = (t == p).mean()
    pe = sum((t == c).mean() * (p == c).mean() for c in ('hindi', 'bhojpuri'))
    res['cohen_kappa'] = float((po - pe) / (1 - pe)) if pe < 1 else None
    res['confusion_rows_ref_cols_filter'] = pd.crosstab(t, p).to_dict()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asr-predictions', type=Path, required=True, help='evaluate.py asr_set_predictions.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--show', type=int, default=30)
    p.add_argument('--markers', choices=sorted(MARKERS), default='v1')
    a = p.parse_args()
    set_markers(a.markers)
    a.out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.asr_predictions)
    bh = d['ref_n'].map(counts)
    d['ref_bho_markers'], d['ref_hin_markers'] = [x[0] for x in bh], [x[1] for x in bh]
    d['ref_label'] = [label(b, h) for b, h in zip(d['ref_bho_markers'], d['ref_hin_markers'])]
    d.to_csv(a.out / 'ref_labels.csv', index=False)
    clear = d[d['ref_label'] != 'unclear']
    res = {'markers': a.markers, 'bhojpuri_markers': sorted(BHO), 'hindi_markers': sorted(HIN),
           'clips': len(d), 'ref_label_counts': d['ref_label'].value_counts().to_dict(),
           'hindi_share_among_clear': float((clear['ref_label'] == 'hindi').mean()),
           'old_filter_vs_ref': score(d['ref_label'], d['language']),
           'new_filter_vs_ref': score(d['ref_label'], d['new_label']),
           'old_p_hindi_by_ref_label': d.groupby('ref_label')['probability_hindi'].median().to_dict(),
           'new_p_hindi_by_ref_label': d.groupby('ref_label')['new_p_hindi'].median().to_dict(),
           'corpus_CER_by_ref_label': {k: float(g['char_edits'].sum() / g['ref_chars'].sum()) for k, g in d.groupby('ref_label')},
           'by_district': d.groupby('district').apply(lambda g: pd.Series({
               'clips': len(g), 'ref_hindi': float((g['ref_label'] == 'hindi').mean()),
               'ref_bhojpuri': float((g['ref_label'] == 'bhojpuri').mean()),
               'ref_unclear': float((g['ref_label'] == 'unclear').mean())}), include_groups=False)
               .sort_values('clips', ascending=False).head(12).round(3).to_dict('index')}
    (a.out / 'ref_score.json').write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str) + '\n')
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    rng = np.random.default_rng(0)
    for lab in ('hindi', 'bhojpuri', 'unclear'):
        g = d[d['ref_label'] == lab]
        print(f'\n===== {a.show} random clips labelled {lab} (B/H markers | old | new | reference)')
        for _, r in g.iloc[rng.permutation(len(g))[:a.show]].iterrows():
            print(f"[{r['ref_bho_markers']}/{r['ref_hin_markers']} | old={r['language']} | new={r['new_label']}] {r['ref_n'][:160]}")


if __name__ == '__main__':
    main()
