"""How often is the pipeline's ASR transcript EXACTLY right (the PS precision criterion: 'the text is exactly what is
said'), against Vaani's human transcripts, as a function of the ASR confidence cut-off.

Per clip (base set = Vaani-LID s1 <= 0.5 and 2 s gate, usable human reference): word errors after the PS
normalisation (NFC, lowercase, strip punctuation, collapse whitespace). exact = 0 word errors; near-exact = <= 1 word
error (a proxy for 'accepted spelling' tolerance, which listeners apply but the metric cannot see).
Also: share of English-loanword annotations ({...}) in the human transcripts, i.e. how often the Latin-script rule
for English words applies.
"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

OUT = Path('results')


def norm(text):
    text = unicodedata.normalize('NFC', str(text)).lower()
    text = ''.join(' ' if unicodedata.category(ch).startswith('P') else ch for ch in text)
    return re.sub(r'\s+', ' ', text).strip()


t = pd.read_csv('../asr_all/all_transcripts.csv', dtype=str, keep_default_na=False,
                usecols=['idx', 'asr_hypothesis', 'human_reference', 'human_reference_raw', 'human_reference_usable',
                         'duration_s'])
f = pd.read_csv('../filters/filter_table.csv', dtype={'idx': str},
                usecols=['idx', 'vaani_s1', 'passes_2s_gate', 'asr_mean_logprob'])
d = t.merge(f, on='idx')
d = d[(d['vaani_s1'] <= 0.5) & d['passes_2s_gate'].astype(bool) & d['human_reference_usable'].str.lower().eq('true')]
d = d[d['human_reference'].map(norm) != '']
ref = d['human_reference'].map(lambda s: norm(s).split())
hyp = d['asr_hypothesis'].map(lambda s: norm(s).split())
d['ref_words'] = ref.str.len()
d['word_errors'] = [Levenshtein.distance(r, h) for r, h in zip(ref, hyp)]
d['exact'] = d['word_errors'] == 0
d['le1'] = d['word_errors'] <= 1
d['english_annotations'] = d['human_reference_raw'].str.count(r'\{[^}]*\}')
rows = []
for thr in [None, -0.40, -0.34, -0.31, -0.28, -0.25, -0.22, -0.19, -0.16, -0.13, -0.10]:
    k = d if thr is None else d[d['asr_mean_logprob'] >= thr]
    rows.append({'threshold': 'none' if thr is None else thr, 'clips': len(k), 'share_kept': len(k) / len(d),
                 'exact_match': float(k['exact'].mean()), 'at_most_1_word_error': float(k['le1'].mean()),
                 'WER': float(k['word_errors'].sum() / k['ref_words'].sum()),
                 'median_words': float(k['ref_words'].median())})
tab = pd.DataFrame(rows)
tab.to_csv(OUT / 'exact_match_by_threshold.csv', index=False)
byl = d.assign(len_bin=pd.cut(d['ref_words'], [0, 5, 10, 15, 20, 30, 1000])).groupby('len_bin', observed=True).agg(
    clips=('idx', 'size'), exact=('exact', 'mean'), le1=('le1', 'mean'))
res = {'base_reference_clips': len(d),
       'share_refs_with_english_annotation': float((d['english_annotations'] > 0).mean()),
       'english_annotations_per_clip_mean': float(d['english_annotations'].mean()),
       'by_threshold': tab.round(4).to_dict('records'),
       'exact_by_reference_length': byl.round(4).reset_index().astype(str).to_dict('records')}
(OUT / 'exact_match.json').write_text(json.dumps(res, indent=2) + '\n')
print(json.dumps(res, indent=2))
