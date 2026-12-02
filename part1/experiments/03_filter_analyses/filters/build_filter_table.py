"""Per-clip FILTER COLUMNS for every Vaani Bhojpuri clip (287,492 rows); nothing is dropped. Join to the transcripts in
../asr_all/all_transcripts.csv by idx.

Columns:
  identity          idx, file, district, duration_s
  language ID       vaani_s1 = P(Hindi)/(P(Hindi)+P(Bhojpuri)) and vaani_s2 (+Khariboli+Urdu), vaani_top1,
                    vaani_top1_prob (Vaani-LID_v0 @ df5a1394); ref_v3_p_hindi; old_label / old_p_hindi (old filter)
  speech            active_s = seconds of active speech, the pipeline's own gate (src_pipeline_final: pre_asr.read_audio
                    + lid.speech_seconds, 25 ms frames / 10 ms hop, 35 dB below the loudest frame), on the amplitude-
                    processed WAV; reused from the 490 h run's duration_report where it exists, computed otherwise;
                    active_s_source says which. passes_2s_gate = active_s > 2.0 (the pipeline's rule).
  confidence        asr_mean_logprob (selected beam raw log-prob / generated tokens), asr_raw_logprob, asr_tokens
  text cues         asr_bho_markers / asr_hin_markers: v2 grammar-marker counts in the ASR text (PS normalisation);
                    ref_label: transcript-marker label from the HUMAN transcript (13,138 clips), else empty
Verification: active_s is recomputed for 300 clips that already have a value; any difference > 1e-6 stops the job.
"""
import json
import re
import sys
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

CODE = '<earlier_run>/vaani_490h'
sys.path.insert(0, CODE)
from src_pipeline_final.lid import speech_seconds   # noqa: E402
from src_pipeline_final.pre_asr import read_audio   # noqa: E402

RUN = Path(CODE) / 'runs/full_1gpu8'
LIDV = Path('<lid_study>/lid_vaani')
sys.path.insert(0, str(LIDV))
from ref_labels import MARKERS   # noqa: E402

BHO = {unicodedata.normalize('NFC', m) for m in MARKERS['v2'][0]}
HIN = {unicodedata.normalize('NFC', m) for m in MARKERS['v2'][1]}


def norm(text):
    text = unicodedata.normalize('NFC', str(text)).lower()
    text = ''.join(' ' if unicodedata.category(ch).startswith('P') else ch for ch in text)
    return re.sub(r'\s+', ' ', text).strip()


def active(path):
    samples, sr = read_audio(path)
    return speech_seconds(samples, sr, 35.0)


def main():
    t = pd.read_csv('../asr_all/all_transcripts.csv', dtype=str, keep_default_na=False,
                    usecols=['idx', 'file', 'duration_s', 'audio_path', 'audio_source', 'asr_hypothesis',
                             'selected_mean_log_probability', 'selected_raw_log_probability',
                             'selected_generated_token_count'])
    dur = pd.read_csv(RUN / 'duration/duration_report.csv', usecols=['idx', 'active_s'], dtype={'idx': str})
    t = t.merge(dur, on='idx', how='left')
    t['active_s_source'] = np.where(t['active_s'].notna(), 'full_1gpu8 duration_report', 'computed here')

    have = t[t['active_s'].notna()].sample(300, random_state=0)
    with Pool(8) as pool:
        check = pool.map(active, have['audio_path'], chunksize=10)
    diff = np.abs(np.array(check) - have['active_s'].astype(float).to_numpy())
    print(json.dumps({'verify_clips': len(have), 'max_abs_diff_s': float(diff.max())}), flush=True)
    if diff.max() > 1e-6:
        raise RuntimeError('recomputed active_s differs from the 490 h run: not the same gate')

    todo = t.index[t['active_s'].isna()]
    with Pool(8) as pool:
        vals = pool.map(active, t.loc[todo, 'audio_path'], chunksize=50)
    t.loc[todo, 'active_s'] = vals
    t['active_s'] = t['active_s'].astype(float)
    t['passes_2s_gate'] = t['active_s'] > 2.0

    lid = pd.read_csv(LIDV / 'results/vaani_lid_pool/pool_predictions.csv', dtype={'idx': str},
                      usecols=['idx', 'district', 'old_label', 'old_p_hindi', 'ref_v3_p_hindi', 'vaani_s1', 'vaani_s2',
                               'top1', 'top1_prob']).rename(columns={'top1': 'vaani_top1', 'top1_prob': 'vaani_top1_prob'})
    ref = pd.read_csv(LIDV / 'results/vaani_jh_v1/ref_labels_v2/ref_labels.csv', dtype={'idx': str},
                      usecols=['idx', 'ref_label'])
    t = t.merge(lid, on='idx', how='left').merge(ref, on='idx', how='left')
    toks = t['asr_hypothesis'].map(lambda s: norm(s).split())
    t['asr_bho_markers'] = toks.map(lambda w: sum(x in BHO for x in w))
    t['asr_hin_markers'] = toks.map(lambda w: sum(x in HIN for x in w))
    t = t.rename(columns={'selected_mean_log_probability': 'asr_mean_logprob',
                          'selected_raw_log_probability': 'asr_raw_logprob', 'selected_generated_token_count': 'asr_tokens'})
    cols = ['idx', 'file', 'district', 'duration_s', 'audio_source', 'vaani_s1', 'vaani_s2', 'vaani_top1',
            'vaani_top1_prob', 'ref_v3_p_hindi', 'old_label', 'old_p_hindi', 'active_s', 'active_s_source',
            'passes_2s_gate', 'asr_mean_logprob', 'asr_raw_logprob', 'asr_tokens', 'asr_bho_markers', 'asr_hin_markers',
            'ref_label']
    t[cols].to_csv('filter_table.csv', index=False)

    d = t['duration_s'].astype(float)
    H = lambda m: round(float(d[m].sum() / 3600), 1)
    gate = t['passes_2s_gate']
    keep_v05 = t['vaani_s1'].astype(float) <= 0.5
    bho_or_hi = t['vaani_top1'].isin(['Bhojpuri', 'Hindi'])
    s = {'clips': len(t), 'hours': H(d == d),
         'active_s_source_counts': t['active_s_source'].value_counts().to_dict(),
         'passes_2s_gate': {'clips': int(gate.sum()), 'hours': H(gate)},
         'missing_vaani_lid (amplitude-rejected clips)': int(t['vaani_s1'].isna().sum()),
         'combos': {
             'vaani_s1<=0.5 & gate': {'clips': int((keep_v05 & gate).sum()), 'hours': H(keep_v05 & gate)},
             'vaani_s1<=0.7 & gate': {'clips': int(((t['vaani_s1'].astype(float) <= .7) & gate).sum()),
                                      'hours': H((t['vaani_s1'].astype(float) <= .7) & gate)},
             'ref_v3<=0.7 & gate': {'clips': int(((t['ref_v3_p_hindi'].astype(float) <= .7) & gate).sum()),
                                    'hours': H((t['ref_v3_p_hindi'].astype(float) <= .7) & gate)},
             'old filter & gate (old pipeline)': {'clips': int(((t['old_label'] == 'bhojpuri') & gate).sum()),
                                                  'hours': H((t['old_label'] == 'bhojpuri') & gate)},
             'vaani_s1<=0.5 & gate & top1 in {Bhojpuri,Hindi}': {'clips': int((keep_v05 & gate & bho_or_hi).sum()),
                                                                 'hours': H(keep_v05 & gate & bho_or_hi)}}}
    Path('filter_table_summary.json').write_text(json.dumps(s, indent=2) + '\n')
    print(json.dumps(s, indent=2))


if __name__ == '__main__':
    main()
