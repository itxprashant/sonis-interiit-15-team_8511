"""One table of indic-transcribe-core transcripts for EVERY Vaani Bhojpuri clip (287,492 rows):
the existing 490 h run (full_1gpu8, incl. its post-ASR columns where they were computed) + the new asr_all shards,
plus Vaani's human reference transcript where one exists. Nothing is filtered here: every filter (LID, duration,
confidence, other-language) is applied later on this table.

Output: all_transcripts.csv, all_transcripts_summary.json. Beam candidates (n-best) stay in the per-run files
(full_1gpu8/asr/results.csv and runs/todo/shard_*/asr/results.csv) and are not duplicated.
"""
import glob
import json
from pathlib import Path

import pandas as pd

M = Path('<earlier_run>')
OLD_POST = M / 'vaani_490h/runs/full_1gpu8/post_asr/results.csv'
REFS = M / 'vaani_transcribed_text_lid/transcribed_input/metadata.csv'
ASR_COLS = ['idx', 'hypothesis', 'beam_rank1_hypothesis', 'selected_beam_rank', 'selected_raw_log_probability',
            'selected_generated_token_count', 'selected_mean_log_probability', 'asr_status', 'asr_error']
POST_COLS = ['postasr_3a', 'postasr_byt5', 'postasr_final', 'postprocess_applied', 'byt5_status', 'byt5_accepted']


def new_rows():
    parts, missing = [], []
    for d in sorted(glob.glob('runs/todo/shard_*')):
        sel = Path(d) / 'asr/selected_max_log_probability.csv'
        if sel.exists():
            parts.append(pd.read_csv(sel, dtype=str, keep_default_na=False, usecols=ASR_COLS))
            continue
        workers = glob.glob(f'{d}/asr/worker_*/results.csv')   # run_asr refused to merge (some clip failed)
        if workers:
            w = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False,
                                       usecols=['idx', 'hypothesis', 'asr_status', 'asr_error']) for f in workers])
            w['beam_rank1_hypothesis'] = w['hypothesis']
            parts.append(w)
            missing.append(f'{d}: no selection (rank-1 beam used)')
        else:
            missing.append(f'{d}: no output')
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ASR_COLS)), missing


def main():
    base = pd.read_csv('manifests/all_clips.csv', dtype=str, keep_default_na=False)
    old = pd.read_csv(OLD_POST, dtype=str, keep_default_na=False, usecols=ASR_COLS + POST_COLS)
    old['asr_source'] = 'full_1gpu8 (490 h run)'
    new, notes = new_rows()
    new['asr_source'] = 'asr_all_v1 (this folder)'
    both = pd.concat([old, new], ignore_index=True)
    dup = both['idx'].duplicated(keep=False)
    if dup.any():
        raise RuntimeError(f'{int(dup.sum())} clips transcribed twice')
    t = base.merge(both, on='idx', how='left', validate='one_to_one')
    refs = pd.read_csv(REFS, dtype=str, keep_default_na=False,
                       usecols=['idx', 'reference_raw', 'reference', 'reference_usable']).rename(columns={
                           'reference_raw': 'human_reference_raw', 'reference': 'human_reference',
                           'reference_usable': 'human_reference_usable'})
    t = t.merge(refs, on='idx', how='left')
    t = t.rename(columns={'hypothesis': 'asr_hypothesis', 'beam_rank1_hypothesis': 'asr_rank1_hypothesis',
                          'postasr_3a': 'postasr_rules', 'reference': 'prepared_reference'})
    t['asr_status'] = t['asr_status'].fillna('not_transcribed').replace('', 'not_transcribed')
    t.to_csv('all_transcripts.csv', index=False)
    h = t['duration_s'].astype(float)
    s = {'clips': len(t), 'hours': float(h.sum() / 3600),
         'asr_status_counts': t['asr_status'].value_counts().to_dict(),
         'asr_ok_hours': float(h[t['asr_status'] == 'ok'].sum() / 3600),
         'by_source': t.groupby('asr_source', dropna=False)['idx'].size().to_dict(),
         'with_byt5_postprocessing': int(t['postprocess_applied'].astype(str).str.lower().eq('true').sum()),
         'with_human_reference': int(t['human_reference'].fillna('').ne('').sum()),
         'empty_hypotheses_among_ok': int(((t['asr_status'] == 'ok') & (t['asr_hypothesis'].fillna('') == '')).sum()),
         'notes': notes}
    Path('all_transcripts_summary.json').write_text(json.dumps(s, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(s, indent=2, ensure_ascii=False))
    if s['asr_status_counts'].get('not_transcribed'):
        print('WARNING: some clips have no transcript yet -- re-submit their shard (resumable) and re-run the merge')


if __name__ == '__main__':
    main()
