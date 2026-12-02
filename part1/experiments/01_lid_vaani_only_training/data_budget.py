"""How much transcribed data each LID choice leaves, using the existing 490 h run (full_1gpu8): which kept clips
already have an indic-transcribe-core transcript, and which would still need the duration gate + ASR."""
import json
import pandas as pd
R = '<earlier_run>/vaani_490h/runs/full_1gpu8'
d = pd.read_csv('results/vaani_lid_pool/pool_predictions.csv', usecols=['idx', 'duration_s', 'old_label', 'vaani_s1', 'ref_v3_p_hindi'])
dur = pd.read_csv(f'{R}/duration/duration_report.csv', usecols=['idx', 'status', 'active_s']).rename(columns={'status': 'dur_status'})
sel = pd.read_csv(f'{R}/post_asr/selected.csv', usecols=['idx'])
d = d.merge(dur, on='idx', how='left')
d['has_transcript'] = d['idx'].isin(set(sel['idx']))
d['dur_checked'] = d['dur_status'].notna()
H = lambda m: round(float(d.loc[m, 'duration_s'].sum() / 3600), 1)
gate_removal = float((d['dur_status'] == 'removed').sum() / d['dur_checked'].sum())
out = {'pool': {'clips': len(d), 'hours': H(d.index == d.index)},
       'old_pipeline_final': {'clips': int(d['has_transcript'].sum()), 'hours': H(d['has_transcript'])},
       'duration_gate_removal_rate_where_checked': round(gate_removal, 4)}
for name, keep in (('vaani_lid_s1_0.5', d['vaani_s1'] <= .5), ('vaani_lid_s1_0.7', d['vaani_s1'] <= .7),
                   ('ref_v3_0.7', d['ref_v3_p_hindi'] <= .7), ('old_filter', d['old_label'] != 'hindi')):
    ready = keep & d['has_transcript']
    removed_dur = keep & (d['dur_status'] == 'removed')
    todo = keep & ~d['dur_checked']
    out[name] = {
        'kept_by_lid': {'clips': int(keep.sum()), 'hours': H(keep)},
        'already_transcribed_and_kept': {'clips': int(ready.sum()), 'hours': H(ready)},
        'kept_but_failed_duration_gate': {'clips': int(removed_dur.sum()), 'hours': H(removed_dur)},
        'kept_but_never_processed (need duration gate + ASR)': {'clips': int(todo.sum()), 'hours': H(todo)},
        'old_final_clips_now_dropped_as_hindi': {'clips': int((~keep & d['has_transcript']).sum()), 'hours': H(~keep & d['has_transcript'])},
        'estimated_final_after_gate': {'clips': int(ready.sum() + todo.sum() * (1 - gate_removal)),
                                       'hours': round(H(ready) + H(todo) * (1 - gate_removal), 1)}}
print(json.dumps(out, indent=2))
