"""Clips and hours remaining after each Part 1 pipeline step, in application order. Same filters and inputs as
manifests/build_manifests.py; the last row must equal pipeline_manifest.csv."""
import json, re, sys
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'manifests'))
from build_manifests import P1, VAANI, AMP, CONF, UNUSABLE, pipeline_clean

t = pd.read_csv(P1 / 'asr_all/all_transcripts.csv', dtype=str, keep_default_na=False,
                usecols=['idx', 'file', 'source_shard', 'source_row', 'duration_s', 'audio_source'])
f = pd.read_csv(P1 / 'filters/filter_table.csv', dtype={'idx': str},
                usecols=['idx', 'vaani_s1', 'vaani_top1', 'passes_2s_gate', 'asr_mean_logprob'])
a = pd.read_csv(P1 / 'byt5_all/manifests/byt5_assignment.csv', dtype={'idx': str})
amp = pd.read_csv(AMP, dtype=str, keep_default_na=False, usecols=['idx', 'status', 'out_path', 'out_sha256'])
amp = amp[amp['status'] == 'kept']
d = t.merge(f, on='idx').merge(a[['idx', 'byt5_assigned']], on='idx').merge(
    amp[['idx', 'out_path', 'out_sha256']], on='idx', how='left')
d['dur'] = d['duration_s'].astype(float)
raws = []
for shard, g in d.groupby('source_shard'):
    col = pq.read_table(VAANI / shard, columns=['transcript']).column('transcript').to_pylist()
    raws.append(pd.DataFrame({'idx': g['idx'].to_numpy(), 'raw': [str(col[int(r)] or '') for r in g['source_row']]}))
d = d.merge(pd.concat(raws), on='idx')
d['has_tr'] = d['raw'].str.strip().ne('')
d['human_ok'] = d['raw'].map(lambda s: pipeline_clean(s) is not None if s.strip() else False)

rows = []
def log(step, mask, note=''):
    s = d[mask]
    prev = rows[-1] if rows else None
    rows.append({'step': step, 'clips': len(s), 'hours': round(s['dur'].sum() / 3600, 1),
                 'removed_clips': (prev['clips'] - len(s)) if prev else 0,
                 'removed_hours': round(prev['hours'] - s['dur'].sum() / 3600, 1) if prev else 0.0,
                 'human_transcribed_clips': int(s['has_tr'].sum()), 'note': note})
    return mask

m = log('0 Vaani Bhojpuri pool (pinned rev)', pd.Series(True, index=d.index))
m = log('1 ASR indic-transcribe-core (every clip)', m, 'nothing removed')
m = log('2 Vaani-LID_v0: drop vaani_s1 > 0.5 (Hindi)', m & (d['vaani_s1'] <= 0.5))
other = m & ~d['vaani_top1'].isin(['Bhojpuri', 'Hindi'])
m = log('3 Other-language clips (top-1 not Bhojpuri/Hindi)', m, f'kept: {int(other.sum())} clips, '
        f'{d.loc[other, "dur"].sum() / 3600:.1f} h')
m = log('4 Amplitude step (clipping / too quiet)', m & d['audio_source'].eq('amplitude_processed')
        & d['out_path'].notna() & d['out_path'].ne(''))
m = log('5 2 s active-speech gate', m & d['passes_2s_gate'].astype(bool))
m = log('6 Human transcripts: drop unusable/empty', m & (~d['has_tr'] | d['human_ok']))
b = m & ~d['has_tr'] & d['byt5_assigned'].astype(str).str.lower().eq('true')
m = log('7 Spelling rules + ByT5 on random 50% of ASR clips', m, f'applied to {int(b.sum())} clips (no removal)')
m = log('8 Confidence: ASR clips need mean logprob/token >= -0.28', m & (d['has_tr'] | (d['asr_mean_logprob'] >= CONF)))
s = d[m].copy(); s['_h'] = (~s['has_tr']).astype(int)
s = s.sort_values(['_h', 'asr_mean_logprob', 'file'], ascending=[True, False, True])
keep = s.drop_duplicates('out_sha256').index
m = log('9 Remove repeated audio (same bytes, two IDs)', d.index.isin(keep))
final = pd.read_csv(P1 / 'manifests/pipeline_manifest.csv', usecols=['pair_id'])
r = pd.DataFrame(rows)
print(r.to_string(index=False))
print('matches pipeline_manifest.csv:', len(final) == rows[-1]['clips'])
r.to_csv(Path(__file__).parent / 'results/waterfall.csv', index=False)
