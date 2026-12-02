"""Build pipeline_manifest.csv (our Part 1 output) and check/rebuild baseline_pipeline_manifest.csv (PS recipe).

Decisions (user, 2026-11-26):
  * Language: Vaani-LID_v0 s1 = P(Hindi)/(P(Hindi)+P(Bhojpuri)) <= 0.5 (Hindi dropped); other-language clips KEPT.
  * Audio: the amplitude-processed 16 kHz WAV (gain to -3 dBFS, <= 4x; clipped / too-quiet clips already removed);
    2 s active-speech gate (passes_2s_gate).
  * Text, clips WITH a usable Vaani human transcript: the cleaned human transcript (PS-recipe tag removal, but each
    word annotated with a Latin-script {English} spelling is REPLACED by that spelling; Devanagari {..} spellings are
    deleted and the spoken word kept). No ASR-confidence cut for these clips.
  * Clips whose human transcript contains [unintelligible] / [inaudible] / <UNKNOWN_SEGMENT> (any case): dropped.
  * Text, all other clips: indic-transcribe-core ASR (bho, 10 beams); a seeded random 50% (byt5_all/draw.py, seed 42)
    carry the spelling-rules + ByT5 output instead of the raw ASR text; ASR confidence (mean log-prob per generated
    token of the selected beam) >= -0.28.
  * English words in ASR text stay in Devanagari for now (Latin conversion postponed by the user).
  * pair_id = the Vaani file-name stem (checked unique). Rows sorted by pair_id. Columns as the PS asks:
    pair_id, transcript, audio_path, audio_sha256 (+ a separate details file).
Baseline: rebuilt independently from the pinned Vaani parquet with the PS 7-step recipe and compared with the existing
<project_root>/baseline_pipeline_manifest.csv (same pairs, same transcripts, same audio hashes) -> reused if identical.
"""
import glob
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path('<project_root>')
P1 = ROOT / 'a team member/Part_1_Full'
VAANI = ROOT / 'data/vaani/audio/Bhojpuri'
AMP = ROOT / 'earlier_run/captioner/vaani_490h/runs/full_1gpu8/pre_asr/amplitude/preprocess_report.csv'
OLD_BASELINE = ROOT / 'baseline_pipeline_manifest.csv'
CONF = -0.28
UNUSABLE = re.compile(r'\[unintelligible\]|\[inaudible\]|<unknown_segment>', re.I)
TAG = re.compile(r'<[^<>]*>|\[[^\[\]]*\]')
BRACE = re.compile(r'\{[^{}]*\}')
WORD_BRACE = re.compile(r'(\S+)\s*\{([^{}]*)\}')
LATIN = re.compile(r'[A-Za-z]')


def ps_baseline_clean(text):
    """PS steps 2-6. Returns None when the clip is dropped."""
    if UNUSABLE.search(text):
        return None
    t = TAG.sub(' ', text)
    t = BRACE.sub(' ', t)
    t = t.replace('--', ' ')
    t = re.sub(r'\s+', ' ', t).strip()
    return t or None


def pipeline_clean(text):
    """Same as the PS recipe, except words annotated with a Latin {English} spelling become that spelling."""
    if UNUSABLE.search(text):
        return None
    t = TAG.sub(' ', text)
    t = WORD_BRACE.sub(lambda m: m.group(2).strip() if LATIN.search(m.group(2)) else m.group(1), t)
    t = BRACE.sub(' ', t)
    t = t.replace('--', ' ')
    t = re.sub(r'\s+', ' ', t).strip()
    return t or None


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def main():
    out = P1 / 'manifests'
    t = pd.read_csv(P1 / 'asr_all/all_transcripts.csv', dtype=str, keep_default_na=False,
                    usecols=['idx', 'file', 'source_shard', 'source_row', 'duration_s', 'audio_path', 'audio_source',
                             'asr_hypothesis', 'postasr_final', 'postprocess_applied'])
    f = pd.read_csv(P1 / 'filters/filter_table.csv', dtype={'idx': str},
                    usecols=['idx', 'district', 'vaani_s1', 'vaani_top1', 'passes_2s_gate', 'asr_mean_logprob'])
    a = pd.read_csv(P1 / 'byt5_all/manifests/byt5_assignment.csv', dtype={'idx': str})
    newb = pd.concat([pd.read_csv(x, dtype=str, keep_default_na=False, usecols=['idx', 'postasr_final'])
                      for x in glob.glob(str(P1 / 'byt5_all/runs/todo/shard_*/byt5/results.csv'))])
    amp = pd.read_csv(AMP, dtype=str, keep_default_na=False, usecols=['idx', 'status', 'out_path', 'out_sha256'])
    amp = amp[amp['status'] == 'kept'].copy()
    amp['out_path'] = amp['out_path'].map(lambda p: str(AMP.parent / p) if p else p)   # report paths are relative
    d = t.merge(f, on='idx').merge(a[['idx', 'byt5_assigned']], on='idx')
    d = d.merge(newb.rename(columns={'postasr_final': 'byt5_new'}), on='idx', how='left')
    d = d.merge(amp[['idx', 'out_path', 'out_sha256']], on='idx', how='left')
    d['byt5_assigned'] = d['byt5_assigned'].astype(str).str.lower().eq('true')
    has_old = d['postprocess_applied'].str.lower().eq('true')
    d['byt5_text'] = np.where(d['byt5_new'].notna() & d['byt5_new'].ne(''), d['byt5_new'],
                              np.where(has_old, d['postasr_final'], ''))
    miss = d['byt5_assigned'] & d['byt5_text'].eq('')
    if miss.any():
        raise RuntimeError(f'{int(miss.sum())} ByT5-assigned clips have no ByT5 output')

    # raw Vaani transcripts for every pool clip, straight from the pinned parquet (baseline step 1 needs all of them)
    raws = []
    for shard, g in d.groupby('source_shard'):
        col = pq.read_table(VAANI / shard, columns=['transcript']).column('transcript').to_pylist()
        raws.append(pd.DataFrame({'idx': g['idx'].to_numpy(),
                                  'raw_transcript': [str(col[int(r)] or '') for r in g['source_row']]}))
    d = d.merge(pd.concat(raws), on='idx')
    d['has_transcript'] = d['raw_transcript'].str.strip().ne('')
    d['human_text'] = d['raw_transcript'].map(lambda s: pipeline_clean(s) if s.strip() else None)
    d['human_unusable'] = d['has_transcript'] & d['raw_transcript'].map(lambda s: bool(UNUSABLE.search(s)))

    base = d['audio_source'].eq('amplitude_processed') & d['out_path'].ne('') & d['out_path'].notna() \
        & (d['vaani_s1'] <= 0.5) & d['passes_2s_gate'].astype(bool)
    human = base & d['human_text'].notna()
    asr = base & ~d['has_transcript'] & (d['asr_mean_logprob'] >= CONF)
    # a transcribed clip whose cleaned human text came out empty (not 'unusable') is treated like the PS: dropped
    keep = human | asr
    d['text_source'] = np.select([human, asr & d['byt5_assigned'], asr], ['human', 'asr+byt5', 'asr'], '')
    d['transcript'] = np.select([human, asr & d['byt5_assigned'], asr],
                                [d['human_text'].fillna(''), d['byt5_text'], d['asr_hypothesis']], '')
    m = d[keep].copy()
    m['pair_id'] = m['file'].map(lambda s: Path(s).stem)
    if m['pair_id'].duplicated().any():
        raise RuntimeError(f'{int(m["pair_id"].duplicated().sum())} duplicate pair_id values')
    # PS: 'Do not repeat audio under different IDs'. Identical audio bytes under several Vaani clips: keep one --
    # the human-transcript version first, then the most confident ASR one, then the lowest pair_id; log the rest.
    m['_prio'] = (m['text_source'] != 'human').astype(int)
    m = m.sort_values(['_prio', 'asr_mean_logprob', 'pair_id'], ascending=[True, False, True])
    dups = m[m['out_sha256'].duplicated(keep=False)].sort_values(['out_sha256', '_prio'])
    dups[['out_sha256', 'pair_id', 'text_source', 'asr_mean_logprob', 'duration_s', 'transcript']].to_csv(
        out / 'duplicate_audio.csv', index=False)
    n_dup_removed = int(m['out_sha256'].duplicated().sum())
    m = m.drop_duplicates('out_sha256', keep='first').drop(columns='_prio')
    if (m['transcript'].str.strip() == '').any():
        raise RuntimeError('empty transcripts in the pipeline manifest')
    missing = [p for p in m['out_path'] if not Path(p).is_file()]
    if missing:
        raise RuntimeError(f'{len(missing)} audio files missing, e.g. {missing[:3]}')
    sample = m.sample(min(300, len(m)), random_state=0)
    bad = [p for p, s in zip(sample['out_path'], sample['out_sha256']) if sha256_file(p) != s]
    if bad:
        raise RuntimeError(f'{len(bad)} of 300 recomputed audio hashes differ from the amplitude report')
    m = m.sort_values('pair_id')
    m.drop(columns=['audio_path']).rename(columns={'out_path': 'audio_path', 'out_sha256': 'audio_sha256'})[
        ['pair_id', 'transcript', 'audio_path', 'audio_sha256']].to_csv(out / 'pipeline_manifest.csv', index=False)
    m[['pair_id', 'idx', 'text_source', 'district', 'duration_s', 'vaani_s1', 'vaani_top1', 'asr_mean_logprob',
       'byt5_assigned', 'source_shard', 'source_row', 'file']].to_csv(out / 'pipeline_manifest_details.csv', index=False)

    # ---- baseline: independent rebuild with the PS recipe, original audio bytes from the parquet
    b = d[d['has_transcript']].copy()
    b['baseline_text'] = b['raw_transcript'].map(ps_baseline_clean)
    b = b[b['baseline_text'].notna()]
    shas = []
    for shard, g in b.groupby('source_shard'):
        col = pq.read_table(VAANI / shard, columns=['audio']).column('audio').to_pylist()
        shas.append(pd.DataFrame({'idx': g['idx'].to_numpy(),
                                  'orig_sha256': [sha256_bytes(col[int(r)]['bytes']) for r in g['source_row']]}))
    b = b.merge(pd.concat(shas), on='idx')
    b = b.drop_duplicates('orig_sha256')                      # step 7: each clip once
    old = pd.read_csv(OLD_BASELINE, dtype=str, keep_default_na=False)
    cmp = b[['orig_sha256', 'baseline_text']].merge(old, left_on='orig_sha256', right_on='audio_sha256', how='outer',
                                                    indicator=True)
    same_text = (cmp['_merge'] == 'both') & (cmp['baseline_text'] == cmp['transcript'])
    base_res = {'rebuilt_pairs': len(b), 'existing_pairs': len(old),
                'in_both': int((cmp['_merge'] == 'both').sum()),
                'only_rebuilt': int((cmp['_merge'] == 'left_only').sum()),
                'only_existing': int((cmp['_merge'] == 'right_only').sum()),
                'same_transcript_in_both': int(same_text.sum()),
                'existing_audio_files_present': int(sum((ROOT / 'data/wav/bhojpuri_baseline_manifest' / p).is_file()
                                                        for p in old['audio_path']))}
    base_res['IDENTICAL'] = (base_res['only_rebuilt'] == 0 and base_res['only_existing'] == 0
                             and base_res['same_transcript_in_both'] == len(old))
    if base_res['IDENTICAL']:
        old.to_csv(out / 'baseline_pipeline_manifest.csv', index=False)
    cmp[~same_text].head(200).to_csv(out / 'baseline_differences_sample.csv', index=False)

    H = lambda x: round(float(x['duration_s'].astype(float).sum() / 3600), 1)
    s = {'pipeline_manifest': {'pairs': len(m), 'hours': H(m),
                               'by_text_source': {k: {'pairs': int(len(g)), 'hours': H(g)} for k, g in m.groupby('text_source')},
                               'other_language_top1_pairs': int((~m['vaani_top1'].isin(['Bhojpuri', 'Hindi'])).sum())},
         'dropped_unusable_human': int((base & d['human_unusable']).sum()),
         'duplicate_audio_removed': n_dup_removed,
         'transcribed_clips_in_base': int((base & d['has_transcript']).sum()),
         'checks': {'unique_pair_id': True, 'no_repeated_audio': True, 'audio_files_present': True,
                    'audio_hash_sample_300_ok': True},
         'baseline': base_res}
    (out / 'manifests_summary.json').write_text(json.dumps(s, indent=2, ensure_ascii=False) + '\n')
    for name in ('pipeline_manifest.csv', 'baseline_pipeline_manifest.csv'):
        if (out / name).exists():
            s[f'sha256_{name}'] = sha256_file(out / name)
    (out / 'manifests_summary.json').write_text(json.dumps(s, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(s, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
