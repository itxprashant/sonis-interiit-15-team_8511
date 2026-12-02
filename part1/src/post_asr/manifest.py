"""Stage 5 -- apply the filters and write the PS manifests of one language.

Filters, in order (each one is a column of the stage tables, so a threshold can change without re-running a model):

  1. language   Vaani-LID s_hindi <= 0.5 (Hindi dropped; third-language clips kept)
  2. amplitude  the amplitude step kept the clip
  3. 2 s gate   active speech > 2 s
  4. text       clips WITH a Vaani human transcript: the cleaned transcript (text.pipeline_clean); unusable ones
                ([unintelligible], [inaudible], <unknown_segment>) are dropped. No confidence cut for these.
                Clips WITHOUT one: the ASR text, or for the drawn random half, the spelling-rules + ByT5 text.
  5. confidence ASR-text clips need mean log-prob per generated token >= the language's threshold (config).
  6. dedup      identical (original) audio under two Vaani file names is kept once (human text first, then the more confident
                ASR, then the lower pair_id), as the PS forbids repeated audio under different IDs.

Outputs:
  work/<lang>/manifest/baseline_pipeline_manifest_staged.csv   the PS 7-step baseline: every usable human transcript
                                  cleaned with the PS recipe, original audio, each audio once (src.post_asr.package delivers it).
  work/<lang>/manifest/pipeline_manifest_before_romanization.csv
                                  pair_id, transcript, audio_path, audio_sha256 -- sorted by pair_id, English words
                                  still in Devanagari. pair_id = the Vaani file-name stem; audio = the ORIGINAL Vaani
                                  WAV (embedded bytes, unchanged). src/post_asr/romanize.py turns it into the delivered
                                  pipeline manifest; src.post_asr.package writes the delivered, anonymized files.
  work/<lang>/manifest/pipeline_manifest_details.csv   per pair: text source, LID score and top-1, confidence,
                                  duration, source row (read by the romanization stage).
  results/<lang>/manifest_waterfall.csv  clips and hours left after each step; results/<lang>/manifest_summary.json.

    python -m src.post_asr.manifest --language Bhojpuri [--conf -0.28]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from include import config as C
from include.fileio import require, sha256_file, write_json
from include.text import is_unusable, pipeline_clean, ps_baseline_clean


def load(language):
    run = C.lang_dir(language)
    s = dict(dtype=str, keep_default_na=False)
    require(*(run / f for f in ('audio.csv', 'asr.csv', 'lid.csv', 'byt5_draw.csv', 'byt5.csv')),
            hint='run the earlier pipeline steps first (README, "Quick start")')
    d = pd.read_csv(run / 'audio.csv', **s)
    # all as text (mean_logprob -> number below): with per-column dtypes + usecols, pandas crashes on a column whose
    # chunks have mixed types (SraVaani's asr.csv, where failed clips have an empty mean_logprob)
    asr = pd.read_csv(run / 'asr.csv', dtype=str, keep_default_na=False, usecols=['idx', 'hypothesis', 'mean_logprob'])
    lid = pd.read_csv(run / 'lid.csv', dtype={'idx': str, 'top1': str}, usecols=['idx', 's_hindi', 'top1'])
    drawn = pd.read_csv(run / 'byt5_draw.csv', **s)
    byt5 = pd.read_csv(run / 'byt5.csv', usecols=['idx', 'byt5_text'], **s)
    d = (d.merge(asr, on='idx', validate='1:1').merge(lid, on='idx', validate='1:1')
         .merge(drawn, on='idx', validate='1:1').merge(byt5, on='idx', how='left', validate='1:1'))
    d['duration_s'] = d['duration_s'].astype(float)
    d['active_s'] = pd.to_numeric(d['active_s'], errors='coerce')
    d['mean_logprob'] = pd.to_numeric(d['mean_logprob'], errors='coerce')
    d['byt5_assigned'] = d['byt5_assigned'].str.lower().eq('true')
    d['has_transcript'] = d['transcript'].str.strip().ne('')
    d['human_text'] = d['transcript'].map(lambda t: pipeline_clean(t) if t.strip() else None)
    d['pair_id'] = d['file'].map(lambda f: Path(f).stem)
    return d


def steps(d, conf):
    """Boolean mask of the clips still in after each step, in order."""
    lid = d['s_hindi'] <= C.LID_MAX_HINDI
    amp = lid & d['amp_status'].eq('kept') & d['amp_path'].ne('')
    gate = amp & (d['active_s'] > C.MIN_ACTIVE_S)
    text = gate & (~d['has_transcript'] | d['human_text'].notna())
    confident = text & (d['has_transcript'] | ((d['mean_logprob'] >= conf) & d['hypothesis'].str.strip().ne('')))
    return [('Vaani pool (pinned revision)', pd.Series(True, index=d.index)),
            ('ASR on every clip', pd.Series(True, index=d.index)),
            ('Language: Vaani-LID s_hindi <= 0.5', lid),
            ('Amplitude step', amp),
            ('2 s active-speech gate', gate),
            ('Human transcripts: drop unusable', text),
            ('Spelling rules + ByT5 on the random half (no removal)', text),
            (f'Confidence: ASR clips need mean log-prob >= {conf}', confident)]


def build(language, conf):
    stage = C.lang_dir(language) / 'manifest'           # inputs of the romanization stage
    res = C.FINAL / 'results' / language.lower()
    for f in (stage, res):
        f.mkdir(parents=True, exist_ok=True)
    d = load(language)
    seq = steps(d, conf)
    keep = seq[-1][1]
    human = keep & d['has_transcript']
    corrected = keep & ~d['has_transcript'] & d['byt5_assigned']
    if (corrected & d['byt5_text'].isna()).any():
        raise SystemExit(f'{int((corrected & d.byt5_text.isna()).sum())} drawn clips lack ByT5 text; run post_asr')
    d['text_source'] = np.select([human, corrected, keep], ['human', 'asr+byt5', 'asr'], '')
    d['out_text'] = np.select([human, corrected, keep],
                              [d['human_text'].fillna(''), d['byt5_text'].fillna(''), d['hypothesis']], '')
    m = d[keep].copy()
    if m['pair_id'].duplicated().any():
        raise SystemExit('duplicate pair_id values')

    # step 6: identical audio once -- human first, then the more confident ASR, then the lower pair_id
    m['_prio'] = (m['text_source'] != 'human').astype(int)
    m = m.sort_values(['_prio', 'mean_logprob', 'pair_id'], ascending=[True, False, True])
    n_dups = int(m['prepared_sha256'].duplicated().sum())
    m = m.drop_duplicates('prepared_sha256', keep='first').drop(columns='_prio')

    # checks before anything is written
    if (m['out_text'].str.strip() == '').any():
        raise SystemExit('empty transcripts in the manifest')
    missing = [p for p in m['prepared_path'] if not Path(p).is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} audio files missing, e.g. {missing[:3]}')
    sample = m.sample(min(300, len(m)), random_state=0)
    if any(sha256_file(p) != s for p, s in zip(sample['prepared_path'], sample['prepared_sha256'])):
        raise SystemExit('recomputed audio hashes differ from the audio table')

    # The manifest ships the ORIGINAL Vaani audio (the parquet's embedded WAV bytes, unchanged): the amplitude step
    # only decides which clips are removed (and the 2 s gate is measured on its output); it does not change the audio.
    # Romanization (src/post_asr/romanize.py) then writes pipeline_manifest.csv and pipeline_manifest_full.csv from this file.
    m = m.sort_values('pair_id')
    m[['pair_id', 'out_text', 'prepared_path', 'prepared_sha256']].rename(columns={
        'out_text': 'transcript', 'prepared_path': 'audio_path', 'prepared_sha256': 'audio_sha256'}).to_csv(
        stage / 'pipeline_manifest_before_romanization.csv', index=False)
    m[['pair_id', 'idx', 'text_source', 'district', 'speakerID', 'duration_s', 's_hindi', 'top1', 'mean_logprob',
       'byt5_assigned', 'source_shard', 'source_row', 'file']].rename(columns={
        's_hindi': 'lid_s_hindi', 'top1': 'lid_top1'}).to_csv(stage / 'pipeline_manifest_details.csv', index=False)
    baseline = build_baseline(d, stage)

    hours = lambda x: round(float(x['duration_s'].sum() / 3600), 2)
    rows = [{'step': name, 'clips': int(mask.sum()), 'hours': hours(d[mask])} for name, mask in seq]
    rows.append({'step': 'Remove repeated audio', 'clips': len(m), 'hours': hours(m)})
    wf = pd.DataFrame(rows)
    wf['removed_clips'] = (-wf['clips'].diff()).fillna(0).astype(int)
    wf['removed_hours'] = (-wf['hours'].diff()).fillna(0).round(2)
    wf.to_csv(res / 'manifest_waterfall.csv', index=False)
    target = C.LANGUAGES[language]['lid_target']
    summary = {
        'language': language, 'confidence_threshold': conf,
        'pipeline_manifest': {'pairs': len(m), 'hours': hours(m),
                              'by_text_source': {k: {'pairs': int(len(g)), 'hours': hours(g)}
                                                 for k, g in m.groupby('text_source')},
                              'third_language_top1_pairs': int((~m['top1'].isin([target, 'Hindi'])).sum())},
        'dropped_unusable_human': int((seq[4][1] & d['has_transcript'] & d['transcript'].map(is_unusable)).sum()),
        'duplicate_audio_removed': n_dups,
        'checks': {'unique_pair_id': True, 'no_repeated_audio': True, 'audio_files_present': True,
                   'audio_hash_sample_300_ok': True},
        'baseline_pipeline_manifest': baseline,
        'sha256': {'pipeline_manifest_before_romanization.csv':
                   sha256_file(stage / 'pipeline_manifest_before_romanization.csv'),
                   'baseline_pipeline_manifest_staged.csv':
                   sha256_file(stage / 'baseline_pipeline_manifest_staged.csv')}}
    write_json(res / 'manifest_summary.json', summary)
    print(wf.to_string(index=False))
    print(f'{language}: {len(m)} pairs, {hours(m)} h -> {stage}')
    return summary


def build_baseline(d, out):
    """PS baseline: every transcribed clip, PS cleaning, dropped if unusable/empty, original audio, each audio once."""
    b = d[d['has_transcript']].copy()
    b['transcript_clean'] = b['transcript'].map(ps_baseline_clean)
    b = b[b['transcript_clean'].notna()].sort_values('pair_id').drop_duplicates('prepared_sha256')
    b[['pair_id', 'transcript_clean', 'prepared_path', 'prepared_sha256']].rename(columns={
        'transcript_clean': 'transcript', 'prepared_path': 'audio_path', 'prepared_sha256': 'audio_sha256'}).to_csv(
        out / 'baseline_pipeline_manifest_staged.csv', index=False)   # src.post_asr.package anonymizes it
    return {'pairs': len(b), 'hours': round(float(b['duration_s'].sum() / 3600), 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--conf', type=float, help='confidence threshold (default: config.LANGUAGES)')
    a = p.parse_args()
    conf = a.conf if a.conf is not None else C.LANGUAGES[a.language]['conf']
    if conf is None:
        raise SystemExit(f'no confidence threshold set for {a.language}: read results/{a.language.lower()}/'
                         'confidence_by_quantile.png (python -m src.post_asr.report) and pass --conf or set it in config.py')
    build(a.language, conf)


if __name__ == '__main__':
    main()
