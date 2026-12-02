"""No-denoise ablation on 300 clips rejected by the later 20 dB SNR gate.

The earlier beam10_rawprob_2000 run already denoised and transcribed all these
clips with SNR skipped. This script uses the same raw audio and ASR settings,
skips both SNR and denoising, and compares only the denoising difference.

Run from the project folder of the original study (EXPERIMENT_ROOT below; the study's own layout, src_final/):
  <python of the study environment> -m src_final.analysis.low_snr_denoise_300.run
"""
import csv
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import jiwer

from src_final.score_asr import clean_reference, norm_light, wer_cer

ROOT = Path(os.environ.get('EXPERIMENT_ROOT', '.'))   # the study's project folder
OLD = ROOT / 'runs/beam10_rawprob_2000/selected.csv'
NEW_PRE = ROOT / 'runs/beam10_snr_lid_full_20261031/preprocessed/preprocess_report.csv'
DATA = ROOT / 'data/vaani_bhojpuri_2000_full'
OUT = ROOT / 'runs/low_snr_denoise_ablation_300'
MODEL = ROOT.parent / 'huggingface/indic-transcribe-core'
SIZE = 300
SEED = 42


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row['split'], row['idx']


def call(*args):
    print('running:', ' '.join(map(str, args)), flush=True)
    subprocess.run([sys.executable, '-m', *map(str, args)], check=True)


def main():
    old = {key(row): row for row in read(OLD) if row['asr_status'] == 'ok'}
    new_pre = {key(row): row for row in read(NEW_PRE)}
    source = read(DATA / 'metadata.csv')
    low = [row for row in source if key(row) in old and
           new_pre[key(row)]['status'] == 'removed' and
           new_pre[key(row)]['reason'].startswith('snr_wada_in<20')]
    if len(low) != 908:
        raise ValueError(f'Expected 908 prior-ASR clips below the SNR threshold, found {len(low)}')
    rng = random.Random(SEED)
    chosen = {key(row) for row in rng.sample(low, SIZE)}
    sample = [row for row in low if key(row) in chosen]
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / 'sample_raw_manifest.csv'
    if not manifest.exists():
        with manifest.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sample[0]))
            writer.writeheader()
            writer.writerows(sample)
    elif [key(row) for row in read(manifest)] != [key(row) for row in sample]:
        raise ValueError('Existing sample manifest does not match seed/sample')
    pre_report = OUT / 'preprocessed/preprocess_report.csv'
    if not pre_report.exists():
        call('src_final.pre_asr.preprocessing', manifest, OUT / 'preprocessed',
             '--audio-root', DATA / 'audio', '--skip', 'snr', 'denoise')
    no_pre = {key(row): row for row in read(pre_report)}
    if len(no_pre) != SIZE or any(row['status'] != 'kept' for row in no_pre.values()):
        raise ValueError('No-denoise preprocessing changed retained status or had errors')
    results = OUT / 'asr/results.csv'
    if not results.exists() or len(read(results)) < SIZE:
        command = ['src_final.asr.run', pre_report, '--out', results,
                   '--model', MODEL, '--local-files-only', '--language', 'bho',
                   '--num-beams', 10, '--num-candidates', 10, '--checkpoint-every', 50]
        if results.exists():
            command.append('--resume')
        call(*command)
    selected_path = OUT / 'asr/selected_max_log_probability.csv'
    if not selected_path.exists():
        call('src_final.select_raw_probability', results, '--out', selected_path)
    without = {key(row): row for row in read(selected_path)}
    if set(without) != chosen or any(row['asr_status'] != 'ok' for row in without.values()):
        raise ValueError('No-denoise ASR output incomplete')
    refs, with_hyps, without_hyps = [], [], []
    outcomes = Counter()
    detail = []
    for source_row in sample:
        ident = key(source_row)
        ref = clean_reference(old[ident]['reference'])
        with_hyp = old[ident]['hypothesis']
        without_hyp = without[ident]['hypothesis']
        refs.append(ref)
        with_hyps.append(with_hyp)
        without_hyps.append(without_hyp)
        with_result = jiwer.process_words(norm_light(ref), norm_light(with_hyp) or '<e>')
        without_result = jiwer.process_words(norm_light(ref), norm_light(without_hyp) or '<e>')
        with_errors = with_result.substitutions + with_result.deletions + with_result.insertions
        without_errors = without_result.substitutions + without_result.deletions + without_result.insertions
        outcomes['denoise_better' if with_errors < without_errors else
                 'no_denoise_better' if without_errors < with_errors else 'tied'] += 1
        detail.append({'split': ident[0], 'idx': ident[1], 'reference': ref,
                       'snr_wada_in': new_pre[ident]['snr_wada_in'],
                       'with_denoise_hypothesis': with_hyp,
                       'without_denoise_hypothesis': without_hyp,
                       'with_denoise_word_errors': with_errors,
                       'without_denoise_word_errors': without_errors,
                       'audio_sha256_equal': old[ident]['out_sha256'] == no_pre[ident]['out_sha256']})
    with_score = wer_cer(refs, with_hyps, norm_light)
    without_score = wer_cer(refs, without_hyps, norm_light)
    summary = {'eligible_below_20db': len(low), 'sample_size': SIZE, 'seed': SEED,
               'with_denoise': {'wer': with_score[0], 'cer': with_score[1]},
               'without_denoise': {'wer': without_score[0], 'cer': without_score[1]},
               'wer_gain_denoise_pp': 100 * (without_score[0] - with_score[0]),
               'cer_gain_denoise_pp': 100 * (without_score[1] - with_score[1]),
               'clip_word_error_outcomes': dict(outcomes),
               'changed_audio_sha256': sum(not row['audio_sha256_equal'] for row in detail)}
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    with (OUT / 'per_clip.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
