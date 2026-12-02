"""Controlled denoising ablation on 300 retained Vaani clips.

Run from the project folder of the original study (EXPERIMENT_ROOT below; the study's own layout, src_final/):
  <python of the study environment> -m src_final.analysis.denoise_ablation_300.run

Use the same source clips, gates, other preprocessing stages, model, ten beams,
and raw-probability selection as the full run; change only the denoise stage.
"""
import csv
import json
import os
import random
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import jiwer

from src_final.score_asr import clean_reference, norm_light, wer_cer

ROOT = Path(os.environ.get('EXPERIMENT_ROOT', '.'))   # the study's project folder
FULL = ROOT / 'runs/beam10_snr_lid_full_20261031'
DATA = ROOT / 'data/vaani_bhojpuri_all_transcribed'
OUT = ROOT / 'runs/denoise_ablation_300'
MODEL = Path(os.environ.get('ASR_MODEL_DIR', 'models/indic-transcribe-core'))   # local copy of the ASR model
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
    full_selected = {key(row): row for row in read(FULL / 'asr/selected_max_log_probability.csv')}
    full_pre = {key(row): row for row in read(FULL / 'preprocessed/preprocess_report.csv')}
    source = read(DATA / 'metadata.csv')
    eligible = [row for row in source if key(row) in full_selected]
    if len(eligible) != 5586:
        raise ValueError(f'Expected 5,586 eligible clips; found {len(eligible)}')
    rng = random.Random(SEED)
    chosen = set(key(row) for row in rng.sample(eligible, SIZE))
    sample = [row for row in eligible if key(row) in chosen]
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / 'sample_raw_manifest.csv'
    if not manifest.exists():
        with manifest.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sample[0]))
            writer.writeheader()
            writer.writerows(sample)
    elif [key(row) for row in read(manifest)] != [key(row) for row in sample]:
        raise ValueError('Existing sample manifest differs from seed/sample')

    pre_report = OUT / 'preprocessed/preprocess_report.csv'
    if not pre_report.exists():
        call('src_final.pre_asr.preprocessing', manifest, OUT / 'preprocessed',
             '--audio-root', DATA / 'audio', '--min-snr-wada-db', 20, '--skip', 'denoise')
    no_pre = {key(row): row for row in read(pre_report)}
    if len(no_pre) != SIZE or any(row['status'] != 'kept' for row in no_pre.values()):
        raise ValueError('No-denoise preprocessing changed gate status or had errors')
    results = OUT / 'asr/results.csv'
    if not results.exists() or len(read(results)) < SIZE:
        args = ['src_final.asr.run', pre_report, '--out', results,
                '--model', MODEL, '--local-files-only', '--language', 'bho',
                '--num-beams', 10, '--num-candidates', 10, '--checkpoint-every', 50]
        if results.exists():
            args.append('--resume')
        call(*args)
    selected_path = OUT / 'asr/selected_max_log_probability.csv'
    if not selected_path.exists():
        call('src_final.select_raw_probability', results, '--out', selected_path)
    without = {key(row): row for row in read(selected_path)}
    if set(without) != chosen or any(row['asr_status'] != 'ok' for row in without.values()):
        raise ValueError('No-denoise ASR outputs are incomplete')
    refs, with_hyps, without_hyps = [], [], []
    outcome = Counter()
    rows = []
    for source_row in sample:
        ident = key(source_row)
        ref = clean_reference(source_row['reference'])
        with_hyp, without_hyp = full_selected[ident]['hypothesis'], without[ident]['hypothesis']
        refs.append(ref)
        with_hyps.append(with_hyp)
        without_hyps.append(without_hyp)
        old = jiwer.process_words(norm_light(ref), norm_light(with_hyp) or '<e>')
        new = jiwer.process_words(norm_light(ref), norm_light(without_hyp) or '<e>')
        with_err = old.substitutions + old.deletions + old.insertions
        without_err = new.substitutions + new.deletions + new.insertions
        outcome['denoise_better' if with_err < without_err else
                'no_denoise_better' if without_err < with_err else 'tied'] += 1
        rows.append({'split': ident[0], 'idx': ident[1], 'reference': ref,
                     'with_denoise_hypothesis': with_hyp,
                     'without_denoise_hypothesis': without_hyp,
                     'with_denoise_word_errors': with_err,
                     'without_denoise_word_errors': without_err,
                     'snr_wada_in': full_pre[ident]['snr_wada_in'],
                     'snr_wada_out_with_denoise': full_pre[ident]['snr_wada_out'],
                     'snr_wada_out_without_denoise': no_pre[ident]['snr_wada_out']})
    with_score = wer_cer(refs, with_hyps, norm_light)
    without_score = wer_cer(refs, without_hyps, norm_light)
    snr_delta = [float(row['snr_wada_out_with_denoise']) - float(row['snr_wada_out_without_denoise'])
                 for row in rows]
    summary = {'sample_size': SIZE, 'seed': SEED,
               'selection': 'random sample of LID-kept full-run clips, original metadata order',
               'with_denoise': {'wer': with_score[0], 'cer': with_score[1]},
               'without_denoise': {'wer': without_score[0], 'cer': without_score[1]},
               'wer_gain_denoise_pp': 100 * (without_score[0] - with_score[0]),
               'cer_gain_denoise_pp': 100 * (without_score[1] - with_score[1]),
               'clip_word_error_outcomes': dict(outcome),
               'post_wada_snr_gain_denoise_median_db': statistics.median(snr_delta),
               'post_wada_snr_gain_denoise_mean_db': statistics.mean(snr_delta),
               'post_wada_snr_higher_with_denoise_clips': sum(delta > 0 for delta in snr_delta)}
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    with (OUT / 'per_clip.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
