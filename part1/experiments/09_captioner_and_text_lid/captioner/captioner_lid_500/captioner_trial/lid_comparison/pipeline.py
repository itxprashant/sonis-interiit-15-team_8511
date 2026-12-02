"""Caption 500 seeded clips and compare with saved src_pipeline_final LID labels.

Uses the exact amplitude-processed WAVs passed to the production LID gate,
including predicted-Hindi clips removed by that gate. No transcript, source
language or LID prediction is included in the captioner's model input. Results
measure agreement between models, not accuracy against human language labels.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

LANGUAGES = ['hindi', 'bhojpuri', 'unclear', 'other', 'no_speech']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def config(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f'Settings changed: {path}; use a new output directory')
    save_json(path, value)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path = Path(path)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_labels(path, repair=False):
    if not path.exists():
        return []
    rows = []
    with path.open('rb+' if repair else 'rb') as stream:
        while True:
            position = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n') and repair:
                stream.truncate(position)
                break
            rows.append(json.loads(line))
    return rows


def parse(text):
    match = re.search(r'\{.*\}', text, re.S)
    if not match:
        raise ValueError('No JSON object')
    result = json.loads(match.group())
    if result.get('language') not in LANGUAGES or result.get('contains_both') not in ['yes', 'no', 'unclear']:
        raise ValueError('Invalid language or mixed-language indicator')
    confidence = result.get('confidence')
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('Invalid confidence')
    if not all(isinstance(result.get(key), str) and result[key].strip() for key in ['audio_caption', 'evidence']):
        raise ValueError('Missing caption or evidence')
    return result


def prepare(a):
    a.out.mkdir(parents=True, exist_ok=True)
    lid_summary_path = a.lid_report.with_name('summary.json')
    lid_summary = json.loads(lid_summary_path.read_text())
    if lid_summary.get('filter') != 'bhojpuri_majority_filter':
        raise ValueError('Expected src_pipeline_final whole-clip LID gate report')
    rows = [r for r in read_csv(a.lid_report) if r['status'] in ['kept', 'filtered'] and r['language'] in ['hindi', 'bhojpuri']]
    if len(rows) < a.num_clips or len({r['idx'] for r in rows}) != len(rows):
        raise ValueError('Insufficient clips or duplicate source IDs')
    selected = sorted(random.Random(a.seed).sample(rows, a.num_clips), key=lambda r: int(r['idx']))
    config(a.out / 'config.json', {'lid_report': str(a.lid_report.resolve()),
           'lid_report_sha256': digest(a.lid_report), 'lid_run_summary': lid_summary,
           'seed': a.seed, 'clips': a.num_clips, 'selection': 'uniform_sample_before_language_filter',
           'population_clips': len(rows), 'population_lid_counts': dict(collections.Counter(r['language'] for r in rows))})
    # Check each sampled WAV against the amplitude stage's recorded content hash.
    amp_report = Path(lid_summary['input'])
    if digest(amp_report) != lid_summary['input_sha256']:
        raise ValueError('Amplitude report differs from the one used by LID')
    paths = {r['audio_path'] for r in selected}
    with amp_report.open(newline='') as stream:
        hashes = {r['audio_path']: r['out_sha256'] for r in csv.DictReader(stream) if r['audio_path'] in paths}
    fields = ['idx', 'file', 'audio_path', 'audio_sha256', 'duration_s', 'source_shard', 'source_row',
              'source_audio_filename', 'lid_language', 'lid_probability_hindi', 'lid_probability_bhojpuri', 'lid_status']
    manifest = []
    for row in selected:
        sha = digest(row['audio_path'])
        if sha != hashes.get(row['audio_path']):
            raise ValueError(f'Audio differs from LID input: {row["idx"]}')
        manifest.append({**{k: row[k] for k in fields if k in row}, 'audio_sha256': sha,
                         'lid_language': row['language'], 'lid_probability_hindi': row['probability_hindi'],
                         'lid_probability_bhojpuri': row['probability_bhojpuri'], 'lid_status': row['status']})
    destination = a.out / 'manifest.csv'
    if destination.exists() and read_csv(destination) != [{k: str(r[k]) for k in fields} for r in manifest]:
        raise ValueError('Saved manifest changed')
    write_csv(destination, fields, manifest)
    save_json(a.out / 'summary.json', {'clips': len(manifest), 'lid_counts': dict(collections.Counter(r['lid_language'] for r in manifest)),
              'all_audio_hashes_match_production_lid_inputs': True, 'references_used': False})
    print((a.out / 'summary.json').read_text(), flush=True)


def run(a):
    started = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    prompt_path = Path(__file__).with_name('prompt.txt')
    prompt = prompt_path.read_text()
    config(a.out / 'run_config.json', {'manifest_sha256': digest(a.manifest), 'prompt': prompt,
           'model': str(a.model.resolve()), 'dtype': 'bfloat16', 'max_new_tokens': 512, 'do_sample': False,
           'transcripts_and_lid_predictions_sent_to_model': False})
    manifest = read_csv(a.manifest)
    output = a.out / 'labels.jsonl'
    done = read_labels(output, repair=True)
    if len(done) > len(manifest) or any((r['idx'], r['audio_sha256']) != (m['idx'], m['audio_sha256']) for r, m in zip(done, manifest)):
        raise ValueError('Saved labels differ from selected clips')
    load_seconds = 0.
    if len(done) < len(manifest):
        import torch
        from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
        load_started = time.perf_counter()
        model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(str(a.model), dtype=torch.bfloat16,
                    device_map='auto', attn_implementation='sdpa', local_files_only=True).eval()
        processor = Qwen3OmniMoeProcessor.from_pretrained(str(a.model), local_files_only=True)
        load_seconds = time.perf_counter() - load_started
        with output.open('a', encoding='utf-8') as stream:
            for i in range(len(done), len(manifest)):
                row = manifest[i]
                if digest(row['audio_path']) != row['audio_sha256']:
                    raise ValueError(f'Audio changed: {row["idx"]}')
                tick = time.perf_counter()
                for attempt in range(2):
                    instruction = prompt + (' Return valid JSON with all required fields.' if attempt else '')
                    conversation = [{'role': 'user', 'content': [{'type': 'text', 'text': instruction},
                                                               {'type': 'audio', 'path': row['audio_path']}]}]
                    inputs = processor.apply_chat_template(conversation, add_generation_prompt=True,
                              tokenize=True, return_dict=True, return_tensors='pt', padding=True)
                    inputs = inputs.to(model.device).to(model.dtype)
                    with torch.inference_mode():
                        generated = model.generate(**inputs, thinker_return_dict_in_generate=True,
                                                   thinker_max_new_tokens=512, thinker_do_sample=False)
                    raw = processor.batch_decode(generated.sequences[:, inputs['input_ids'].shape[1]:],
                              skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                    try:
                        answer = parse(raw)
                        break
                    except (ValueError, TypeError, AttributeError) as error:
                        answer = {'language': 'unclear', 'contains_both': 'unclear', 'confidence': 0.,
                                  'audio_caption': '', 'evidence': '', 'parse_error': str(error)}
                stream.write(json.dumps({**row, **answer, 'raw_output': raw,
                             'inference_seconds': time.perf_counter() - tick}, ensure_ascii=False) + '\n')
                stream.flush()
                print(f'language-captioned {i + 1}/{len(manifest)}', flush=True)
    labels = read_labels(output)
    save_json(a.out / 'timing.json', {'clips': len(labels), 'new_clips_this_invocation': len(labels) - len(done),
              'load_seconds_this_invocation': load_seconds, 'elapsed_seconds_this_invocation': time.perf_counter() - started,
              'summed_clip_inference_seconds': sum(r['inference_seconds'] for r in labels),
              'parse_errors': sum(bool(r.get('parse_error')) for r in labels)})


def compare(a):
    a.out.mkdir(parents=True, exist_ok=True)
    manifest, labels = read_csv(a.manifest), read_labels(a.labels)
    if len(labels) != len(manifest) or not labels:
        raise ValueError('Captioning must finish before comparison')
    table = []
    matrix = {label: {pred: 0 for pred in LANGUAGES} for label in ['hindi', 'bhojpuri']}
    for m, r in zip(manifest, labels):
        if (m['idx'], m['audio_sha256']) != (r['idx'], r['audio_sha256']):
            raise ValueError('Caption/LID audio mapping differs')
        matrix[m['lid_language']][r['language']] += 1
        table.append({**m, 'captioner_language': r['language'], 'captioner_contains_both': r['contains_both'],
                      'captioner_confidence': r['confidence'], 'same_label': m['lid_language'] == r['language'],
                      'captioner_evidence': r['evidence'], 'audio_caption': r['audio_caption'],
                      'parse_error': r.get('parse_error', ''), 'inference_seconds': r['inference_seconds']})
    matches = sum(r['same_label'] for r in table)
    binary = sum(r['captioner_language'] in ['hindi', 'bhojpuri'] for r in table)
    summary = {'clips': len(table), 'lid_counts': dict(collections.Counter(r['lid_language'] for r in table)),
               'captioner_counts': dict(collections.Counter(r['captioner_language'] for r in table)),
               'cross_tab_lid_rows_captioner_columns': matrix, 'same_binary_label_count': matches,
               'binary_captioner_outputs': binary, 'binary_coverage': binary / len(table),
               'agreement_among_binary_outputs': matches / binary if binary else None,
               'strict_same_label_fraction_all_clips': matches / len(table),
               'captioner_reports_both_languages': sum(r['captioner_contains_both'] == 'yes' for r in table),
               'parse_errors': sum(bool(r['parse_error']) for r in table),
               'interpretation': 'agreement_with_src_pipeline_final_LID_not_human_ground_truth_accuracy'}
    write_csv(a.out / 'comparison.csv', list(table[0]), table)
    write_csv(a.out / 'disagreements.csv', list(table[0]), [r for r in table if not r['same_label']])
    save_json(a.out / 'comparison_summary.json', summary)
    lines = ['# Captioner versus src_pipeline_final whole-clip LID', '',
             'Identical amplitude-processed audio; uniform seed-42 sample before Hindi filtering.',
             'The captioner receives only audio and a neutral language prompt, not LID labels or transcripts.',
             'This measures model agreement, not accuracy against human language labels.', '',
             '| LID prediction | Captioner Hindi | Bhojpuri | Unclear | Other | No speech |', '|---|---:|---:|---:|---:|---:|']
    for label, counts in matrix.items():
        lines.append('| ' + label + ' | ' + ' | '.join(str(counts[k]) for k in LANGUAGES) + ' |')
    lines += ['', f'Binary captioner coverage: {binary}/{len(table)}.',
              f'Agreement on binary outputs: {matches}/{binary}.',
              f"Captioner reports both languages in {summary['captioner_reports_both_languages']} clips.",
              'Mixed-language reports do not establish switch timestamps or language time percentages.', '',
              'Outputs: comparison.csv, disagreements.csv, comparison_summary.json, labels.jsonl, timing.json.']
    (a.out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--lid-report', type=Path, required=True)
    prep.add_argument('--num-clips', type=int, default=500)
    prep.add_argument('--seed', type=int, default=42)
    prep.add_argument('--out', type=Path, default=Path('data'))
    infer = sub.add_parser('run')
    infer.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    infer.add_argument('--model', type=Path, required=True)
    infer.add_argument('--out', type=Path, default=Path('outputs'))
    comparison = sub.add_parser('compare')
    comparison.add_argument('--manifest', type=Path, default=Path('data/manifest.csv'))
    comparison.add_argument('--labels', type=Path, default=Path('outputs/labels.jsonl'))
    comparison.add_argument('--out', type=Path, default=Path('outputs'))
    a = p.parse_args()
    if a.stage == 'prepare' and a.num_clips < 1:
        p.error('num-clips must be positive')
    {'prepare': prepare, 'run': run, 'compare': compare}[a.stage](a)


if __name__ == '__main__':
    main()
