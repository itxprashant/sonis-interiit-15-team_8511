"""Run local IndicTranscribe ASR in separate workers and merge ordered results."""
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from .checkpoint import atomic_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / 'model_final/asr/indic-transcribe-core'


def read_csv(path):
    csv.field_size_limit(100_000_000)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames or [], list(reader)


def write_csv(path, fields, rows):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run(manifest, out_dir, model, workers=2, beams=10, threads=2, checkpoint_every=25):
    if not Path(model).is_dir():
        raise FileNotFoundError(f'IndicTranscribe checkpoint missing: {model}')
    if workers < 1 or beams < 2 or threads < 1 or checkpoint_every < 1:
        raise ValueError('Require positive workers, threads, checkpoint interval and beams >= 2')
    manifest, out = Path(manifest).resolve(), Path(out_dir).resolve()
    fields, rows = read_csv(manifest)
    if not rows or not {'file', 'audio_path', 'split', 'idx'} <= set(fields):
        raise ValueError('Expected nonempty ASR manifest')
    keys = [(row['split'], row['idx']) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate split/idx in source manifest')
    out.mkdir(parents=True, exist_ok=True)
    config = {'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
              'model': str(Path(model).resolve()), 'workers': workers, 'beams': beams,
              'input_count': len(rows),
              'beam_selection': 'maximum_raw_log_probability_per_generated_token'}
    config_path = out / 'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Source or model settings changed; use a new output directory')
    atomic_json(config_path, config)
    launched = []
    assigned = os.environ.get('CUDA_VISIBLE_DEVICES')
    if assigned is None:
        import torch
        gpu_ids = [str(i) for i in range(torch.cuda.device_count())]
    else:
        gpu_ids = [value.strip() for value in assigned.split(',') if value.strip() and value.strip() != '-1']
    for index in range(workers):
        shard_dir = out / f'worker_{index:02d}'
        shard_dir.mkdir(exist_ok=True)
        shard_manifest = shard_dir / 'manifest.csv'
        shard_rows = rows[index::workers]
        if not shard_rows:
            continue
        if shard_manifest.exists():
            _, previous = read_csv(shard_manifest)
            if previous != shard_rows:
                raise ValueError(f'Shard changed: {shard_manifest}')
        else:
            write_csv(shard_manifest, fields, shard_rows)
        result = shard_dir / 'results.csv'
        command = [sys.executable, '-m', __package__ + '.asr_worker', str(shard_manifest),
                   '--out', str(result), '--model', str(model), '--local-files-only',
                   '--language', 'bho', '--num-beams', str(beams),
                   '--num-candidates', str(beams), '--threads', str(threads),
                   '--checkpoint-every', str(checkpoint_every)]
        if result.exists() or result.with_suffix('.jsonl').exists():
            command.append('--resume')
        log = (shard_dir / 'asr.log').open('a', encoding='utf-8')
        print(f'launching worker {index}: {len(shard_rows)} clips', flush=True)
        environment = os.environ.copy()
        if gpu_ids:
            environment['CUDA_VISIBLE_DEVICES'] = gpu_ids[index % len(gpu_ids)]
        print(f'worker {index}: GPU {environment.get("CUDA_VISIBLE_DEVICES", "CPU")}', flush=True)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        launched.append((index, process, log, result))
    failures = []
    try:
        for index, process, log, _ in launched:
            code = process.wait()
            log.close()
            print(f'worker {index} exit={code}', flush=True)
            if code:
                failures.append(index)
    except BaseException:
        for _, process, log, _ in launched:
            if process.poll() is None:
                process.terminate()
            log.close()
        raise
    if failures:
        raise RuntimeError(f'ASR workers failed: {failures}; inspect worker logs and rerun to resume')
    merged = {}
    output_fields = None
    for index, _, _, result in launched:
        worker_fields, worker_rows = read_csv(result)
        if output_fields is None:
            output_fields = worker_fields
        elif worker_fields != output_fields:
            raise ValueError('ASR worker output columns differ')
        expected = rows[index::workers]
        if len(worker_rows) != len(expected):
            raise ValueError(f'Worker {index} output is incomplete')
        for row in worker_rows:
            key = (row['split'], row['idx'])
            if key in merged or row['asr_status'] != 'ok':
                raise ValueError(f'Duplicate or failed ASR result: {key}')
            merged[key] = row
    if set(merged) != set(keys):
        raise ValueError('Merged ASR IDs do not match input')
    results = out / 'results.csv'
    write_csv(results, output_fields, [merged[key] for key in keys])
    selected = out / 'selected_max_mean_log_probability.csv'
    if selected.exists():
        selected.unlink()
    select(results, selected)
    print(json.dumps({'clips': len(rows), 'workers': workers, 'beams': beams,
                      'results_csv': str(results), 'selected_csv': str(selected)}, indent=2), flush=True)
    return selected


def select(input_csv, output_csv):
    csv.field_size_limit(100_000_000)
    input_csv, output_csv = Path(input_csv).resolve(), Path(output_csv).resolve()
    if output_csv.exists() or output_csv == input_csv:
        raise FileExistsError(f'Choose a new output CSV: {output_csv}')
    with input_csv.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    additions = ['beam_rank1_hypothesis', 'selected_beam_rank',
                 'selected_raw_log_probability', 'selected_beam_score',
                 'selected_generated_token_count', 'selected_mean_log_probability']
    if not {'hypothesis', 'asr_status', 'beam_candidates_json'} <= set(fields):
        raise ValueError('Input requires ASR hypothesis, status and beam candidates')
    if set(additions) & set(fields):
        raise ValueError('Input already contains selection output fields')
    counts = {}
    for row in rows:
        row['beam_rank1_hypothesis'] = row['hypothesis']
        row['selected_beam_rank'] = ''
        row['selected_raw_log_probability'] = ''
        row['selected_beam_score'] = ''
        row['selected_generated_token_count'] = ''
        row['selected_mean_log_probability'] = ''
        if row['asr_status'] != 'ok':
            continue
        candidates = json.loads(row['beam_candidates_json'])
        if not candidates or candidates[0]['hypothesis'] != row['beam_rank1_hypothesis']:
            raise ValueError(f'Misaligned beam candidates at {row.get("split")}/{row.get("idx")}')
        # Sentence length is the existing scored generated-token count,
        # including EOS and excluding decoder prompt/padded score positions.
        # Rank only the returned beams, never use a reference or ByT5 text.
        for candidate in candidates:
            count = candidate.get('generated_token_count')
            raw = candidate.get('raw_log_probability')
            if isinstance(count, bool) or count is None or int(count) != float(count) or int(count) < 1:
                raise ValueError('Every candidate needs a positive generated_token_count')
            if raw is None or not math.isfinite(float(raw)):
                raise ValueError('Every candidate needs a finite raw_log_probability')
        best = max(candidates, key=lambda candidate: (float(candidate['raw_log_probability']) / int(candidate['generated_token_count']),
                                                      -candidate['rank']))
        row['hypothesis'] = best['hypothesis']
        row['selected_beam_rank'] = best['rank']
        row['selected_raw_log_probability'] = best['raw_log_probability']
        row['selected_beam_score'] = best['score']
        token_count = best.get('generated_token_count')
        if token_count is not None:
            if int(token_count) < 1:
                raise ValueError('Selected candidate has no scored generated tokens')
            row['selected_generated_token_count'] = int(token_count)
            row['selected_mean_log_probability'] = float(best['raw_log_probability']) / int(token_count)
        counts[best['rank']] = counts.get(best['rank'], 0) + 1
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + additions)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'rows': len(rows), 'selected_rank_counts': counts,
                      'output_csv': str(output_csv)}, indent=2))
    return rows

