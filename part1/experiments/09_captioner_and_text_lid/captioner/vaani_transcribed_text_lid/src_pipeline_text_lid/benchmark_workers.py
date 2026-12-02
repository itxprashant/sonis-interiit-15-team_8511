"""Compare 2/4/8 ASR workers on an A100, then run the chosen full-pipeline pilot."""
import csv
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from . import prepare_vaani_parquet, run_asr
from .checkpoint import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clips', type=int, default=96)
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--worker-counts', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--work-dir', type=Path, default=Path('calibration'))
    args = parser.parse_args()
    if not 8 <= args.clips <= 256:
        parser.error('clips must be between 8 and 256')
    root = Path.cwd()
    work = root / args.work_dir
    work.mkdir(exist_ok=True)
    if (work / 'approved_workers.json').exists():
        print('Worker calibration already completed', flush=True)
        return
    model = Path('<models>/indic-transcribe-core')
    import torch
    if torch.cuda.device_count() != args.gpus:
        raise RuntimeError(f'Expected {args.gpus} scheduler-assigned GPUs')
    gpu_args = ['-i', os.environ.get('CUDA_VISIBLE_DEVICES', ','.join(str(i) for i in range(args.gpus)))]
    gpu = subprocess.check_output(['nvidia-smi', *gpu_args, '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()
    total_memory = min(float(line.split(',')[-1].strip().split()[0]) for line in gpu.splitlines())
    if 'A100' not in gpu:
        raise RuntimeError(f'Expected A100 allocation; received {gpu}')
    manifest = prepare_vaani_parquet.run(
        '<data>/vaani/audio/Bhojpuri', work / 'prepared', 256)
    fields, rows = run_asr.read_csv(manifest)
    rows.sort(key=lambda r: float(r['duration_s']), reverse=True)
    # Include the longest pilot clips as a memory stress check.
    half = args.clips // 2
    chosen = rows[:half] + rows[half::max(1, (len(rows) - half) // (args.clips - half))][:args.clips - half]
    source = work / 'asr_manifest.csv'
    run_asr.write_csv(source, fields, chosen)
    prior = json.loads((work / 'worker_results.json').read_text())['runs'] if (work / 'worker_results.json').exists() else []
    results = []
    for workers in args.worker_counts:
        cached = next((r for r in prior if r['workers'] == workers and r['status'] == 'ok'), None)
        if cached:
            results.append(cached)
            continue
        directory = work / f'workers_{workers}'
        directory.mkdir(exist_ok=True)
        with (directory / 'gpu.csv').open('w') as telemetry:
            monitor = subprocess.Popen(['nvidia-smi', *gpu_args, '--query-gpu=timestamp,memory.used,utilization.gpu',
                                        '--format=csv,noheader,nounits', '-l', '1'], stdout=telemetry)
            started = time.perf_counter()
            result = {'workers': workers, 'gpus': args.gpus,
                      'workers_per_gpu': workers / args.gpus, 'clips': len(chosen),
                      'sample_audio_seconds': sum(float(r['duration_s']) for r in chosen)}
            try:
                run_asr.run(source, directory / 'asr', model, workers, 10, 2)
                result['status'] = 'ok'
                timings = [json.loads(p.read_text()) for p in (directory / 'asr').glob('worker_*/timing.json')]
                parallel_seconds = sum(t['inference_wall_seconds'] for t in timings) / workers
                result['parallel_inference_seconds_excluding_model_load'] = parallel_seconds
                result['full_input_asr_hours_by_clip_count'] = parallel_seconds / len(chosen) * 287492 / 3600
                result['full_input_asr_hours_by_audio_duration'] = parallel_seconds / result['sample_audio_seconds'] * 489.9044302037963
                result['estimate_scope'] = 'ASR only; all input clips assumed retained; stress sample includes long clips'
            except Exception as error:
                result.update(status='error', error=str(error))
            finally:
                result['elapsed_seconds_including_model_load'] = time.perf_counter() - started
                monitor.terminate()
                monitor.wait()
        memory = [float(line.split(',')[1]) for line in (directory / 'gpu.csv').read_text().splitlines()
                  if len(line.split(',')) == 3 and line.split(',')[1].strip().isdigit()]
        result['peak_gpu_memory_mib'] = max(memory, default=None)
        results.append(result)
        atomic_json(work / 'worker_results.json', {'gpu': gpu, 'runs': results})
    successful = [r for r in results if r['status'] == 'ok' and
                  r['peak_gpu_memory_mib'] is not None and r['peak_gpu_memory_mib'] < 0.8 * total_memory]
    if not successful:
        raise RuntimeError('No worker setting succeeded with 20% VRAM headroom; inspect calibration logs')
    best = min(successful, key=lambda r: r['parallel_inference_seconds_excluding_model_load'])
    atomic_json(work / 'approved_workers.json', {'workers': best['workers'], 'gpus': args.gpus, 'gpu': gpu,
                'benchmark_passed': True, 'note': 'Measured on pilot; timings include model loading', 'runs': results})



if __name__ == '__main__':
    main()
