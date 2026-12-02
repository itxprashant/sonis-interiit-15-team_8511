"""Canary-family ASR (indic-transcribe-core or -flex) on shard K of N of a language's asr_manifest.csv, with the 490 h
pipeline's OWN worker (src_pipeline_final.asr_worker) and beam selection (run_asr.select): 10 beams, all 10 candidates
scored, best = highest raw log-probability, 30 s cap, native script. The only change from asr_all/asr_shard.py is
that the language code is a parameter (run_asr.run hard-codes 'bho'): Maithili -> core 'mai',
Chhattisgarhi -> flex 'hne'. Resumable: re-submitting the same K/N continues from the workers' journals."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

CODE = '<earlier_run>/vaani_490h'
MODELS = {'core': '<models>/indic-transcribe-core',
          'flex': '<models>/indic-transcribe-flex'}
sys.path.insert(0, CODE)
from src_pipeline_final.run_asr import read_csv, write_csv, select   # noqa: E402
from src_pipeline_final.checkpoint import atomic_json   # noqa: E402


def run_lang(manifest, out, model, language, workers=8, beams=10, threads=2, checkpoint_every=25):
    """run_asr.run with the language as a parameter; everything else unchanged."""
    fields, rows = read_csv(manifest)
    keys = [(r['split'], r['idx']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate split/idx in source manifest')
    out.mkdir(parents=True, exist_ok=True)
    config = {'manifest_sha256': hashlib.sha256(Path(manifest).read_bytes()).hexdigest(),
              'model': str(Path(model).resolve()), 'language': language, 'workers': workers, 'beams': beams,
              'input_count': len(rows)}
    if (out / 'run_config.json').exists() and json.loads((out / 'run_config.json').read_text()) != config:
        raise ValueError('Source or model settings changed; use a new output directory')
    atomic_json(out / 'run_config.json', config)
    assigned = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    gpu_ids = [v.strip() for v in assigned.split(',') if v.strip() and v.strip() != '-1']
    launched = []
    for index in range(workers):
        wdir = out / f'worker_{index:02d}'
        wdir.mkdir(exist_ok=True)
        wman, wrows = wdir / 'manifest.csv', rows[index::workers]
        if not wrows:
            continue
        if wman.exists():
            if read_csv(wman)[1] != wrows:
                raise ValueError(f'Shard changed: {wman}')
        else:
            write_csv(wman, fields, wrows)
        result = wdir / 'results.csv'
        cmd = [sys.executable, '-m', 'src_pipeline_final.asr_worker', str(wman), '--out', str(result),
               '--model', str(model), '--local-files-only', '--language', language, '--num-beams', str(beams),
               '--num-candidates', str(beams), '--threads', str(threads), '--checkpoint-every', str(checkpoint_every)]
        if result.exists() or result.with_suffix('.jsonl').exists():
            cmd.append('--resume')
        env = os.environ.copy()
        if gpu_ids:
            env['CUDA_VISIBLE_DEVICES'] = gpu_ids[index % len(gpu_ids)]
        log = (wdir / 'asr.log').open('a', encoding='utf-8')
        launched.append((index, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log, result))
        print(f'worker {index}: {len(wrows)} clips', flush=True)
    failures = []
    for index, proc, log, _ in launched:
        code = proc.wait()
        log.close()
        print(f'worker {index} exit={code}', flush=True)
        if code:
            failures.append(index)
    if failures:
        raise RuntimeError(f'ASR workers failed: {failures}; rerun to resume')
    merged, ofields = [], None
    for index, _, _, result in launched:
        wf, wr = read_csv(result)
        ofields = ofields or wf
        if len(wr) != len(rows[index::workers]):
            raise ValueError(f'Worker {index} output is incomplete')
        merged += wr
    order = {k: i for i, k in enumerate(keys)}
    merged.sort(key=lambda r: order[(r['split'], r['idx'])])
    write_csv(out / 'results.csv', ofields, merged)
    sel = out / 'selected_max_log_probability.csv'
    if sel.exists():
        sel.unlink()
    select(out / 'results.csv', sel)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', choices=sorted(MODELS), required=True)
    p.add_argument('--language', required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int, help='first rows of the shard only (smoke)')
    a = p.parse_args()
    with open(a.manifest, encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        fields, rows = r.fieldnames, list(r)
    shard = rows[a.k::a.n][:a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    man = a.out / 'manifest.csv'
    if man.exists():
        if read_csv(man)[1] != shard:
            raise ValueError(f'{man} differs from shard {a.k}/{a.n}; use a new --out')
    else:
        write_csv(man, fields, shard)
    print(f'{a.model}/{a.language} shard {a.k}/{a.n}: {len(shard)} clips -> {a.out}', flush=True)
    run_lang(man, a.out / 'asr', MODELS[a.model], a.language, workers=a.workers)


if __name__ == '__main__':
    main()
