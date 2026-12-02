"""Transcribe shard K of N of a manifest with the pipeline's OWN ASR code (src_pipeline_final.run_asr of the 490 h
run), so new transcripts are made exactly like the existing 199,891: indic-transcribe-core, language fixed to 'bho',
10 beams, all 10 candidates scored, best = highest raw log-probability, 30 s cap, 8 worker processes on one GPU.
Resumable (the workers' JSONL journals): re-submitting the same K/N continues. If some clips fail (e.g. > 30 s),
run_asr refuses to merge; the per-worker results.csv files are kept and merge_all.py reads them directly.
"""
import argparse
import csv
import sys
from pathlib import Path

CODE = '<earlier_run>/vaani_490h'
MODEL = '<models>/indic-transcribe-core'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    sys.path.insert(0, CODE)
    from src_pipeline_final import run_asr
    with open(a.manifest, encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    shard = rows[a.k::a.n]
    a.out.mkdir(parents=True, exist_ok=True)
    man = a.out / 'manifest.csv'
    if man.exists():
        with open(man, encoding='utf-8-sig', newline='') as f:
            if list(csv.DictReader(f)) != shard:
                raise ValueError(f'{man} differs from shard {a.k}/{a.n}; use a new --out')
    else:
        with open(man, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(shard)
    print(f'shard {a.k}/{a.n}: {len(shard)} clips -> {a.out}', flush=True)
    run_asr.run(man, a.out / 'asr', MODEL, workers=a.workers, beams=10, threads=2, checkpoint_every=25)


if __name__ == '__main__':
    main()
