"""Spelling rules + ByT5 on shard K of N of a manifest, with the pipeline's OWN post_asr.run_byt5 (mode 'all'),
same model (model_final/byt5/byt5_best), conventions (conv3a.json) and change cap (cap.json) as the 490 h run.
Resumable: finished 64-row chunks are kept and skipped."""
import argparse
import csv
import sys
from pathlib import Path

CODE = Path('<earlier_run>/vaani_490h')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--k', type=int, required=True)
    p.add_argument('--n', type=int, required=True)
    p.add_argument('--batch', type=int, default=4)
    a = p.parse_args()
    sys.path.insert(0, str(CODE))
    from src_pipeline_final import post_asr
    with open(a.manifest, encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        fields, rows = r.fieldnames, list(r)
    shard = rows[a.k::a.n]
    a.out.mkdir(parents=True, exist_ok=True)
    src = a.out / 'input.csv'
    if not src.exists():
        with open(src, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(shard)
    print(f'shard {a.k}/{a.n}: {len(shard)} rows', flush=True)
    post_asr.run_byt5(src, a.out / 'byt5', CODE / 'model_final/byt5/byt5_best', CODE / 'model_final/byt5/artifacts',
                      chunk_size=64, batch=a.batch, maxlen=768, device='auto', postprocess_mode='all')


if __name__ == '__main__':
    main()
