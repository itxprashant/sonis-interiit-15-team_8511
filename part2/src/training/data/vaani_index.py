"""SHA-256 index of the pinned Vaani Bhojpuri pool (CPU job, ~20-40 min): one row per parquet row.

  python -m src.training.data.vaani_index [--workers 8]     -> shared/vaani_bho_index.parquet

Columns: parquet (relative to P2_DATA_DIR), rg, idx (row group / row within it), source_row (row in the file), file
(Vaani's audio file name), duration (Vaani's `duration`), speakerID, gender, audio_sha256 (of the embedded WAV bytes).
The Part 1 manifests name every clip by the SHA-256 of these bytes, so this index is how the Bhojpuri training clips
are found in Vaani without any list of Vaani names (src.training.data.bho_manifest joins on audio_sha256).
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S

OUT = S.SHARED / 'vaani_bho_index.parquet'
META = ['duration', 'speakerID', 'gender']


def index_file(path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    rows, base = [], 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=['audio'] + META).to_pylist()
        for i, r in enumerate(t):
            a = r['audio'] or {}
            data = a.get('bytes') or b''
            rows.append({'parquet': str(S.VAANI_BHO / path.name), 'rg': rg, 'idx': i, 'source_row': base + i,
                         'file': str(a.get('path') or '').split('/')[-1], 'duration': r['duration'],
                         'speakerID': r['speakerID'], 'gender': r['gender'],
                         'audio_sha256': hashlib.sha256(data).hexdigest() if data else ''})
        base += len(t)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    seed_everything(0)
    files = sorted((S.DATA_DIR / S.VAANI_BHO).glob('*.parquet'))
    if not files:
        raise SystemExit(f'no parquet files under {S.DATA_DIR / S.VAANI_BHO}')
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(index_file, files) for r in part]
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f'{len(files)} files, {len(df)} rows, {df.audio_sha256.nunique()} distinct hashes -> {OUT}')


if __name__ == '__main__':
    main()
