"""Rebuild the audio of one language's manifests from Vaani itself (no audio is distributed with this repository).

Every pair_id is clip_<first 20 hex digits of the SHA-256 of the clip's audio>, and audio_sha256 is the full hash, so
the files can be recovered without any list of Vaani names: read the pinned Vaani pool (audio/<Language>/*.parquet,
tools/download.py vaani <Language>), hash the WAV bytes embedded in each row, and write every row whose
hash a manifest asks for to audio/<pair_id>.wav -- byte for byte the Vaani file. Each written file is checked against
its hash; a manifest row whose audio is not found is reported (and makes the run fail).

    python -m src.post_asr.fetch_audio --language Maithili [--workers 8]   # -> manifests/maithili/audio/ (or $P1_AUDIO_DIR)
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from include import config as C


def wanted_hashes(language):
    out = C.MANIFESTS / language.lower()
    shas = set()
    for name in ('pipeline_manifest.csv', 'baseline_pipeline_manifest.csv'):
        if (out / name).exists():
            shas |= set(pd.read_csv(out / name, dtype=str, usecols=['audio_sha256'])['audio_sha256'])
    if not shas:
        raise SystemExit(f'no manifests in {out}')
    return shas


def scan(args):
    """Write the wanted clips of one parquet file; return the hashes written."""
    parquet, wanted, audio_dir = args
    import pyarrow.parquet as pq
    found = set()
    pf = pq.ParquetFile(parquet)
    for batch in pf.iter_batches(columns=['audio'], batch_size=256):
        for item in batch.column('audio').to_pylist():
            data = (item or {}).get('bytes')
            if not data:
                continue
            sha = hashlib.sha256(data).hexdigest()
            if sha in wanted and sha not in found:
                dst = Path(audio_dir) / f'clip_{sha[:20]}.wav'
                if not (dst.exists() and dst.stat().st_size == len(data)):
                    tmp = dst.with_suffix('.wav.tmp')
                    tmp.write_bytes(data)
                    tmp.replace(dst)
                found.add(sha)
    return found


def fetch(language, workers=4):
    wanted = wanted_hashes(language)
    audio_dir = C.audio_dir(language)
    audio_dir.mkdir(parents=True, exist_ok=True)
    parquets = sorted((C.VAANI / language).glob('*.parquet'))
    if not parquets:
        raise SystemExit(f'no parquet files in {C.VAANI / language}: run tools/download.py vaani {language}')
    found = set()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, got in enumerate(ex.map(scan, [(p, wanted, audio_dir) for p in parquets]), 1):
            found |= got
            if i % 10 == 0 or i == len(parquets):
                print(f'  {i}/{len(parquets)} parquet files, {len(found)}/{len(wanted)} clips', flush=True)
    missing = wanted - found
    print(f'{language}: {len(found)} of {len(wanted)} clips written to {audio_dir}')
    if missing:
        raise SystemExit(f'{len(missing)} clips not found in the Vaani pool, e.g. {sorted(missing)[:3]}: is it the '
                         f'pinned revision {C.VAANI_REVISION[:8]}?')
    return len(found)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    fetch(a.language, a.workers)


if __name__ == '__main__':
    main()
