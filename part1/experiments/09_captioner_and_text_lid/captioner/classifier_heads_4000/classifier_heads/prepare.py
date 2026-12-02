"""Extract the first N rows in sorted Parquet/shard-row order. Ignore transcripts."""
import argparse
import csv
from pathlib import Path

from .common import atomic_json, configuration


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parquet-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('data'))
    p.add_argument('--num-clips', type=int, default=4000)
    a = p.parse_args()
    if a.num_clips < 1:
        p.error('num-clips must be positive')
    files = sorted(a.parquet_dir.resolve().glob('*.parquet'))
    if not files:
        p.error('No Parquet files found')
    a.out.mkdir(parents=True, exist_ok=True)
    configuration(a.out / 'config.json', {'sources': [[str(f), f.stat().st_size, f.stat().st_mtime_ns] for f in files],
                  'num_clips': a.num_clips, 'order': 'sorted_shard_then_row', 'transcripts_used': False})
    fields = ['idx', 'file', 'audio_path', 'source_shard', 'source_row', 'speaker_key', 'duration_s']
    temp = a.out / 'manifest.csv.tmp'
    index = 0
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for shard in files:
            if index >= a.num_clips:
                break
            folder = a.out / 'audio' / shard.stem
            folder.mkdir(parents=True, exist_ok=True)
            source_row = 0
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=32, columns=['audio', 'duration', 'speakerImageHash', 'speakerID']):
                for row in batch.to_pylist():
                    if index >= a.num_clips:
                        break
                    data = row['audio']['bytes']
                    if not data or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
                        raise ValueError(f'Expected WAV: {shard.name}/{source_row}')
                    wav = folder / f'{source_row:06d}.wav'
                    if not wav.exists() or wav.stat().st_size != len(data):
                        part = wav.with_suffix('.tmp')
                        part.write_bytes(data)
                        part.replace(wav)
                    original = row['audio'].get('path') or wav.name
                    speaker = next((str(row.get(k)) for k in ('speakerImageHash', 'speakerID')
                                    if row.get(k) and str(row[k]).lower() not in ('na', 'none', 'unknown', '')), None)
                    if speaker is None:
                        speaker = 'filename:' + '_'.join(Path(original).stem.split('_')[:6])
                    writer.writerow({'idx': index, 'file': Path(original).name, 'audio_path': str(wav.resolve()),
                                     'source_shard': shard.name, 'source_row': source_row,
                                     'speaker_key': speaker, 'duration_s': row['duration']})
                    index += 1
                    source_row += 1
            print(f'prepared {index}/{a.num_clips}', flush=True)
    if index != a.num_clips:
        raise RuntimeError(f'Only {index} clips available')
    temp.replace(a.out / 'manifest.csv')
    atomic_json(a.out / 'summary.json', {'clips': index, 'transcripts_used': False})


if __name__ == '__main__':
    main()
