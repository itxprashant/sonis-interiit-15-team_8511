"""Extract embedded WAVs and blank-reference metadata from local Vaani shards.

Run from the project root with python -m src_pipeline_text_lid.prepare_vaani_parquet
--parquet-dir PATH --output-dir PATH. Rerunning the same command resumes by
reusing complete audio files. No transcript column from the source is read.
The metadata retains global idx, original filename, source shard and row index.
"""
import argparse
import csv
import json
from pathlib import Path

from .checkpoint import atomic_json


def run(parquet_dir, output_dir, num_clips=None):
    import pyarrow.parquet as pq
    source, out = Path(parquet_dir).resolve(), Path(output_dir).resolve()
    if num_clips is not None and num_clips < 1:
        raise ValueError('num-clips must be positive')
    if out == source or out.is_relative_to(source):
        raise ValueError('Output must be outside the Parquet directory')
    files = sorted(source.glob('*.parquet'))
    if not files:
        raise ValueError('No Parquet shards found')
    out.mkdir(parents=True, exist_ok=True)
    config = {'sources': [[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in files],
              'references': 'always_blank', 'num_clips': num_clips, 'format': 1}
    config_path = out / 'prepare_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Source shards changed; use a new output directory')
    atomic_json(config_path, config)
    fields = ['idx', 'split', 'file', 'audio_path', 'reference', 'reference_usable',
              'source_shard', 'source_row', 'source_audio_filename', 'duration_s']
    destination = out / 'metadata.csv'
    temp = destination.with_suffix('.csv.tmp')
    idx = 0
    hours = 0.0
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for shard in files:
            if num_clips is not None and idx >= num_clips:
                break
            shard_row = 0
            audio_dir = out / 'audio' / shard.stem
            audio_dir.mkdir(parents=True, exist_ok=True)
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=['audio', 'duration']):
                for row in batch.to_pylist():
                    if num_clips is not None and idx >= num_clips:
                        break
                    audio = row['audio']
                    data = audio.get('bytes')
                    if not data or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
                        raise ValueError(f'Expected embedded WAV: {shard.name}/{shard_row}')
                    wav = audio_dir / f'{shard_row:06d}.wav'
                    if not wav.exists() or wav.stat().st_size != len(data):
                        temporary = wav.with_suffix('.wav.tmp')
                        temporary.write_bytes(data)
                        temporary.replace(wav)
                    original = audio.get('path') or wav.name
                    writer.writerow({'idx': idx, 'split': 'train', 'file': Path(original).name,
                                     'audio_path': str(wav), 'reference': '', 'reference_usable': False,
                                     'source_shard': shard.name, 'source_row': shard_row,
                                     'source_audio_filename': original, 'duration_s': row['duration']})
                    hours += float(row['duration']) / 3600
                    shard_row += 1
                    idx += 1
            stream.flush()
            print(f'prepared {shard.name}: {shard_row} clips; total={idx}', flush=True)
    temp.replace(destination)
    atomic_json(out / 'summary.json', {'clips': idx, 'hours': hours, 'metadata': str(destination),
                                     'audio_dir': str(out / 'audio'), 'references_used': False})
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--num-clips', type=int, help='Optional preparation limit; default is all')
    args = parser.parse_args()
    run(args.parquet_dir, args.output_dir, args.num_clips)


if __name__ == '__main__':
    main()
