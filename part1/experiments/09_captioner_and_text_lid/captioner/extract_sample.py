"""Extract only the selected Vaani audio files from the cluster's Bhojpuri Parquet shards.

Run on a compute node, not on a login node; this scans Parquet metadata.
"""
import argparse
import csv
from pathlib import Path

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--parquet-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    with args.sample.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error('Empty sample manifest')
    names = {row['original_audio_filename']: row for row in rows}
    if len(names) != len(rows):
        parser.error('Duplicate original audio filename in sample')
    found = {}
    for shard in sorted(args.parquet_dir.glob('*.parquet')):
        parquet = pq.ParquetFile(shard)
        if 'audio' not in parquet.schema_arrow.names:
            raise ValueError(f'No audio column in {shard}')
        for group in range(parquet.num_row_groups):
            paths = parquet.read_row_group(group, columns=['audio.path']).to_pylist()
            matches = []
            for index, item in enumerate(paths):
                audio = item.get('audio') or {}
                name = Path(audio.get('path') or '').name
                if name in names:
                    matches.append((index, name))
            if not matches:
                continue
            audio_rows = parquet.read_row_group(group, columns=['audio']).to_pylist()
            for index, name in matches:
                if name in found:
                    raise ValueError(f'Duplicate audio filename across Parquet: {name}')
                audio = audio_rows[index]['audio']
                data = audio.get('bytes')
                if not data:
                    raise ValueError(f'No embedded audio for {name}')
                source = names[name]
                suffix = Path(name).suffix.lower() or '.wav'
                target = args.output_dir / 'audio' / source['split'] / (source['idx'] + suffix)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                found[name] = str(target.resolve())
                print(f'extracted {len(found)}/{len(rows)}: {name}', flush=True)
        if len(found) == len(rows):
            break
    missing = set(names) - set(found)
    if missing:
        raise ValueError(f'{len(missing)} sample audio files missing: {sorted(missing)}')
    output = args.output_dir / 'extracted_sample.csv'
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) + ['audio_path'])
        writer.writeheader()
        writer.writerows({**row, 'audio_path': found[row['original_audio_filename']]}
                         for row in rows)
    print(output, flush=True)


if __name__ == '__main__':
    main()
