"""Package a seeded subset on the cluster, or unpack/verify it for local review.

Copies existing predictions and exact production WAVs; performs no inference.
Stable idx refers to the full Vaani extraction, not a review row number.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import random
import tarfile
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def pack(a):
    rows = read_csv(a.comparison)
    if not 0 < a.count <= len(rows) or len({r['idx'] for r in rows}) != len(rows):
        raise ValueError('Invalid count or duplicate source IDs')
    selected = sorted(random.Random(a.seed).sample(rows, a.count), key=lambda r: int(r['idx']))
    selection = {'source_comparison': str(a.comparison.resolve()), 'source_comparison_sha256': sha(a.comparison),
                 'population_clips': len(rows), 'clips': len(selected), 'seed': a.seed,
                 'selection': 'uniform_random_sample_then_sorted_by_production_idx',
                 'audio_file_pattern': 'audio/{production_idx:06d}.wav',
                 'lid_counts': dict(collections.Counter(r['lid_language'] for r in selected)),
                 'captioner_counts': dict(collections.Counter(r['captioner_language'] for r in selected))}
    a.archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = a.archive.with_suffix(a.archive.suffix + '.tmp')
    with tarfile.open(temporary, 'w:gz', compresslevel=3) as tar:
        for r in selected:
            audio = Path(r['audio_path'])
            if sha(audio) != r['audio_sha256']:
                raise ValueError(f'Production audio changed: {r["idx"]}')
            tar.add(audio, arcname=f'audio/{int(r["idx"]):06d}.wav', recursive=False)
        text = io.StringIO(newline='')
        writer = csv.DictWriter(text, list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
        for name, data in [('selected_comparison.csv', text.getvalue().encode('utf-8')),
                           ('selection.json', json.dumps(selection, indent=2).encode('utf-8'))]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    temporary.replace(a.archive)
    print(json.dumps({'archive': str(a.archive.resolve()), 'bytes': a.archive.stat().st_size,
                      'sha256': sha(a.archive), 'selection': selection}, indent=2))


def unpack(a):
    if (a.out / 'manual_review.csv').exists():
        raise ValueError('Use a new output directory to preserve manual annotations')
    if a.sha256 and sha(a.archive) != a.sha256:
        raise ValueError('Archive SHA256 mismatch')
    a.out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(a.archive, 'r:gz') as tar:
        for member in tar.getmembers():
            relative = Path(member.name)
            if not member.isfile() or relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unexpected archive member: {member.name}')
            target = a.out / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open('wb') as destination:
                while data := source.read(1024 * 1024):
                    destination.write(data)
    source = read_csv(a.out / 'selected_comparison.csv')
    selection = json.loads((a.out / 'selection.json').read_text())
    if len(source) != selection['clips'] or len({r['idx'] for r in source}) != len(source):
        raise ValueError('Wrong clip count or duplicate IDs')
    rows, manual = [], []
    for i, r in enumerate(source, 1):
        audio = a.out / f'audio/{int(r["idx"]):06d}.wav'
        if sha(audio) != r['audio_sha256']:
            raise ValueError(f'Copied WAV SHA256 mismatch: {r["idx"]}')
        binary = r['captioner_language'] in ['hindi', 'bhojpuri']
        same = r['lid_language'] == r['captioner_language']
        status = 'agreement' if same else ('binary_disagreement' if binary else 'captioner_unclear_other_or_no_speech')
        rows.append({'review_index': i, 'production_idx': r['idx'], 'local_audio_path': str(audio.resolve()),
                     'original_audio_filename': r['source_audio_filename'], 'comparison_status': status,
                     **r})
        manual.append({'review_index': i, 'production_idx': r['idx'], 'local_audio_path': str(audio.resolve()),
                       'original_audio_filename': r['source_audio_filename'], 'manual_language': '',
                       'contains_both': '', 'notes': ''})
    fields = list(rows[0])
    differences = [r for r in rows if r['comparison_status'] != 'agreement']
    binary_differences = [r for r in rows if r['comparison_status'] == 'binary_disagreement']
    write_csv(a.out / 'comparison.csv', fields, rows)
    write_csv(a.out / 'disagreements.csv', fields, differences)
    write_csv(a.out / 'binary_disagreements.csv', fields, binary_differences)
    write_csv(a.out / 'manual_review.csv', list(manual[0]), manual)
    summary = {**selection, 'local_audio_directory': str((a.out / 'audio').resolve()),
               'verified_audio_files': len(rows), 'counts': dict(collections.Counter(r['comparison_status'] for r in rows)),
               'binary_disagreement_directions': dict(collections.Counter(r['lid_language'] + ' -> ' + r['captioner_language'] for r in binary_differences)),
               'different_label_idx': [r['idx'] for r in differences]}
    (a.out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    report = ['# 100-clip local language review', '',
              f"Exact production WAVs: {summary['local_audio_directory']}",
              f"Verified SHA256 for all {len(rows)} WAVs. Selection seed {selection['seed']}.",
              'The sample is uniform from the completed 500-clip comparison, not restricted to disagreements.', '',
              'Use manual_review.csv for blind annotations, or comparison.csv to view both model labels.',
              'Use disagreements.csv for all different outputs and binary_disagreements.csv for Hindi/Bhojpuri flips.',
              'The filenames use production idx; review_index is a separate 1-based row number.',
              'These are model disagreements, not verified classification errors.', '',
              '| Production idx | LID | Captioner | Local WAV |', '|---:|---|---|---|']
    for r in differences:
        report.append(f"| {r['idx']} | {r['lid_language']} | {r['captioner_language']} | [listen](audio/{int(r['idx']):06d}.wav) |")
    (a.out / 'REPORT.md').write_text('\n'.join(report) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    remote = sub.add_parser('pack')
    remote.add_argument('--comparison', type=Path, default=Path('outputs/comparison.csv'))
    remote.add_argument('--count', type=int, default=100)
    remote.add_argument('--seed', type=int, default=42)
    remote.add_argument('--archive', type=Path, default=Path('exports/review_100.tar.gz'))
    local = sub.add_parser('unpack')
    local.add_argument('--archive', type=Path, required=True)
    local.add_argument('--out', type=Path, required=True)
    local.add_argument('--sha256')
    a = p.parse_args()
    {'pack': pack, 'unpack': unpack}[a.stage](a)


if __name__ == '__main__':
    main()
