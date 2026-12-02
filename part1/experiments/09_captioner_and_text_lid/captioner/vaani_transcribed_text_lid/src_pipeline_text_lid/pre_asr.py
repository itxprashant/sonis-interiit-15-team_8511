"""Select metadata-listed audio and apply the established amplitude gate.

This module contains the reference, audio I/O and amplitude operations
needed by the final pipeline. 
"""
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from .checkpoint import atomic_json, fingerprint, resume_rows


METADATA_FIELDS = ['idx', 'split', 'reference_raw', 'reference', 'reference_usable',
                   'source_shard', 'source_row', 'source_audio_filename']
SELECT_FIELDS = ['file', 'audio_path', 'language'] + METADATA_FIELDS
REPORT_FIELDS = ['file', 'audio_path', 'status', 'reason', 'peak_in_dbfs',
                 'peak_out_dbfs', 'gain', 'clipped_fraction_in', 'out_path',
                 'out_sha256', 'language'] + METADATA_FIELDS


def clean_reference(text):
    text = unicodedata.normalize('NFC', str(text or ''))
    text = re.sub(r'<[^>]*>|\[[^\]]*\]|\{[^}]*\}', ' ', text)
    text = re.sub(r"[A-Za-z]+(?:[_'-][A-Za-z]+)*", ' ', text)
    text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)
    return ' '.join(text.replace('--', ' ').split())


def reference_metadata(row):
    original = next((row[key] for key in ('reference_raw', 'reference', 'transcript')
                     if row.get(key, '').strip()), '')
    uncertain = bool(re.search(r'[\[<]\s*(?:inaudible|unintelligible)\s*[\]>]|unknown_segment', original, re.I))
    cleaned = clean_reference(original)
    eligible = bool(cleaned) and not uncertain and str(row.get('reference_usable', 'true')).lower() not in ('false', '0')
    return {'reference_raw': original, 'reference': cleaned, 'reference_usable': eligible}


def read_csv(path):
    csv.field_size_limit(100_000_000)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError('Duplicate metadata columns')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Malformed metadata CSV')
    return fields, rows


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def select(audio_dir, metadata_csv, num_clips=None):
    audio_dir, metadata_csv = Path(audio_dir).resolve(), Path(metadata_csv).resolve()
    if not audio_dir.is_dir():
        raise NotADirectoryError(audio_dir)
    if num_clips is not None and num_clips < 1:
        raise ValueError('--num-clips must be positive')
    fields, rows = read_csv(metadata_csv)
    if not {'audio_path', 'out_path', 'file'} & set(fields):
        raise ValueError('Metadata requires an audio_path/out_path/file column')
    selected = []
    for i, row in enumerate(rows):
        if row.get('status') and row['status'] not in ('kept', 'ok'):
            continue
        meta = reference_metadata(row)
        value = row.get('audio_path') or row.get('out_path') or row.get('file')
        if not value or not value.strip():
            raise ValueError(f'Missing audio path at metadata row {i}')
        audio = Path(value)
        audio = (audio_dir / audio).resolve() if not audio.is_absolute() else audio.resolve()
        if not audio.is_relative_to(audio_dir):
            raise ValueError(f'Audio outside input directory: {audio}')
        if not audio.is_file():
            raise FileNotFoundError(audio)
        record = {**row, **meta, 'idx': row.get('idx', str(i)),
                  'split': row.get('split', row.get('config', '')),
                  'file': row.get('file') or audio.name, 'audio_path': str(audio)}
        selected.append({field: record.get(field, '') for field in SELECT_FIELDS})
        if num_clips is not None and len(selected) == num_clips:
            break
    if not selected:
        raise ValueError('No metadata-listed audio selected')
    if num_clips is not None and len(selected) < num_clips:
        raise ValueError(f'Only {len(selected)} eligible metadata rows available; requested {num_clips}')
    if len({(r['split'], r['idx']) for r in selected}) != len(selected):
        raise ValueError('Duplicate split/idx identifiers')
    if len({r['audio_path'] for r in selected}) != len(selected):
        raise ValueError('Duplicate selected audio paths')
    return selected


def read_audio(path):
    try:
        import soundfile as sf
        samples, sr = sf.read(str(path), dtype='float64', always_2d=True)
        return samples.mean(axis=1), sr
    except ImportError:
        from scipy.io import wavfile
        sr, samples = wavfile.read(str(path))
        if samples.dtype == np.uint8:
            samples = (samples.astype(np.float64) - 128) / 128
        elif np.issubdtype(samples.dtype, np.signedinteger):
            samples = samples.astype(np.float64) / (float(np.iinfo(samples.dtype).max) + 1)
        else:
            samples = samples.astype(np.float64)
        return (samples.mean(axis=1) if samples.ndim > 1 else samples), sr


def resample(samples, sr, target=16000):
    if sr == target:
        return samples
    from scipy.signal import resample_poly
    divisor = math.gcd(int(sr), int(target))
    return resample_poly(samples, target // divisor, sr // divisor)


def write_wav(path, samples, sr=16000):
    from scipy.io import wavfile
    wavfile.write(str(path), sr, np.round(np.clip(samples, -1, 1) * 32767).astype(np.int16))


def peak_normalize(samples, target_dbfs, max_gain):
    peak = float(np.abs(samples).max()) if samples.size else 0.0
    if peak <= 0:
        return samples, 1.0
    gain = float(np.clip(10 ** (target_dbfs / 20) / peak, 1.0, max_gain))
    return samples * gain, gain


def amplify(manifest, out_dir, audio_root, target_peak_dbfs=-3.0, max_gain=4.0,
            min_peak_dbfs=-25.0, max_clipped_fraction=0.01):
    values = (target_peak_dbfs, max_gain, min_peak_dbfs, max_clipped_fraction)
    if not all(map(math.isfinite, values)) or not (-100 <= min_peak_dbfs <= 0 and
            target_peak_dbfs <= 0 and max_gain >= 1 and 0 <= max_clipped_fraction <= 1):
        raise ValueError('Invalid amplitude thresholds')
    _, records = read_csv(manifest)
    out, root = Path(out_dir).resolve(), Path(audio_root).resolve()
    out.mkdir(parents=True, exist_ok=True)
    destinations = []
    for record in records:
        path = Path(record['audio_path'])
        destinations.append((path.relative_to(root) if path.is_relative_to(root)
                             else Path(path.name)).with_suffix('.wav'))
    if len(set(destinations)) != len(destinations):
        raise ValueError('Output audio paths collide')
    report = out / 'preprocess_report.csv'
    destinations_by_path = dict(zip([r['audio_path'] for r in records], destinations))
    def process(record):
        destination = destinations_by_path[record['audio_path']]
        row = {field: record.get(field, '') for field in REPORT_FIELDS}
        row.update(status='error', reason='', out_path='', out_sha256='')
        try:
            samples, sr = read_audio(record['audio_path'])
            if not len(samples) or not np.isfinite(samples).all():
                raise ValueError('Empty or nonfinite audio')
            samples = resample(samples, sr)
            peak = float(np.max(np.abs(samples)))
            row['peak_in_dbfs'] = 20 * math.log10(max(peak, 1e-10))
            row['clipped_fraction_in'] = float(np.mean(np.abs(samples) >= 0.999))
            output, gain = peak_normalize(samples, target_peak_dbfs, max_gain)
            post_peak = float(np.max(np.abs(output)))
            row.update(gain=gain, peak_out_dbfs=20 * math.log10(max(post_peak, 1e-10)))
            if row['clipped_fraction_in'] > max_clipped_fraction:
                row.update(status='removed', reason='excessive_input_clipping')
            elif row['peak_out_dbfs'] < min_peak_dbfs:
                row.update(status='removed', reason='low_amplitude_after_gain')
            else:
                path = out / destination
                path.parent.mkdir(parents=True, exist_ok=True)
                write_wav(path, output)
                row.update(status='kept', audio_path=str(path), out_path=str(destination),
                           out_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as error:
            row.update(status='error', reason=f'{type(error).__name__}: {error}')
        return row
    input_stats = hashlib.sha256()
    for record in records:
        stat = Path(record['audio_path']).stat()
        input_stats.update(json.dumps([record['audio_path'], stat.st_size, stat.st_mtime_ns]).encode())
    settings = {'manifest_sha256': fingerprint(manifest), 'audio_root': str(root),
                'input_audio_stats_sha256': input_stats.hexdigest(),
                'target_peak_dbfs': target_peak_dbfs, 'max_gain': max_gain,
                'min_peak_dbfs': min_peak_dbfs, 'max_clipped_fraction': max_clipped_fraction}
    def valid(row):
        return row['status'] != 'kept' or (Path(row['audio_path']).is_file() and
                fingerprint(row['audio_path']) == row['out_sha256'])
    rows = list(resume_rows(records, out / 'amplitude.jsonl', settings, process, valid))
    counts = Counter(row['status'] for row in rows)
    write_csv(report, REPORT_FIELDS, rows)
    atomic_json(out / 'config.json', {**settings, 'counts': dict(counts)})
    return counts


def run(audio_dir, metadata_csv, out_dir, num_clips=None, target_peak_dbfs=-3.0,
        max_gain=4.0, min_peak_dbfs=-25.0, max_clipped_fraction=0.01):
    out_dir, audio_dir = Path(out_dir).resolve(), Path(audio_dir).resolve()
    if out_dir == audio_dir or out_dir.is_relative_to(audio_dir):
        raise ValueError('Output directory must be outside the audio directory')
    selected = select(audio_dir, metadata_csv, num_clips)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / 'selected_input.csv'
    if manifest.exists():
        if read_csv(manifest)[1] != [
            {field: str(record[field]) for field in SELECT_FIELDS} for record in selected
        ]:
            raise ValueError('Selected manifest changed; use a new output directory')
    else:
        write_csv(manifest, SELECT_FIELDS, selected)
    amp_dir = out_dir / 'amplitude'
    report = amp_dir / 'preprocess_report.csv'
    counts = amplify(manifest, amp_dir, audio_dir, target_peak_dbfs,
                     max_gain, min_peak_dbfs, max_clipped_fraction)
    if counts['error']:
        raise RuntimeError(f'Amplitude stage had {counts["error"]} errors; rerun to retry')
    return manifest, report


def speech_seconds(samples, sr, active_db):
    """Unchanged 25 ms / 10 ms relative-energy heuristic from the old LID stage."""
    n, hop = int(0.025 * sr), int(0.010 * sr)
    if len(samples) < n:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(samples, n)[::hop]
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    if db.max() < -90:
        return 0.0
    return float((db >= db.max() - active_db).sum()) * hop / sr


def run_duration(amplitude_report, out_dir, min_speech_s=2.0, active_db=35.0):
    """Apply the existing duration gate to ALL amplitude-kept clips, without LID."""
    if not all(map(math.isfinite, (min_speech_s, active_db))) or min_speech_s < 0 or active_db < 0:
        raise ValueError('Duration and activity thresholds must be finite and nonnegative')
    out = Path(out_dir).resolve()
    _, records = read_csv(amplitude_report)
    records = [r for r in records if r['status'] == 'kept']
    if not records:
        raise ValueError('No amplitude-kept clips for duration filtering')
    fields = SELECT_FIELDS
    records = [{k:r.get(k, '') for k in fields} for r in records]
    def process(record):
        row = {**record, 'active_s': '', 'status': 'error', 'reason': ''}
        try:
            samples, sr = read_audio(record['audio_path'])
            active = speech_seconds(samples, sr, active_db)
            row['active_s'] = active
            if active <= min_speech_s:
                row.update(status='removed', reason=f'active_s<={min_speech_s}')
            else:
                row['status'] = 'kept'
        except Exception as error:
            row['reason'] = f'{type(error).__name__}: {error}'
        return row
    settings = {'input_sha256':fingerprint(amplitude_report),
                'min_speech_s':min_speech_s,'active_db':active_db,'audio_lid':False}
    rows = list(resume_rows(records,out/'duration.jsonl',settings,process))
    write_csv(out/'duration_report.csv',fields+['active_s','status','reason'],rows)
    statuses = Counter(r['status'] for r in rows)
    atomic_json(out/'summary.json',{'clips':len(records),**settings,'statuses':dict(statuses)})
    if statuses['error']:
        raise RuntimeError('Duration gate had errors; rerun to retry failed rows')
    kept = [{k:r[k] for k in fields} for r in rows if r['status']=='kept']
    if not kept:
        raise ValueError('No clips survived duration filtering')
    manifest = out/'asr_manifest.csv'
    write_csv(manifest,fields,kept)
    return manifest
