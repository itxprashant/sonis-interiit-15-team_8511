"""Stage 1 -- audio. Per Vaani parquet shard, for every clip:

  1. prepared WAV   the embedded WAV bytes, unchanged (their SHA-256 is the baseline manifest's audio hash);
  2. amplitude step mono, resampled to 16 kHz, peak normalised to -3 dBFS with at most 4x gain. Removed if more than
                    1 % of the input samples are at full scale (clipping) or the peak is still below -25 dBFS;
  3. active speech  seconds of 25 ms frames (10 ms hop) within 35 dB of the loudest frame, on the amplitude output.
                    The 2 s gate itself (active speech > 2 s) is applied when the manifest is built.

These are the functions of the original 490 h pipeline, copied here unchanged; they were checked to give byte-identical
WAVs and identical active-speech seconds on the Bhojpuri run.

    python -m src.pre_asr.audio --language Magahi --k 0 --n 4          # parquet shards k, k+n, ... of the pool
    python -m src.pre_asr.audio --language Magahi --merge              # -> work/magahi/audio.csv (global idx)

Writes work/<lang>/prepared/<shard>/<row>.wav, work/<lang>/amplitude/<shard>/<row>.wav and work/<lang>/audio/<shard>.csv.
A shard whose CSV exists is skipped, so a job resubmitted after a crash continues.
"""
import argparse
import hashlib
import math
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from include import config as C
from include.fileio import read_csv, require, shard, write_csv, write_json

META = ['speakerID', 'gender', 'state', 'district', 'pincode', 'isTranscriptionAvailable', 'transcript']
FIELDS = (['source_shard', 'source_row', 'file', 'duration_s'] + META +
          ['prepared_path', 'prepared_sha256', 'amp_status', 'amp_reason', 'peak_in_dbfs', 'peak_out_dbfs', 'gain',
           'clipped_fraction_in', 'amp_path', 'amp_sha256', 'active_s'])


# ---------------------------------------------------------------- the 490 h pipeline's functions, unchanged
def read_audio(path):
    import soundfile as sf
    samples, sr = sf.read(str(path), dtype='float64', always_2d=True)
    return samples.mean(axis=1), sr


def resample(samples, sr, target=C.SAMPLE_RATE):
    if sr == target:
        return samples
    from scipy.signal import resample_poly
    divisor = math.gcd(int(sr), int(target))
    return resample_poly(samples, target // divisor, sr // divisor)


def write_wav(path, samples, sr=C.SAMPLE_RATE):
    from scipy.io import wavfile
    wavfile.write(str(path), sr, np.round(np.clip(samples, -1, 1) * 32767).astype(np.int16))


def peak_normalize(samples, target_dbfs, max_gain):
    peak = float(np.abs(samples).max()) if samples.size else 0.0
    if peak <= 0:
        return samples, 1.0
    gain = float(np.clip(10 ** (target_dbfs / 20) / peak, 1.0, max_gain))
    return samples * gain, gain


def speech_seconds(samples, sr, active_db=C.ACTIVE_DB):
    n, hop = int(C.ACTIVE_FRAME_S * sr), int(C.ACTIVE_HOP_S * sr)
    if len(samples) < n:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(samples, n)[::hop]
    db = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    if db.max() < -90:
        return 0.0
    return float((db >= db.max() - active_db).sum()) * hop / sr


# ---------------------------------------------------------------- one clip, one shard
def process_clip(data, prepared, amplified):
    """Steps 1-3 for one clip; returns the audio columns of its row. Errors are recorded, never raised."""
    if not data or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError(f'{prepared}: expected embedded WAV bytes')
    if not prepared.exists() or prepared.stat().st_size != len(data):
        tmp = prepared.with_suffix('.wav.tmp')
        tmp.write_bytes(data)
        tmp.replace(prepared)
    row = {'prepared_path': str(prepared), 'prepared_sha256': hashlib.sha256(data).hexdigest(),
           'amp_status': 'error', 'amp_reason': '', 'amp_path': '', 'amp_sha256': '', 'active_s': ''}
    try:
        samples, sr = read_audio(prepared)
        if not len(samples) or not np.isfinite(samples).all():
            raise ValueError('empty or non-finite audio')
        samples = resample(samples, sr)
        peak = float(np.max(np.abs(samples)))
        row['peak_in_dbfs'] = 20 * math.log10(max(peak, 1e-10))
        row['clipped_fraction_in'] = float(np.mean(np.abs(samples) >= 0.999))
        output, gain = peak_normalize(samples, C.TARGET_PEAK_DBFS, C.MAX_GAIN)
        post_peak = float(np.max(np.abs(output)))
        row.update(gain=gain, peak_out_dbfs=20 * math.log10(max(post_peak, 1e-10)))
        if row['clipped_fraction_in'] > C.MAX_CLIPPED_FRACTION:
            row.update(amp_status='removed', amp_reason='excessive_input_clipping')
        elif row['peak_out_dbfs'] < C.MIN_PEAK_DBFS:
            row.update(amp_status='removed', amp_reason='low_amplitude_after_gain')
        else:
            write_wav(amplified, output)
            row.update(amp_status='kept', amp_path=str(amplified),
                       amp_sha256=hashlib.sha256(amplified.read_bytes()).hexdigest())
            again, sr2 = read_audio(amplified)          # active speech is measured on the amplitude-normalised copy (the manifest ships the original)
            row['active_s'] = speech_seconds(again, sr2)
    except Exception as e:
        row.update(amp_status='error', amp_reason=f'{type(e).__name__}: {e}')
    return row


def process_shard(args):
    parquet, out, limit = args
    import pyarrow.parquet as pq
    table = out / 'audio' / f'{parquet.stem}.csv'
    if table.exists():
        return parquet.name, 'skipped'
    pdir, adir = out / 'prepared' / parquet.stem, out / 'amplitude' / parquet.stem
    pdir.mkdir(parents=True, exist_ok=True)
    adir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(parquet)
    columns = ['audio', 'duration'] + [c for c in META if c in pf.schema_arrow.names]
    rows, r = [], 0
    for batch in pf.iter_batches(batch_size=64, columns=columns):
        for rec in batch.to_pylist():
            if limit is not None and r >= limit:
                break
            name = f'{r:06d}.wav'
            row = {'source_shard': parquet.name, 'source_row': r,
                   'file': Path(rec['audio'].get('path') or name).name, 'duration_s': rec['duration']}
            row.update({c: rec.get(c) or '' for c in META})
            row.update(process_clip(rec['audio'].get('bytes'), pdir / name, adir / name))
            rows.append(row)
            r += 1
    write_csv(table, FIELDS, rows)
    return parquet.name, f'{len(rows)} clips'


def vaani_shards(language):
    """The language's Vaani parquet shards, sorted; stops if there are none (wrong P1_VAANI_DIR or no download)."""
    folder = C.VAANI / language
    require(folder, hint='python tools/download.py vaani <Language>, or set P1_VAANI_DIR (README, "Models and data")')
    parquets = sorted(folder.glob('*.parquet'))
    if not parquets:
        raise SystemExit(f'no *.parquet shards in {folder}')
    return parquets


def merge(language):
    """Concatenate the shard tables in shard order and number the clips: idx = position in the pool."""
    out = C.lang_dir(language)
    parquets = vaani_shards(language)
    missing = [p.name for p in parquets if not (out / 'audio' / f'{p.stem}.csv').exists()]
    if missing:
        raise SystemExit(f'{len(missing)} shards not processed yet, e.g. {missing[:3]}')
    rows = []
    for p in parquets:
        rows += read_csv(out / 'audio' / f'{p.stem}.csv')[1]
    # tables written by an earlier run with a relative --out hold paths relative to the folder above that output
    # (e.g. 'Magahi/amplitude/...'); make every path absolute so later stages work from any directory
    anchor = (out / 'audio').resolve().parent.parent
    for i, row in enumerate(rows):
        row['idx'] = i
        for col in ('prepared_path', 'amp_path'):
            if row[col] and not Path(row[col]).is_absolute():
                row[col] = str(anchor / row[col])
    errors = [r for r in rows if r['amp_status'] == 'error']
    if errors:
        raise SystemExit(f'{len(errors)} audio errors, e.g. {errors[0]["amp_reason"]}; rerun those shards')
    write_csv(out / 'audio.csv', ['idx'] + FIELDS, rows)
    hours = sum(float(r['duration_s']) for r in rows) / 3600
    kept = [r for r in rows if r['amp_status'] == 'kept']
    write_json(out / 'audio_summary.json', {
        'clips': len(rows), 'hours': round(hours, 2), 'amplitude_kept': len(kept),
        'amplitude_removed': len(rows) - len(kept),
        'pass_2s_gate': sum(float(r['active_s']) > C.MIN_ACTIVE_S for r in kept),
        'human_transcribed': sum(bool(r['transcript'].strip()) for r in rows)})
    print(f'{language}: {len(rows)} clips, {hours:.1f} h -> {out / "audio.csv"}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n', type=int, default=1)
    p.add_argument('--processes', type=int, default=int(os.environ.get('NCPUS', 4)))
    p.add_argument('--limit', type=int, help='first rows of each shard only (smoke test)')
    p.add_argument('--merge', action='store_true')
    a = p.parse_args()
    if a.merge:
        return merge(a.language)
    out = C.lang_dir(a.language)
    if not 0 <= a.k < a.n:
        p.error(f'need 0 <= --k < --n, got --k {a.k} --n {a.n}')
    parquets = shard(vaani_shards(a.language), a.k, a.n)
    print(f'{a.language}: {len(parquets)} parquet shards (part {a.k}/{a.n}) on {a.processes} processes', flush=True)
    with Pool(a.processes) as pool:
        for name, status in pool.imap_unordered(process_shard, [(q, out, a.limit) for q in parquets]):
            print(name, status, flush=True)


if __name__ == '__main__':
    main()
