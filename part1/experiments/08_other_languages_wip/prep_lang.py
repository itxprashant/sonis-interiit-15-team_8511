"""Audio preparation for one Part 1 language, per Vaani parquet shard, with the 490 h pipeline's OWN functions:

  1. prepared WAV  = the embedded WAV bytes, unchanged    (as src_pipeline_final.prepare_vaani_parquet)
  2. amplitude     = resample to 16 kHz, peak -> -3 dBFS, gain <= 4x; removed if > 1 % of input samples clip or the
                     peak stays below -25 dBFS                                (as src_pipeline_final.pre_asr.amplify)
  3. active_s      = seconds of active speech on the amplitude output: 25 ms frames, 10 ms hop, frames within 35 dB of
                     the loudest frame                                    (as src_pipeline_final.lid.speech_seconds)

Output per shard: <out>/prepared/audio/<shard>/<row>.wav, <out>/amplitude/<shard>/<row>.wav, and the row table
<out>/prep/<shard>.csv (metadata + transcript + amplitude columns + active_s). A shard whose CSV exists is skipped,
so re-submitting resumes. merge_prep.py assigns the global idx afterwards (shard order, then row: as prepare_vaani).

--verify-bhojpuri N: run the same code on the first N rows of Bhojpuri shard 0 into <out> and compare the amplitude
sha256 and active_s with the 490 h run; any difference stops with an error.
"""
import argparse
import csv
import hashlib
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CODE = '<earlier_run>/vaani_490h'
sys.path.insert(0, CODE)
from src_pipeline_final.pre_asr import read_audio, resample, peak_normalize, write_wav   # noqa: E402
from src_pipeline_final.lid import speech_seconds   # noqa: E402

VAANI = Path('<data>/vaani/audio')
META = ['speakerID', 'gender', 'state', 'district', 'pincode', 'isTranscriptionAvailable', 'transcript',
        'UtteranceSequenceID']
FIELDS = ['source_shard', 'source_row', 'file', 'duration_s'] + META + [
    'prepared_path', 'prepared_sha256', 'amp_status', 'amp_reason', 'peak_in_dbfs', 'peak_out_dbfs', 'gain',
    'clipped_fraction_in', 'amp_path', 'amp_sha256', 'active_s']
TARGET_DBFS, MAX_GAIN, MIN_PEAK_DBFS, MAX_CLIPPED, ACTIVE_DB = -3.0, 4.0, -25.0, 0.01, 35.0


def process_clip(data, prepared, amplified):
    """Steps 1-3 for one clip. Returns the amplitude/active columns."""
    if not data or data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise ValueError('expected embedded WAV')
    if not prepared.exists() or prepared.stat().st_size != len(data):
        tmp = prepared.with_suffix('.wav.tmp')
        tmp.write_bytes(data)
        tmp.replace(prepared)
    row = {'prepared_path': str(prepared), 'prepared_sha256': hashlib.sha256(data).hexdigest(),
           'amp_status': 'error', 'amp_reason': '', 'amp_path': '', 'amp_sha256': '', 'active_s': ''}
    try:
        samples, sr = read_audio(prepared)
        if not len(samples) or not np.isfinite(samples).all():
            raise ValueError('Empty or nonfinite audio')
        samples = resample(samples, sr)
        peak = float(np.max(np.abs(samples)))
        row['peak_in_dbfs'] = 20 * math.log10(max(peak, 1e-10))
        row['clipped_fraction_in'] = float(np.mean(np.abs(samples) >= 0.999))
        output, gain = peak_normalize(samples, TARGET_DBFS, MAX_GAIN)
        post_peak = float(np.max(np.abs(output)))
        row.update(gain=gain, peak_out_dbfs=20 * math.log10(max(post_peak, 1e-10)))
        if row['clipped_fraction_in'] > MAX_CLIPPED:
            row.update(amp_status='removed', amp_reason='excessive_input_clipping')
        elif row['peak_out_dbfs'] < MIN_PEAK_DBFS:
            row.update(amp_status='removed', amp_reason='low_amplitude_after_gain')
        else:
            write_wav(amplified, output)
            row.update(amp_status='kept', amp_path=str(amplified),
                       amp_sha256=hashlib.sha256(amplified.read_bytes()).hexdigest())
            s2, sr2 = read_audio(amplified)
            row['active_s'] = speech_seconds(s2, sr2, ACTIVE_DB)
    except Exception as e:   # same policy as amplify(): an error is recorded, not raised
        row.update(amp_status='error', amp_reason=f'{type(e).__name__}: {e}')
    return row


def do_shard(job):
    shard, out, limit = job
    import pyarrow.parquet as pq
    dest = out / 'prep' / f'{shard.stem}.csv'
    if dest.exists():
        return shard.name, 'skipped', 0, 0.0
    t0 = time.time()
    pdir, adir = out / 'prepared/audio' / shard.stem, out / 'amplitude' / shard.stem
    pdir.mkdir(parents=True, exist_ok=True)
    adir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(shard)
    cols = ['audio', 'duration'] + [c for c in META if c in pf.schema_arrow.names]
    rows, r = [], 0
    for batch in pf.iter_batches(batch_size=64, columns=cols):
        for rec in batch.to_pylist():
            if limit is not None and r >= limit:
                break
            audio = rec['audio']
            name = f'{r:06d}.wav'
            row = {'source_shard': shard.name, 'source_row': r,
                   'file': Path(audio.get('path') or name).name, 'duration_s': rec['duration']}
            row.update({c: rec.get(c, '') for c in META})
            row.update(process_clip(audio.get('bytes'), pdir / name, adir / name))
            rows.append(row)
            r += 1
    tmp = dest.with_suffix('.csv.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dest)
    return shard.name, 'done', len(rows), time.time() - t0


def verify_bhojpuri(out, n):
    import pandas as pd
    shard = sorted((VAANI / 'Bhojpuri').glob('*.parquet'))[0]
    (out / 'prep').mkdir(parents=True, exist_ok=True)
    print(do_shard((shard, out, n)), flush=True)
    mine = pd.read_csv(out / 'prep' / f'{shard.stem}.csv', dtype=str, keep_default_na=False)
    amp = pd.read_csv(f'{CODE}/runs/full_1gpu8/pre_asr/amplitude/preprocess_report.csv', dtype=str,
                      keep_default_na=False, usecols=['idx', 'status', 'out_path', 'out_sha256'])
    amp = amp[amp['out_path'].str.startswith(shard.stem + '/')]
    amp['source_row'] = amp['out_path'].str.extract(r'/(\d+)\.wav$')[0].astype(int).astype(str)
    m = mine.merge(amp, on='source_row', how='left')
    ft = pd.read_csv('<work>/filters/filter_table.csv',
                     dtype={'idx': str}, usecols=['idx', 'active_s'])
    m = m.merge(ft, on='idx', how='left', suffixes=('', '_490h'))
    kept = m['amp_status'].eq('kept')
    sha_ok = (m.loc[kept, 'amp_sha256'] == m.loc[kept, 'out_sha256']).all()
    act = np.abs(m.loc[kept, 'active_s'].astype(float) - m.loc[kept, 'active_s_490h'].astype(float))
    status_ok = (m['amp_status'] == m['status'].fillna('removed')).all()
    print({'rows': len(m), 'kept': int(kept.sum()), 'sha256_identical': bool(sha_ok),
           'active_s_max_abs_diff': float(act.max()), 'status_identical': bool(status_ok)}, flush=True)
    if not (sha_ok and act.max() < 1e-6 and status_ok):
        raise SystemExit('VERIFY FAIL: not identical to the 490 h run')
    print('VERIFY OK', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lang')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n', type=int, default=1)
    p.add_argument('--procs', type=int, default=int(os.environ.get('NCPUS', 4)))
    p.add_argument('--limit', type=int, help='rows per shard (smoke only)')
    p.add_argument('--verify-bhojpuri', type=int)
    a = p.parse_args()
    if a.verify_bhojpuri:
        return verify_bhojpuri(a.out, a.verify_bhojpuri)
    shards = sorted((VAANI / a.lang).glob('*.parquet'))[a.k::a.n]
    (a.out / 'prep').mkdir(parents=True, exist_ok=True)
    print(f'{a.lang}: {len(shards)} shards (part {a.k}/{a.n}), {a.procs} processes', flush=True)
    with Pool(a.procs) as pool:
        for res in pool.imap_unordered(do_shard, [(s, a.out, a.limit) for s in shards]):
            print(res, flush=True)


if __name__ == '__main__':
    main()
