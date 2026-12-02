"""ASR manifest for EVERY clip of the Vaani Bhojpuri pool (287,492 clips, pinned revision 9e6ed4f9...).

Rows = prepared/metadata.csv of the 490 h run (idx, split, file, source shard/row, prepared raw audio path).
audio_path = the amplitude-processed WAV the existing transcripts were made from (lid_report.csv), so new and existing
transcripts see the same audio; the 36 clips the amplitude step rejected have no such WAV and use the prepared raw
audio (audio_source = prepared_raw). Clips already transcribed by the 490 h run (full_1gpu8/asr) are marked done=1
and are NOT re-transcribed (same model, code and settings); todo.csv holds the rest.
--smoke N: also writes smoke.csv = N/2 already-transcribed + N/2 new clips (identity check of the settings).
"""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd

V = Path('<earlier_run>/vaani_490h')
RUN = V / 'runs/full_1gpu8'
RESERVED = {'hypothesis', 'asr_language', 'asr_status', 'asr_error', 'beam_candidates_json'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', type=int, default=16)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(V / 'prepared/metadata.csv', dtype=str, keep_default_na=False)
    amp = pd.read_csv(RUN / 'lid/lid_report.csv', usecols=['idx', 'audio_path'], dtype=str)
    done = set(pd.read_csv(RUN / 'asr/selected_max_log_probability.csv', usecols=['idx'], dtype=str)['idx'])
    keep = [c for c in meta.columns if c not in RESERVED and c != 'audio_path']
    m = meta[keep + ['audio_path']].rename(columns={'audio_path': 'prepared_audio_path'})
    m = m.merge(amp, on='idx', how='left')
    m['audio_source'] = m['audio_path'].notna().map({True: 'amplitude_processed', False: 'prepared_raw'})
    m['audio_path'] = m['audio_path'].fillna(m['prepared_audio_path'])
    m['done'] = m['idx'].isin(done).astype(int)
    if m.duplicated(['split', 'idx']).any():
        raise ValueError('duplicate split/idx')
    m.to_csv(a.out / 'all_clips.csv', index=False)
    todo = m[m['done'] == 0].drop(columns=['done'])
    todo.to_csv(a.out / 'todo.csv', index=False)
    if a.smoke:
        s = pd.concat([m[m['done'] == 1].head(a.smoke // 2), m[m['done'] == 0].head(a.smoke // 2)]).drop(columns=['done'])
        s.to_csv(a.out / 'smoke.csv', index=False)
    info = {'pool_clips': len(m), 'already_transcribed': int(m['done'].sum()), 'to_transcribe': len(todo),
            'audio_source_counts': m['audio_source'].value_counts().to_dict(),
            'todo_audio_source_counts': todo['audio_source'].value_counts().to_dict(),
            'missing_audio_files': int(sum(not Path(x).is_file() for x in todo['audio_path']))}
    (a.out / 'manifest_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
