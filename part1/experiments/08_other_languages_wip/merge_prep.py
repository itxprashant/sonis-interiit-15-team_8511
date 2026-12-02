"""Merge prep/<shard>.csv of one language into <lang>/clips.csv with a global idx (shard order, then row: the same
numbering as prepare_vaani_parquet), and write the ASR manifest <lang>/asr_manifest.csv (idx, split, file,
audio_path = amplitude WAV if kept, else the prepared WAV -- as for Bhojpuri)."""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
VAANI = Path('<data>/vaani/audio')


def main(lang):
    out = HERE / lang
    shards = sorted((VAANI / lang).glob('*.parquet'))
    missing = [s.name for s in shards if not (out / 'prep' / f'{s.stem}.csv').exists()]
    if missing:
        raise SystemExit(f'{len(missing)} shards not prepared yet, e.g. {missing[:3]}')
    d = pd.concat([pd.read_csv(out / 'prep' / f'{s.stem}.csv', dtype=str, keep_default_na=False) for s in shards],
                  ignore_index=True)
    d.insert(0, 'idx', range(len(d)))
    if (d['amp_status'] == 'error').any():
        raise SystemExit(f'{int((d.amp_status == "error").sum())} amplitude errors: '
                         f'{d.loc[d.amp_status == "error", "amp_reason"].head(3).tolist()}')
    d.to_csv(out / 'clips.csv', index=False)
    kept = d['amp_status'].eq('kept')
    m = pd.DataFrame({'idx': d['idx'], 'split': 'train', 'file': d['file'],
                      'audio_path': d['amp_path'].where(kept, d['prepared_path'])})
    m.to_csv(out / 'asr_manifest.csv', index=False)
    dur = d['duration_s'].astype(float)
    act = pd.to_numeric(d['active_s'], errors='coerce')
    s = {'clips': len(d), 'hours': round(dur.sum() / 3600, 2),
         'amp_status': d['amp_status'].value_counts().to_dict(),
         'amp_reasons': d.loc[~kept, 'amp_reason'].value_counts().to_dict(),
         'passes_2s_gate_among_kept': int((act > 2.0).sum()),
         'over_30s': int((dur > 30).sum()),
         'transcribed_clips': int(d['transcript'].str.strip().ne('').sum())}
    json.dump(s, open(out / 'prep_summary.json', 'w'), indent=1)
    print(lang, json.dumps(s), flush=True)


if __name__ == '__main__':
    for lang in sys.argv[1:]:
        main(lang)
