"""Per Part 1 language: clips, hours, human-transcribed clips (and usable ones), speakers, districts. Reads only
non-audio columns of the pinned Vaani parquet."""
import glob, json, re
import pyarrow.parquet as pq
import pandas as pd
V = '<data>/vaani/audio'
UNUSABLE = re.compile(r'\[unintelligible\]|\[inaudible\]|<unknown_segment>', re.I)
print(pq.ParquetFile(sorted(glob.glob(f'{V}/Magahi/*.parquet'))[0]).schema_arrow)
out = {}
for L in ['Bhojpuri', 'Chhattisgarhi', 'Magahi', 'Maithili']:
    files = sorted(glob.glob(f'{V}/{L}/*.parquet'))
    names = pq.ParquetFile(files[0]).schema_arrow.names
    cols = [c for c in names if c != 'audio']
    d = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files])
    tr = d['transcript'].fillna('').astype(str).str.strip()
    has = tr.ne('')
    usable = has & ~tr.map(lambda s: bool(UNUSABLE.search(s)))
    spk = next((c for c in cols if 'speaker' in c.lower()), None)
    dist = next((c for c in cols if 'district' in c.lower()), None)
    out[L] = {'shards': len(files), 'clips': len(d), 'hours': round(d['duration'].astype(float).sum() / 3600, 1),
              'transcribed_clips': int(has.sum()),
              'transcribed_hours': round(d.loc[has, 'duration'].astype(float).sum() / 3600, 1),
              'usable_transcribed_clips': int(usable.sum()),
              'speakers': int(d[spk].nunique()) if spk else None,
              'transcribed_speakers': int(d.loc[has, spk].nunique()) if spk else None,
              'districts': d[dist].value_counts().to_dict() if dist else None}
    print(L, json.dumps({k: v for k, v in out[L].items() if k != 'districts'}), flush=True)
    print('  districts:', out[L]['districts'], flush=True)
json.dump(out, open('inventory.json', 'w'), indent=1, ensure_ascii=False)
