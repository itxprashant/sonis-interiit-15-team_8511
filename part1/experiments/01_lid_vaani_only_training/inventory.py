"""District / speaker / hours inventory of the Vaani Hindi and Bhojpuri parquet shards on disk (metadata columns only,
no audio decoded). Output: results/inventory/{shards.csv, districts.csv, summary.json}."""
import collections
import glob
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

V = Path('<data>/vaani/audio')
OUT = Path('results/inventory')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shard_rows = []
    for lang in ('Hindi', 'Bhojpuri'):
        for f in sorted(glob.glob(str(V / lang / '*.parquet'))):
            t = pq.read_table(f, columns=['state', 'district', 'speakerID', 'duration', 'isTranscriptionAvailable']).to_pandas()
            for (state, district), g in t.groupby(['state', 'district']):
                shard_rows.append({'config': lang, 'shard': Path(f).name, 'state': state, 'district': district,
                                   'clips': len(g), 'hours': g['duration'].sum() / 3600,
                                   'speakers': g['speakerID'].nunique(),
                                   'transcribed': int((g['isTranscriptionAvailable'].astype(str).str.lower()
                                                       .isin(['yes', 'true', '1'])).sum())})
            print(lang, Path(f).name, flush=True)
    shards = pd.DataFrame(shard_rows)
    shards.to_csv(OUT / 'shards.csv', index=False)
    dist = (shards.groupby(['config', 'state', 'district'])
            .agg(shards=('shard', 'nunique'), clips=('clips', 'sum'), hours=('hours', 'sum'), speakers=('speakers', 'sum'))
            .reset_index().sort_values(['config', 'hours'], ascending=[True, False]))
    dist.to_csv(OUT / 'districts.csv', index=False)
    summary = {c: {'clips': int(g['clips'].sum()), 'hours': float(g['hours'].sum()), 'districts': int(len(g)),
                   'states': g.groupby('state')['hours'].sum().round(1).sort_values(ascending=False).to_dict()}
               for c, g in dist.groupby('config')}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print(dist.to_string(index=False))


if __name__ == '__main__':
    main()
