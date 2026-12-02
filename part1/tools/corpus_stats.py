"""Corpus statistics of one language: the original Vaani pool against the delivered pipeline manifest.

Both sides use ONE definition, read from the Vaani file name
  IISc_VaaniProject_<batch>_<State>_<District>_<speaker>_<session>_<task>_<utterance ids>
state, district, speaker = (state, district, speaker token) -- the token matches Vaani's speakerID one-to-one where
speakerID is set, and also covers the clips whose speakerID is 'NA' -- and task = GENERIC or <District>-SPECIFIC.
Gender and duration come from the pool's metadata (work/<lang>/audio.csv).

Writes results/<lang>/corpus_stats/:
  overview.csv            utterances, hours, states, districts, speakers, utterances per speaker (mean / median / max),
                          share of the top 10 % of speakers, female share, GENERIC share -- original and kept
  gender.csv, state.csv, district.csv   per group: original and kept utterances and shares, retained %
  speaker_buckets.csv     speakers and utterances by utterances-per-speaker bucket, original and kept
  task_by_district.csv    kept: GENERIC vs SPECIFIC utterances per district

    python -m tools.corpus_stats --language Maithili        (from the repository root)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from include import config as C            # noqa: E402

BUCKETS = [(1, 1, '1'), (2, 5, '2--5'), (6, 10, '6--10'), (11, 50, '11--50'), (51, 10 ** 9, '>50')]


def parse(stem):
    p = stem.split('_')
    if len(p) < 8:
        return ('NA',) * 4
    task = 'GENERIC' if p[7].upper() == 'GENERIC' else 'SPECIFIC'
    return p[3], p[4], p[5], task


def load(language):
    run = C.lang_dir(language)
    a = pd.read_csv(run / 'audio.csv', dtype=str, keep_default_na=False,
                    usecols=['file', 'gender', 'duration_s'])
    a['stem'] = a['file'].map(lambda f: Path(f).stem)
    a[['state', 'district', 'speaker_token', 'task']] = pd.DataFrame(a['stem'].map(parse).tolist(), index=a.index)
    a['speaker'] = a['state'] + '/' + a['district'] + '/' + a['speaker_token']
    a['hours'] = a['duration_s'].astype(float) / 3600
    ids = pd.read_csv(run / 'manifest/pair_id_map.csv', dtype=str)
    kept = set(ids.loc[ids['manifest'] == 'pipeline', 'vaani_pair_id'])
    return a, a[a['stem'].isin(kept)]


def overview(d):
    s = d.groupby('speaker').size().sort_values(ascending=False)
    top = s.head(max(1, len(s) // 10)).sum() / s.sum()
    return {'utterances': len(d), 'hours': round(d['hours'].sum(), 2), 'states': d['state'].nunique(),
            'districts': d.groupby(['state', 'district']).ngroups, 'speakers': len(s),
            'utt_per_speaker_mean': round(s.mean(), 1), 'utt_per_speaker_median': float(s.median()),
            'utt_per_speaker_max': int(s.max()), 'top10pct_speaker_share': round(100 * top, 2),
            'female_share': round(100 * (d['gender'].str.lower() == 'female').mean(), 2),
            'generic_share': round(100 * (d['task'] == 'GENERIC').mean(), 2)}


def retention(orig, kept, keys):
    o = orig.groupby(keys).size().rename('original')
    k = kept.groupby(keys).size().rename('kept')
    t = pd.concat([o, k], axis=1).fillna(0).astype(int).reset_index()
    t['original_share'] = (100 * t['original'] / t['original'].sum()).round(2)
    t['kept_share'] = (100 * t['kept'] / t['kept'].sum()).round(2)
    t['dropped'] = t['original'] - t['kept']
    t['retained_pct'] = (100 * t['kept'] / t['original']).round(2)
    return t.sort_values('original', ascending=False)


def buckets(d):
    s = d.groupby('speaker').size()
    rows = []
    for lo, hi, name in BUCKETS:
        b = s[(s >= lo) & (s <= hi)]
        rows.append({'bucket': name, 'speakers': len(b), 'speaker_share': round(100 * len(b) / len(s), 2),
                     'utterances': int(b.sum()), 'utterance_share': round(100 * b.sum() / s.sum(), 2),
                     'mean_utt_per_speaker': round(b.mean(), 1) if len(b) else 0.0})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    a = p.parse_args()
    orig, kept = load(a.language)
    out = C.RESULTS / a.language.lower() / 'corpus_stats'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'original': overview(orig), 'kept': overview(kept)}).rename_axis('statistic').to_csv(
        out / 'overview.csv')
    retention(orig, kept, ['gender']).to_csv(out / 'gender.csv', index=False)
    retention(orig, kept, ['state']).to_csv(out / 'state.csv', index=False)
    retention(orig, kept, ['state', 'district']).to_csv(out / 'district.csv', index=False)
    pd.concat([buckets(orig).assign(set='original'), buckets(kept).assign(set='kept')]).to_csv(
        out / 'speaker_buckets.csv', index=False)
    t = kept.groupby(['state', 'district', 'task']).size().unstack(fill_value=0).reset_index()
    for c in ('GENERIC', 'SPECIFIC'):
        t[c] = t[c] if c in t else 0
    t['total'] = t['GENERIC'] + t['SPECIFIC']
    t['specific_share'] = (100 * t['SPECIFIC'] / t['total']).round(2)
    t.sort_values('total', ascending=False).to_csv(out / 'task_by_district.csv', index=False)
    print(pd.read_csv(out / 'overview.csv').to_string(index=False))
    print(f'{a.language}: corpus stats -> {out}')


if __name__ == '__main__':
    main()
