"""Training data for a language's spelling rules + ByT5 corrector: one row per human-transcribed clip of the pool.

data.csv columns (what pipeline.py expects): split (train / validation / test), key (= idx), group (= speakerID, so
the spelling rules only learn spellings used by >= 2 speakers), reference (the raw Vaani transcript; pipeline.py cleans
it), hypothesis (the clip's ASR text from work/<lang>/asr.csv).

Split: by SPEAKER (no speaker in two splits), speakers shuffled with seed 42 and filled to ~64 % / 19 % / 17 % of the
clips, the proportions of the Bhojpuri split. Bhojpuri itself used the official split of Vaani-transcription-part,
which the team does not download for the Part 1 languages (it was re-transcribed after the pinned revision).

    python src/post_asr/byt5_training/make_data.py --language Maithili     # -> runs/maithili/byt5_training/data.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from include import config as C   # noqa: E402

SHARES = {'train': 0.64, 'validation': 0.19}   # the rest is test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--language', required=True, choices=sorted(C.LANGUAGES))
    a = p.parse_args()
    run = C.lang_dir(a.language)
    s = dict(dtype=str, keep_default_na=False)
    d = pd.read_csv(run / 'audio.csv', usecols=['idx', 'file', 'speakerID', 'transcript'], **s)
    # speakerID is 'NA' for 58-74 % of the transcribed clips of these languages, which would make all of them one
    # "speaker". The file name carries the speaker (IISc_VaaniProject_S_<State>_<District>_<speaker>_...): checked
    # one-to-one with speakerID wherever speakerID is set (0 conflicts in Magahi, Maithili, Chhattisgarhi).
    d['speakerID'] = d['file'].str.split('_').str[3:6].str.join('_')
    d = d[d['transcript'].str.strip().ne('')].merge(
        pd.read_csv(run / 'asr.csv', usecols=['idx', 'hypothesis'], **s), on='idx')
    speakers = d['speakerID'].unique()
    np.random.default_rng(42).shuffle(speakers)
    count = d['speakerID'].value_counts()
    split, done = {}, 0
    for spk in speakers:
        share = done / len(d)
        split[spk] = ('train' if share < SHARES['train'] else
                      'validation' if share < SHARES['train'] + SHARES['validation'] else 'test')
        done += count[spk]
    out = run / 'byt5_training'
    out.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame({'split': d['speakerID'].map(split), 'key': d['idx'], 'group': d['speakerID'],
                         'reference': d['transcript'], 'hypothesis': d['hypothesis']})
    data.to_csv(out / 'data.csv', index=False)
    print(data['split'].value_counts().to_dict(), '->', out / 'data.csv')


if __name__ == '__main__':
    main()
