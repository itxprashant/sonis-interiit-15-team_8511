"""Bhojpuri training manifests from a Part 1 manifest, in the census schema (CPU, minutes).

  python -m src.training.data.bho_manifest --system final                  [--verify 200]
  python -m src.training.data.bho_manifest --system voice_gain_baseline

THE switch between the two systems' Bhojpuri data (P2_PART1_MANIFESTS):
  final                pipeline_manifest_full.csv      transcript = romanized (English words in Latin),
                                                       transcript_before_romanization = all Devanagari -> text, text_alt
  voice_gain_baseline  baseline_pipeline_manifest.csv  the PS 7-step recipe; one transcript -> text (text_alt empty)
Every pair is joined on its audio_sha256 to the Vaani index (src.training.data.vaani_index: parquet, row group, row,
duration, speakerID, gender, file name), so its audio is read from the pinned Vaani parquet. Checks (any failure
stops): every pair joins; --verify N random rows re-hash the parquet bytes (0 = all). A hash present in several Vaani
rows (the same file under two identifiers) is taken from its first row (file order, then row order).

Speaker = "<State>_<District>_<token>" from the Vaani file name (Vaani's speakerID is empty for most rows; checked one
to one with speakerID where present). Dev speakers: 50 speakers (>= 4 clips) drawn with seed 0 from the BASELINE
manifest's speakers, so they are the same for both systems; every clip of theirs is removed from both training sets.
dev.parquet keeps <= 6 clips per speaker; dev_all.parquet keeps all of them.
Filters: OmniVoice 2-15 s, <= 150 clips / speaker; Seed-VC 1.5-15 s, <= 100 clips / speaker.
Outputs under <work>/training/<system>/: census/bho.parquet, manifests/{omni,vc_bho,dev,dev_all}.parquet, select.txt,
dev_speakers.txt.
"""
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.common import row_group_column

NA = {'', 'NA', 'NAN', 'NONE'}


def speaker_of(files):
    """Vaani file name IISc_VaaniProject_<x>_<State>_<District>_<token>_... -> '<State>_<District>_<token>'."""
    tok = files.str.split('_')
    assert (tok.str[0] == 'IISc').all() and (tok.str[1] == 'VaaniProject').all(), 'unexpected Vaani file names'
    return tok.str[3] + '_' + tok.str[4] + '_' + tok.str[5]


def load_index(index):
    """The Vaani index with one row per hash (the first) and the derived speaker key."""
    ix = index.sort_values(['parquet', 'source_row']).drop_duplicates('audio_sha256').copy()
    ix['spk_derived'] = speaker_of(ix.file)
    return ix


def check_speakers(ix):
    """The file-name speaker key must be one-to-one with Vaani's speakerID where that is present."""
    has = ~ix.speakerID.fillna('').astype(str).str.strip().str.upper().isin(NA)
    pairs = ix[has][['spk_derived', 'speakerID']].drop_duplicates()
    return len(pairs) == pairs.spk_derived.nunique() == pairs.speakerID.nunique()


def joined(manifest, ix):
    """Part 1 manifest rows joined to their Vaani rows on audio_sha256 (exits if any row has no Vaani row)."""
    j = manifest.merge(ix, on='audio_sha256', how='left', validate='one_to_one', suffixes=('_manifest', ''))
    miss = int(j.parquet.isna().sum())
    if miss:
        sys.exit(f'FAIL: {miss} manifest pairs have no Vaani row with their audio_sha256')
    return j


def pick_dev(base_joined, n=S.DEV_SPEAKERS, seed=0):
    counts = base_joined.spk_derived.value_counts()
    cands = sorted(counts[counts >= 4].index)
    np.random.default_rng(seed).shuffle(cands)
    return set(cands[:n])


def to_census(j, system):
    """Joined rows -> the census schema (clip_id vaani|bho|<shard>|<rg>|<idx>)."""
    if system == 'final':
        text, alt = j.transcript, j.transcript_before_romanization
        alt = alt.where(alt != text, '')               # alt only where romanization changed the transcript
    else:
        text, alt = j.transcript, pd.Series('', index=j.index)
    shard = j.parquet.str.split('/').str[-1].str.replace('.parquet', '', regex=False)
    df = pd.DataFrame({
        'clip_id': [f'vaani|bho|{s}|{g}|{i}' for s, g, i in zip(shard, j.rg, j.idx)],
        'dataset': 'vaani', 'lang': 'bho', 'parquet': j.parquet.values, 'rg': j.rg.astype(int).values,
        'idx': j.idx.astype(int).values, 'audio_col': 'audio', 'speaker': ('vaani_bho:' + j.spk_derived).values,
        'vaani_speaker_id': j.speakerID.values, 'gender': j.gender.astype(str).str.lower().values,
        'duration': j.duration.astype(float).values, 'text': text.values, 'text_alt': alt.values,
        'transcribed': True, 'snr': np.nan, 'c50': np.nan, 'quality': np.nan,
        'pair_id': j.pair_id.values, 'audio_sha256': j.audio_sha256.values, 'source_manifest': system})
    df = df[df.text.str.strip() != ''].reset_index(drop=True)
    assert df.clip_id.is_unique, 'two pairs point at the same Vaani row'
    return df


def split(df, dev_spk, rng):
    """(omni, vc_bho, dev, dev_all) with the round-1 caps."""
    spk = df.speaker.str.replace('vaani_bho:', '', regex=False)
    is_dev = spk.isin(dev_spk)
    dev_all = df[is_dev]
    dev = dev_all.groupby('speaker').head(S.DEV_PER_SPEAKER)
    rest = df[~is_dev]

    def cap(d, n):
        return d.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).groupby('speaker').head(n)

    omni = cap(rest[rest.duration.between(*S.OMNI_DUR)], S.CAP_OMNI)
    vc = cap(rest[rest.duration.between(*S.VC_DUR)], S.CAP_VC)
    return omni, vc, dev, dev_all


def read_manifest(name):
    return pd.read_csv(S.PART1_MANIFESTS / name, dtype=str, keep_default_na=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_system_argument(ap)
    ap.add_argument('--verify', type=int, default=S.BHO_VERIFY, help='re-hash this many random rows (0 = all)')
    ap.add_argument('--seed', type=int, default=S.BHO_SEED)
    a = ap.parse_args()
    seed_everything(a.seed)
    rng = np.random.default_rng(a.seed)
    root = S.system_root(a.system)
    ix = load_index(pd.read_parquet(S.SHARED / 'vaani_bho_index.parquet'))
    if not check_speakers(ix):
        sys.exit('FAIL: file-name speaker key is not one-to-one with Vaani speakerID')
    base = joined(read_manifest(S.PART1_SOURCE['voice_gain_baseline']), ix)
    dev_spk = pick_dev(base)
    j = base if a.system == 'voice_gain_baseline' else joined(read_manifest(S.PART1_SOURCE[a.system]), ix)
    df = to_census(j, a.system)

    chk = df if a.verify == 0 else df.sample(n=min(a.verify, len(df)), random_state=a.seed)
    bad = 0
    for (p, g), grp in chk.groupby(['parquet', 'rg']):
        col = row_group_column(p, g, 'audio')
        bad += sum(hashlib.sha256(col[int(r.idx)].as_py()['bytes']).hexdigest() != r.audio_sha256
                   for r in grp.itertuples())
    print(f'verify: {len(chk)} rows re-hashed from the Vaani parquet, {bad} mismatches', flush=True)
    if bad:
        sys.exit('FAIL: (parquet, rg, idx) does not point at the manifest audio')

    omni, vc, dev, dev_all = split(df, dev_spk, rng)
    (root / 'census').mkdir(parents=True, exist_ok=True)
    (root / 'manifests').mkdir(parents=True, exist_ok=True)
    df.to_parquet(root / 'census' / 'bho.parquet', index=False)
    lines = [f'{S.PART1_SOURCE[a.system]}: {len(df)} clips, {df.duration.sum() / 3600:.2f} h, '
             f'{df.speaker.nunique()} speakers; text_alt present for {(df.text_alt != "").sum()} clips',
             f'dev speakers (baseline manifest, seed 0): {len(dev_spk)}; in this source: {dev_all.speaker.nunique()}']
    for name, d in [('omni', omni), ('vc_bho', vc), ('dev', dev), ('dev_all', dev_all)]:
        d = d.sort_values('clip_id').reset_index(drop=True)
        d.to_parquet(root / 'manifests' / f'{name}.parquet', index=False)
        lines.append(f'{name}: {len(d)} clips, {d.duration.sum() / 3600:.2f} h, {d.speaker.nunique()} speakers')
    (root / 'dev_speakers.txt').write_text('\n'.join(sorted(dev_spk)) + '\n')
    (root / 'manifests' / 'select.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
