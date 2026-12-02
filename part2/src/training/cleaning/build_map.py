"""Round-4 cleaning, last stage (CPU): the processed-audio lookups and the CER-filtered manifests.

  python -m src.training.cleaning.build_map
Writes, under <work>/training/final/:
  clean/map.parquet          parquet, rg, idx, audio_col, clean_wav, clip_id  (every successfully processed clip) = CLEAN_MAP
  clean/prompt_map.parquet   wav, clean_wav                                    (processed prompt files)        = PROMPT_MAP
  clean/dropped.parquet      clip_id, lang, dataset, duration, reason (cer>0.3 | skipped (Seed-VC only) | not processed)
  manifests/omni_clean.parquet   shared hi/ta/en + Bhojpuri OmniVoice targets minus the dropped clips
  long/manifests/omni_long_clean.parquet   long targets whose every part is processed and not dropped
  clean/manifests/vc_clean.parquet        shared Seed-VC clips + Bhojpuri Seed-VC clips minus the dropped clips
CER filter: hi / ta / en clips with CER > 0.3 on the processed audio are dropped; unscored (NaN) clips are kept.
"""
import argparse
import json

import pandas as pd

from include.seeding import seed_everything
from src.training import settings as S
from src.training.cleaning.union import CLEAN

FINAL = S.system_root('final')


def drop_set(done, union_ids, asr, vc_only):
    """(clips to drop, reason per clip): CER > CER_MAX, plus every clip not processed (Seed-VC-only hi/ta clips are
    never processed, so they leave too)."""
    high = set(asr.clip_id[asr.cer > S.CER_MAX])
    notok = set(done.clip_id[~done.ok]) | (set(union_ids) - set(done.clip_id))
    drop = high | notok
    reason = {c: 'cer>0.3' if c in high else ('skipped (Seed-VC only)' if c in vc_only else 'not processed')
              for c in drop}
    return drop, reason


def keep_long(long, keep_loc):
    """Long targets whose every part location is in keep_loc."""
    return long[[all((f, int(rg), int(i), c) in keep_loc for f, rg, i, c in json.loads(p)) for p in long.parts]]


def main():
    seed_everything(0)
    done = pd.concat([pd.read_parquet(f) for f in sorted((CLEAN / 'done').glob('[0-9]*.parquet'))], ignore_index=True)
    clips = pd.read_parquet(CLEAN / 'clips.parquet')
    ok = done[done.ok].merge(clips[['clip_id', 'parquet', 'rg', 'idx', 'audio_col']], on='clip_id')
    ok[['parquet', 'rg', 'idx', 'audio_col', 'clean_wav', 'clip_id']].to_parquet(CLEAN / 'map.parquet', index=False)
    pr = [pd.read_parquet(f) for f in sorted((CLEAN / 'done').glob('p*.parquet'))]
    if pr:
        pr = pd.concat(pr, ignore_index=True)
        pr[pr.ok][['wav', 'clean_wav']].to_parquet(CLEAN / 'prompt_map.parquet', index=False)
    asr = pd.concat([pd.read_parquet(f) for f in sorted((CLEAN / 'asr').glob('[0-9]*.parquet'))], ignore_index=True)
    vc_only = set(clips[clips.lang.isin(['hi', 'ta']) & (clips.roles == 'vc')].clip_id)
    drop, reason = drop_set(done, clips.clip_id, asr, vc_only)
    dr = clips[clips.clip_id.isin(drop)][['clip_id', 'lang', 'dataset', 'duration']].copy()
    dr['reason'] = dr.clip_id.map(reason)
    dr.to_parquet(CLEAN / 'dropped.parquet', index=False)
    print(dr.reason.value_counts().to_string())

    sh = S.SHARED / 'manifests'
    r1o, bo = pd.read_parquet(sh / 'omni.parquet'), pd.read_parquet(FINAL / 'manifests' / 'omni.parquet')
    om = pd.concat([r1o[~r1o.clip_id.isin(drop)], bo[~bo.clip_id.isin(drop)]], ignore_index=True)
    om.to_parquet(FINAL / 'manifests' / 'omni_clean.parquet', index=False)
    dl = clips[clips.clip_id.isin(drop)]
    keep_loc = set(zip(ok.parquet, ok.rg.astype(int), ok.idx.astype(int), ok.audio_col)) - \
        set(zip(dl.parquet, dl.rg.astype(int), dl.idx.astype(int), dl.audio_col))
    lg = pd.read_parquet(FINAL / 'long' / 'manifests' / 'omni_long.parquet')
    kl = keep_long(lg, keep_loc)
    kl.to_parquet(FINAL / 'long' / 'manifests' / 'omni_long_clean.parquet', index=False)
    (CLEAN / 'manifests').mkdir(exist_ok=True)
    vcs = [d[~d.clip_id.isin(drop)] for d in (pd.read_parquet(sh / 'vc.parquet'),
                                               pd.read_parquet(FINAL / 'manifests' / 'vc_bho.parquet'))]
    pd.concat(vcs, ignore_index=True).to_parquet(CLEAN / 'manifests' / 'vc_clean.parquet', index=False)
    print(f'OmniVoice targets {len(om)}; long {len(kl)} / {len(lg)}; Seed-VC {sum(len(v) for v in vcs)}')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
