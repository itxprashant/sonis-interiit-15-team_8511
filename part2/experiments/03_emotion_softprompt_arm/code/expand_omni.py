"""Larger OmniVoice target set for the emotion arm a_emo (CPU, minutes): the round-1 selection plus more clips.

  P2C_TRAIN=<new root> python train/data/expand_omni.py [--cap 600] [--max_hours 1200] [--dry] [--limit_speakers N]

Reads the round-1 root (train.paths.BASE_TRAIN), writes the new root (P2C_TRAIN, e.g. cache/train_emo).
Start: BASE/manifests/omni.parquet minus Rasa (Rasa's voices are the emotion donors now, never targets).
Added: more hi/ta clips from IndicVoices / IndicVoices-R / Kathbath with select_clips.py's filters (transcribed,
2-15 s, quality filter, eval texts banned, dev speakers held out). Vaani is not added: its crowd transcripts would
need the retranscribe check first. Per speaker at most --cap clips in total (round-1 clips included); per language
at most --max_hours in total. English unchanged.
Writes TRAIN/manifests/{omni.parquet, omni_new.parquet (the added clips: they need Higgs tokens), expand.txt} and
links TRAIN/census and TRAIN/wav to the round-1 folders (decoded clips are shared, never duplicated).
--dry: print the hours only.  --limit_speakers N: smoke subset (N hi/ta speakers + N // 4 English speakers).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import norm_text  # noqa: E402
from train.data.select_clips import eval_texts, quality_ok  # noqa: E402
from train.paths import BASE_TRAIN, TRAIN  # noqa: E402

ADD_FROM = ["indicvoices", "indicvoices_r", "kathbath"]


def table(d):
    return d.groupby(["dataset", "lang"]).agg(clips=("clip_id", "size"), hours=("duration", lambda x: x.sum() / 3600),
                                              speakers=("speaker", "nunique")).round(1).to_string()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=600)
    ap.add_argument("--max_hours", type=float, default=1200)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--limit_speakers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert TRAIN != BASE_TRAIN, "set P2C_TRAIN to a new root (e.g. cache/train_emo); round 1 is never overwritten"
    rng = np.random.default_rng(args.seed)

    old = pd.read_parquet(BASE_TRAIN / "manifests" / "omni.parquet")
    old = old[old.dataset != "rasa"]
    dev = set(pd.read_parquet(BASE_TRAIN / "manifests" / "dev.parquet").speaker)
    census = pd.concat([pd.read_parquet(BASE_TRAIN / "census" / f"{d}.parquet") for d in ADD_FROM], ignore_index=True)
    c = census[census.lang.isin(["hi", "ta"]) & census.transcribed & census.duration.between(2, 15)
               & ~census.speaker.isin(dev) & ~census.clip_id.isin(set(old.clip_id))]
    c = c[quality_ok(c)]
    banned = eval_texts()
    c = c[~c.text.fillna("").map(norm_text).isin(banned)]

    if args.limit_speakers:
        hi_ta = sorted(set(old[old.lang != "en"].speaker))
        en = sorted(set(old[old.lang == "en"].speaker))
        keep = set(rng.choice(hi_ta, args.limit_speakers, replace=False)) | \
            set(rng.choice(en, max(1, args.limit_speakers // 4), replace=False))
        old, c = old[old.speaker.isin(keep)], c[c.speaker.isin(keep)]

    have = old.groupby("speaker").size()
    c = c.sample(frac=1.0, random_state=args.seed)
    c = c[c.groupby("speaker").cumcount() < (args.cap - c.speaker.map(have).fillna(0))]
    add = []
    for lang, g in c.groupby("lang"):
        room = args.max_hours * 3600 - old[old.lang == lang].duration.sum()
        add.append(g[g.duration.cumsum() <= max(room, 0)])
    add = pd.concat(add) if add else c.iloc[:0]
    new = pd.concat([old, add[old.columns.intersection(add.columns)]], ignore_index=True)

    msg = (f"round 1 (minus Rasa): {len(old)} clips, {old.duration.sum() / 3600:.1f} h\n"
           f"added: {len(add)} clips, {add.duration.sum() / 3600:.1f} h (cap {args.cap}/speaker, "
           f"<= {args.max_hours:.0f} h per language)\n"
           f"total: {len(new)} clips, {new.duration.sum() / 3600:.1f} h, {new.speaker.nunique()} speakers\n"
           + table(new) + "\n\nper language (h): " + str((new.groupby("lang").duration.sum() / 3600).round(1).to_dict()))
    print(msg)
    if args.dry:
        return
    (TRAIN / "manifests").mkdir(parents=True, exist_ok=True)
    for name in ("census", "wav"):
        link = TRAIN / name
        if not link.exists():
            os.symlink(BASE_TRAIN / name, link)
    new.to_parquet(TRAIN / "manifests" / "omni.parquet", index=False)
    add.to_parquet(TRAIN / "manifests" / "omni_new.parquet", index=False)
    (TRAIN / "manifests" / "expand.txt").write_text(msg + "\n")


if __name__ == "__main__":
    main()
