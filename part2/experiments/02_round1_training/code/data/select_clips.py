"""Select training clips from the census (CPU, minutes).

  python train/data/select_clips.py [--max_hours_omni 800] [--max_hours_vc 1200] [--seed 0]

Writes TRAIN/manifests/
  omni.parquet   OmniVoice targets: transcribed, 2-15 s, quality-filtered, <= 150 clips per speaker (400 for en)
  vc.parquet     Seed-VC clips: any transcript state, 1.5-15 s, <= 100 clips per speaker (adds untranscribed Vaani,
                 a 5 % LibriTTS-R share)
  dev.parquet    held-out speakers (50 per language), never trained on
  select.txt     clips / hours / speakers per split x dataset x language

Never trained on: the v3 eval speakers (IndicTTS gu/bn artists; their English clips are filtered from
IndicTTS-English by speaker name), every v3 eval and test-enrollee sentence, the IndicTTS hi/ta artists (not in the census
at all), and the dev speakers. Language balance: per-language hours are capped by temperature sampling
(share ~ hours^0.5) on top of --max_hours_*.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import V3, norm_text  # noqa: E402
from experiments.one_speaker_pvc import TEXTS as TEST_ENROLLEE_TEXTS  # noqa: E402
from train.paths import LANGS, TRAIN  # noqa: E402

DEV_SPEAKERS = 50
CAP_OMNI, CAP_OMNI_EN, CAP_VC = 150, 400, 100   # English has few speakers: more clips each
TEMPERATURE = 0.5
EVAL_SPEAKER_TAGS = ("gujarati", "bengali", "hindi", "tamil")  # v3 speakers (gu/bn) + the hi/ta eval native artists
BAD_QUALITY = {"bad", "poor", "reject", "rejected", "unusable"}


def load_census():
    parts = [pd.read_parquet(p) for p in sorted((TRAIN / "census").glob("*.parquet"))]
    if not parts:
        raise SystemExit("no census: run train/data/census.py first")
    return pd.concat(parts, ignore_index=True)


def eval_texts():
    items = json.loads((V3 / "items.json").read_text())
    texts = {norm_text(it["text"]) for it in items} | {norm_text(it.get("enroll_text") or "") for it in items}
    texts |= {norm_text(t) for ts in TEST_ENROLLEE_TEXTS.values() for t in ts}
    return texts - {""}


def quality_ok(df):
    ok = pd.Series(True, index=df.index)
    iv = df.dataset == "indicvoices"
    ok &= ~(iv & df.quality.fillna("").str.lower().isin(BAD_QUALITY))
    ivr = df.dataset == "indicvoices_r"
    ok &= ~(ivr & ((df.snr.fillna(0) < 25) | (df.c50.fillna(0) < 25)
                   | (pd.to_numeric(df.quality, errors="coerce").fillna(1) > 0.1)))
    return ok


def cap_per_speaker(df, cap, rng):
    return df.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).groupby("speaker").head(cap)


def balance(df, max_hours, rng):
    """Temperature-capped hours per language, random clips removed from the largest languages."""
    h = df.groupby("lang").duration.sum() / 3600
    w = h ** TEMPERATURE
    target = (w / w.sum() * min(h.sum(), max_hours * len(h))).clip(upper=h).clip(upper=max_hours)
    keep = []
    for lang, g in df.groupby("lang"):
        g = g.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        keep.append(g[(g.duration.cumsum() / 3600) <= target[lang]])
    return pd.concat(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_hours_omni", type=float, default=800)
    ap.add_argument("--max_hours_vc", type=float, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = TRAIN / "manifests"
    out.mkdir(parents=True, exist_ok=True)

    df = load_census()
    df = df[df.lang.isin(LANGS) & df.duration.notna()]
    spk = df.speaker.str.lower()
    df = df[~((df.dataset == "indictts_english") & spk.str.contains("|".join(EVAL_SPEAKER_TAGS)))]
    banned = eval_texts()
    df = df[~df.text.fillna("").map(norm_text).isin(banned)]
    df = df[quality_ok(df)]

    # dev speakers: 50 per language from multi-speaker sets, held out of everything
    multi = df[df.dataset.isin(["indicvoices", "indicvoices_r", "kathbath", "svarah", "vaani"]) & df.transcribed]
    dev_spk = []
    for lang, g in multi.groupby("lang"):
        counts = g.speaker.value_counts()
        cands = sorted(counts[counts >= 4].index)
        rng.shuffle(cands)
        dev_spk += cands[:DEV_SPEAKERS]
    dev = df[df.speaker.isin(dev_spk) & df.transcribed]
    dev = dev.groupby("speaker").head(6)
    df = df[~df.speaker.isin(dev_spk)]

    omni = df[df.transcribed & df.duration.between(2, 15) & (df.dataset != "libritts_r")]
    omni = pd.concat([cap_per_speaker(omni[omni.lang != "en"], CAP_OMNI, rng),
                      cap_per_speaker(omni[omni.lang == "en"], CAP_OMNI_EN, rng)])
    omni = balance(omni, args.max_hours_omni, rng)

    vc = df[df.duration.between(1.5, 15)]
    libri = vc[vc.dataset == "libritts_r"]
    vc = cap_per_speaker(vc[vc.dataset != "libritts_r"], CAP_VC, rng)
    vc = balance(vc, args.max_hours_vc, rng)
    n_libri = int(0.05 / 0.95 * vc.duration.sum() / max(libri.duration.mean(), 1))
    vc = pd.concat([vc, libri.sample(n=min(n_libri, len(libri)), random_state=args.seed)])

    for name, d in [("omni", omni), ("vc", vc), ("dev", dev)]:
        d.reset_index(drop=True).to_parquet(out / f"{name}.parquet", index=False)
    lines = []
    for name, d in [("omni", omni), ("vc", vc), ("dev", dev)]:
        g = d.groupby(["dataset", "lang"]).agg(clips=("clip_id", "size"), hours=("duration", lambda x: x.sum() / 3600),
                                               speakers=("speaker", "nunique"))
        lines.append(f"== {name}: {len(d)} clips, {d.duration.sum() / 3600:.1f} h, {d.speaker.nunique()} speakers\n"
                     + g.round(1).to_string())
    (out / "select.txt").write_text("\n\n".join(lines) + "\n")
    print("\n\n".join(lines))


if __name__ == "__main__":
    main()
