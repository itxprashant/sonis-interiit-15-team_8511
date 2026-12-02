#!/usr/bin/env python3
"""Analysis fixed before scoring. Audio with 0 / 1 / 3 spoken PS-contrast errors, all scored against
the TRUE text, so only listening separates them.
  PRIMARY: one-error AUC (correct audio vs audio with 1 error, across sentences), S - IC, per language.
  Secondary: three errors; paired win rate (same sentence: correct audio scored above erroneous audio);
             IC_w10 - IC (our aggregation on IndicConformer); S - S_mean (our aggregation on our models);
             S - IC_w10 (our models vs IndicConformer with the same recipe).
95% CI: bootstrap over sentences, 1,000 resamples, seed 0. Writes results/summary.txt.
Caveat: the audio is MMS-TTS, the same model family as the Tamil letter scorer (MMS-1b-all).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
lines = []
SC = ["S", "S_mean", "IC", "IC_w10"]
PAIRS = [("S", "IC"), ("IC_w10", "IC"), ("S", "S_mean"), ("S", "IC_w10")]


def say(s=""):
    print(s); lines.append(s)


def auc(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def measures(w):
    """w: rows = sentence, columns (scorer, audio_variant)."""
    out = {}
    for c in SC:
        for k in ("k1", "k3"):
            out[(c, f"AUC {k}")] = auc(w[(c, "k0")], w[(c, k)])
            out[(c, f"paired {k}")] = float((w[(c, "k0")] > w[(c, k)]).mean() + 0.5 * (w[(c, "k0")] == w[(c, k)]).mean())
    return out


man = pd.read_csv("data/manifest.csv", dtype=str, keep_default_na=False)
d = man.merge(pd.read_csv("results/scores.csv"), on="clip_id")
assert len(d) == len(man) and d[SC].notna().all().all(), (len(d), len(man), d[SC].isna().sum().to_dict())

say("MISPRONOUNCED AUDIO, FIXED CORRECT TEXT: WHO HEARS THE ERROR?")
say("=" * 64)
say("MMS-TTS speaks each FLEURS test sentence correctly, with 1 and with 3 PS-contrast errors (same voice).")
say("Every audio is scored against the correct text. S = our system (Hindi phonemes / Tamil letters, worst-10%),")
say("S_mean = same with a plain mean, IC = IndicConformer baseline (mean), IC_w10 = IndicConformer + our worst-10%.")
for lang in ("Hindi", "Tamil"):
    w = d[d.language == lang].pivot_table(index="src", columns="audio_variant", values=SC)
    m = measures(w)
    boot = {p: {k: [] for k in ("AUC k1", "AUC k3", "paired k1")} for p in PAIRS}
    for _ in range(1000):
        b = w.iloc[rng.integers(0, len(w), len(w))]
        mb = measures(b)
        for a, c in PAIRS:
            for k in boot[(a, c)]:
                boot[(a, c)][k].append(mb[(a, k)] - mb[(c, k)])
    say(f"\n{lang}: {len(w)} sentences")
    say(f"   {'':10}" + "".join(f"{c:>9}" for c in SC))
    for k in ("AUC k1", "AUC k3", "paired k1", "paired k3"):
        say(f"   {k:10}" + "".join(f"{m[(c, k)]:9.3f}" for c in SC) + ("   <- PRIMARY" if k == "AUC k1" else ""))
    for a, c in PAIRS:
        parts = []
        for k in ("AUC k1", "AUC k3", "paired k1"):
            lo, hi = np.percentile(boot[(a, c)][k], [2.5, 97.5])
            parts.append(f"{k} {m[(a, k)] - m[(c, k)]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        say(f"   {a + ' - ' + c:14} " + ";  ".join(parts))
open("results/summary.txt", "w").write("\n".join(lines) + "\n")
