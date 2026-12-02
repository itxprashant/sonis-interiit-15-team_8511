#!/usr/bin/env python3
"""Clip-score baseline for version B (letter GOP) on native Kathbath speech, vs the ASR-CER
baseline recomputed from the same greedy decode. No pronunciation labels exist, so:

  M0  data: clips, speakers, durations, possible transcript mismatches (ASR-CER score < 0.5)
  M1  what a correctly read clip scores: distribution by language and gender, spread of
      speaker means, Spearman with clip duration
  M2  sensitivity: P(score(true text) > score(text with errors)), paired within a clip,
      for k=1, k=3 and one error of each contrast type; plus the across-clip AUC
      P(random true clip > random 1-error clip of another clip)
  M3  false alarms on correct speech: share of single-rival GOPs < 0, per contrast type
95% CIs: bootstrap over SPEAKERS (2000 resamples, seed 0). Writes results/summary.txt.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import CONTRAST_TYPES

rng = np.random.default_rng(0)
lines = []


def say(s=""):
    print(s); lines.append(s)


def boot_ci(df, stat, n=2000):
    """Point estimate and speaker-bootstrap CI of stat(df)."""
    spk = df.speaker_id.unique()
    groups = {s: g for s, g in df.groupby("speaker_id")}
    est = stat(df)
    bs = []
    for _ in range(n):
        pick = rng.choice(spk, size=len(spk), replace=True)
        bs.append(stat(pd.concat([groups[s] for s in pick], ignore_index=True)))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"


man = pd.read_csv("data/manifest.csv")
det = pd.read_csv("results/details_kathbath.csv")
sm = pd.read_csv("data/scoring_manifest.csv")[["clip_id", "src", "variant"]]
d = det.merge(sm, on="clip_id").merge(man[["clip_id", "speaker_id", "gender", "duration"]]
                                      .rename(columns={"clip_id": "src"}), on="src")
true = d[d.variant == "k0"].copy()
SC = {"B letters (GOP)": "score", "baseline (ASR-CER)": "bl_score"}

# ------------------------------------------------------------------ M0
say("M0  Data: Kathbath validation split, native read speech (ai4bharat/Kathbath @ 5b9e9284)")
for lang, g in true.groupby("language"):
    say(f"    {lang}: {len(g)} clips, {g.speaker_id.nunique()} speakers, gender {g.gender.value_counts().to_dict()}, "
        f"duration median {g.duration.median():.1f}s [p10 {g.duration.quantile(.1):.1f}, p90 {g.duration.quantile(.9):.1f}], "
        f"checked positions per clip median {g.n_positions.median():.0f}")
    say(f"        possible transcript mismatch (ASR-CER score < 0.5): {(g.bl_score < 0.5).sum()} clips; "
        f"letters not in the MMS vocabulary: {g.dropped_symbols.sum()}")

# ------------------------------------------------------------------ M1
say("\nM1  Scores on correctly read native speech (higher and tighter = better calibrated)")
say(f"    {'method':20s} {'lang':6s} {'mean [95% CI]':24s} {'sd':>5s} {'p5':>6s} {'p50':>6s} {'p95':>6s} "
    f"{'F mean':>7s} {'M mean':>7s} {'sd spk means':>13s} {'rho(dur)':>9s}")
for name, col in SC.items():
    for lang, g in true.groupby("language"):
        q = g[col].quantile([.05, .5, .95]).values
        gm = g.groupby("gender")[col].mean()
        spk_sd = g.groupby("speaker_id")[col].mean().std()
        say(f"    {name:20s} {lang:6s} {boot_ci(g, lambda x: x[col].mean()):24s} {g[col].std():5.3f} "
            f"{q[0]:6.3f} {q[1]:6.3f} {q[2]:6.3f} {gm.get('female', np.nan):7.3f} {gm.get('male', np.nan):7.3f} "
            f"{spk_sd:13.3f} {spearmanr(g[col], g.duration)[0]:9.2f}")

# ------------------------------------------------------------------ M2
say("\nM2  Sensitivity: P(true text scores higher than the same audio with errors in the text)")
say("    paired, within clip (ties = 0.5); speaker-bootstrap 95% CI")
variants = ["k1", "k3"] + [f"t_{t}" for t in CONTRAST_TYPES]
tv = true.set_index("src")
for lang, g in d[d.variant != "k0"].groupby("language"):
    say(f"  {lang}")
    say(f"    {'variant':16s} {'n':>4s}  " + "  ".join(f"{n:28s}" for n in SC) + "  B - baseline")
    for v in variants:
        x = g[g.variant == v]
        if x.empty:
            continue
        cells = []
        for col in SC.values():
            t = x.src.map(tv[col])
            x = x.assign(**{f"win_{col}": (t.values > x[col].values) + 0.5 * (t.values == x[col].values)})
        for col in SC.values():
            cells.append(boot_ci(x, lambda z, c=col: z[f"win_{c}"].mean()))
        diff = boot_ci(x, lambda z: z.win_score.mean() - z.win_bl_score.mean())
        say(f"    {v:16s} {len(x):4d}  " + "  ".join(f"{c:28s}" for c in cells) + f"  {diff}")

say("\n    Across clips (the realistic case: no paired clean version to compare with)")
say("    AUC = P(score of a random correctly read clip > score of a random clip read against a text with errors)")
for lang in ["Hindi", "Tamil"]:
    for v in ["k1", "k3"]:
        cells = []
        for col in SC.values():
            a = true[true.language == lang][col].values
            b = d[(d.language == lang) & (d.variant == v)][col].values
            auc = ((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())
            cells.append(f"{auc:.3f}")
        say(f"    {lang:6s} {v}: " + "   ".join(f"{n} {c}" for n, c in zip(SC, cells)))

# ------------------------------------------------------------------ M3
say("\nM3  False alarms on correct speech: share of sounds whose GOP against one rival is < 0")
say("    (the speaker read the text, so every negative GOP is a false alarm); speaker-bootstrap 95% CI")
for lang, g in true.groupby("language"):
    say(f"  {lang}")
    for typ in CONTRAST_TYPES + ["all"]:
        if typ == "all":
            n_col = g[[f"n_{t}" for t in CONTRAST_TYPES]].sum(axis=1)
            neg_col = g[[f"neg_{t}" for t in CONTRAST_TYPES]].sum(axis=1)
            x = g.assign(n_all=n_col, neg_all=neg_col)
        else:
            x = g
        if x[f"n_{typ}"].sum() == 0:
            continue
        say(f"    {typ:11s} checks {int(x[f'n_{typ}'].sum()):7d}   false-alarm rate "
            f"{boot_ci(x, lambda z, t=typ: z[f'neg_{t}'].sum() / z[f'n_{t}'].sum())}")

open("results/summary.txt", "w").write("\n".join(lines) + "\n")
