#!/usr/bin/env python3
"""Measure the delivery sets (build.py) and report. Rules fixed before any measurement (28 Nov 2026).

PACE (sets P real speech, T MMS-TTS). Candidates: articulation_rate (ours), speech_rate (pauses kept), and the
naive baseline = syllables / whole clip duration. One setting is tuned on DEV only (added 28 Nov after a one-sentence
dev sanity check showed slowed speech stretches word gaps past 0.15 s): the shortest gap counted as a pause,
from {0.15, 0.25, 0.35, 0.50} s, by mean DEV Spearman of articulation_rate (both languages); then fixed for TEST.
  within-sentence Spearman of measured rate vs true speed (5 versions per sentence), mean over sentences;
  share of sentences ranked perfectly; ratio error = median |log2(measured(s) / measured(1.0)) - log2(s)|
  (0 = exact). 95% CIs: bootstrap over sentences (1,000, seed 0). Primary: articulation_rate on P TEST.
  Norms: articulation rate of unmodified FLEURS speech (orig, dev+test) -> slow < 10th percentile, fast > 90th.
QUESTION (set Q). Measure: final_rise (ours) and an ablation, rise_global = last 200 ms minus the clip's median.
  AUC of each rise r in {+2, +4, +6} against the control r = 0 (same sentence pool), and for the fall r = -3
  (expected < 0.5). Threshold: on DEV, the midpoint that maximises balanced accuracy of r = +4 vs r = 0; applied
  unchanged to TEST, reported as hit rate per r and false-question rate on r = 0 and on the unmodified speech.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import spearmanr

from delivery_core import HOP_S, f0_semitones, final_rise, pace

HERE = Path(__file__).resolve().parent
D = HERE / "data"
B = 1000
PAUSES = [0.15, 0.25, 0.35, 0.50]
out = [__doc__.strip(), ""]


def say(s=""):
    print(s, flush=True)
    out.append(s)


def rise_global(y, sr):
    t, st = f0_semitones(y, sr)
    if len(t) < 10:
        return math.nan
    end = st[t >= t[-1] - 0.20]
    return float(np.median(end)) if len(end) >= 3 else math.nan


def measure(m):
    rec = []
    for r in m.itertuples(index=False):
        y, sr = sf.read(D / r.audio_path, dtype="float64")
        row = r._asdict()
        if r.set in ("P", "T", "orig"):
            for mp in PAUSES:
                p = pace(y, sr, r.text, r.language, min_pause=mp)
                row[f"articulation_rate@{mp}"] = p["articulation_rate"]
                row[f"pauses@{mp}"] = p["pauses"]
            row.update(speech_rate=p["speech_rate"], naive_rate=p["syllables"] / (len(y) / sr), syllables=p["syllables"])
        if r.set in ("Q", "orig"):
            row.update(final_rise=final_rise(y, sr), rise_global=rise_global(y, sr))
        rec.append(row)
    return pd.DataFrame(rec)


def boot(values, seed=0):
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    bs = [np.nanmean(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(np.nanmean(v)), *np.percentile(bs, [2.5, 97.5])


def pace_report(d, label):
    say(f"  {label}: {d.src.nunique()} sentences x {d.variant.nunique()} speeds")
    for col in ("articulation_rate", "speech_rate", "naive_rate"):
        rho, perfect, err = [], [], []
        for _, g in d.groupby("src"):
            g = g.sort_values("truth")
            rho.append(spearmanr(g.truth, g[col]).statistic)
            perfect.append(float(np.all(np.diff(g[col].to_numpy()) > 0)))
            base = g.loc[np.isclose(g.truth, 1.0), col].iloc[0]
            err.append(np.median(np.abs(np.log2(g[col] / base) - np.log2(g.truth))))
        a, b = boot(rho), boot(err)
        say(f"    {col:18} Spearman {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]   perfect order {np.mean(perfect):.2f}   "
            f"ratio error (log2) {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]")


def auc(pos, neg):
    pos, neg = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def auc_ci(d, r, col, seed=0):
    w = d.pivot_table(index="src", columns="truth", values=col)
    w = w[[0, r]].dropna()
    pt = auc(w[r], w[0])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(w), len(w))
        bs.append(auc(w[r].to_numpy()[i], w[0].to_numpy()[i]))
    return pt, *np.percentile(bs, [2.5, 97.5])


m = pd.read_csv(D / "manifest.csv")
cache = HERE / "results/measures.csv"
if cache.exists():
    res = pd.read_csv(cache)
else:
    res = measure(m)
    res.to_csv(cache, index=False)

say("=" * 90)
say("PACE")
dv = res[(res.set == "P") & (res.role == "dev")]
score = {mp: np.mean([spearmanr(g.truth, g[f"articulation_rate@{mp}"]).statistic for _, g in dv.groupby("src")]) for mp in PAUSES}
MP = max(PAUSES, key=lambda mp: (round(score[mp], 4), -mp))
say("  DEV choice of the shortest pause: " + ", ".join(f"{mp:.2f} s -> {score[mp]:.3f}" for mp in PAUSES) + f"  => {MP:.2f} s")
res["articulation_rate"] = res[f"articulation_rate@{MP}"]
for lang in ("Hindi", "Tamil"):
    say(f"{lang}")
    for st, role, label in (("P", "dev", "P real speech, DEV"), ("P", "test", "P real speech, TEST (primary)"),
                            ("T", "test", "T MMS-TTS speaking_rate, TEST")):
        pace_report(res[(res.set == st) & (res.role == role) & (res.language == lang)], label)
    o = res[(res.set == "orig") & (res.language == lang)].articulation_rate
    tt = res[(res.set == "T") & (res.language == lang) & np.isclose(res.truth, 1.0)].articulation_rate
    p10, p50, p90 = np.percentile(o, [10, 50, 90])
    say(f"  norms (unmodified FLEURS, n={len(o)}): articulation rate p10 {p10:.2f} / median {p50:.2f} / p90 {p90:.2f} "
        f"syllables/s  -> slow < {p10:.2f}, fast > {p90:.2f}")
    say(f"  MMS-TTS at its default rate: median {np.median(tt):.2f} syllables/s "
        f"({np.mean(tt < p10):.0%} of sentences slower than the human 10th percentile, {np.mean(tt > p90):.0%} faster than the 90th)")

say("")
say("=" * 90)
say("QUESTION BY PITCH (final rise, semitones)")
for lang in ("Hindi", "Tamil"):
    say(f"{lang}")
    q = res[(res.set == "Q") & (res.language == lang)]
    for col in ("final_rise", "rise_global"):
        dev, test = q[q.role == "dev"], q[q.role == "test"]
        parts = []
        for r in (2, 4, 6, -3):
            a = auc_ci(test, r, col)
            parts.append(f"r={r:+d}: {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]")
        say(f"  {col:12} TEST AUC vs control  " + ";  ".join(parts))
        # threshold on dev: r=+4 vs r=0
        pos, neg = dev[dev.truth == 4][col].dropna(), dev[dev.truth == 0][col].dropna()
        cands = np.unique(np.concatenate([pos, neg]))
        best = max(cands, key=lambda c: 0.5 * ((pos > c).mean() + (neg <= c).mean()))
        hits = {r: float((test[test.truth == r][col] > best).mean()) for r in (0, 2, 4, 6, -3)}
        o = res[(res.set == "orig") & (res.language == lang) & (res.role == "test")][col]
        say(f"  {'':12} threshold from DEV {best:+.2f} st -> TEST 'question' rate: control {hits[0]:.2f}, +2 {hits[2]:.2f}, "
            f"+4 {hits[4]:.2f}, +6 {hits[6]:.2f}, -3 {hits[-3]:.2f}; unmodified statements {float((o > best).mean()):.2f}")
        if col == "final_rise":
            say(f"  {'':12} median final_rise by r (TEST): " + ", ".join(
                f"{r:+d}: {test[test.truth == r][col].median():+.2f}" for r in (-3, 0, 2, 4, 6)) +
                f";  unmodified {o.median():+.2f};  NaN rate {test[col].isna().mean():.2%}")
(HERE / "results/summary.txt").write_text("\n".join(out) + "\n")
