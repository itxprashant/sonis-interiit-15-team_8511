#!/usr/bin/env python3
"""Second analysis, written 28 Nov 2026 AFTER evaluate.py results were seen (labelled post-hoc in the report).

1. PACE, silence robustness. evaluate.py padded every speed of a sentence the same way, so its within-sentence
   ranking could not show the effect of silence. Here: the same speech with and without padding, i.e. the
   unmodified FLEURS clip (orig) vs its 1.00x version (P, s = 1.00: Praat pass + 0.2-1.0 s lead / trail silence and
   one 0.3-0.8 s inserted pause). A rate that measures the speaker should not move:
   error = |log2(rate(padded) / rate(orig))|, and the share of clips whose slow / normal / fast label changes.
   TEST split; the label cut-offs are the FLEURS percentiles from evaluate.py (dev + test orig).
2. QUESTION, choice of the rise definition on DEV. Candidates (st = semitones re the clip's median F0):
     A  median(last E s) - median(the 0.5 s before)             E = 0.2   (evaluate.py's final_rise)
     B  median(last E s) - 10th percentile(the W s before)       E in {0.1, 0.2, 0.3}, W in {0.5, 1.0}
     C  slope (st / s) of a line fitted to the last 0.3 s of voiced speech
     G  median(last 0.2 s) - 0  (relative to the whole clip's median; evaluate.py's rise_global)
   Chosen by DEV AUC of r = +4 vs control, both languages pooled; threshold for that measure on DEV
   (balanced accuracy, r = +4 vs control); TEST reported once: AUC per r and decision rates.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from delivery_core import f0_semitones

HERE = Path(__file__).resolve().parent
B = 1000


def boot(values, seed=0):                       # as in evaluate.py
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    bs = [np.nanmean(v[rng.integers(0, len(v), len(v))]) for _ in range(B)]
    return float(np.nanmean(v)), *np.percentile(bs, [2.5, 97.5])


def auc(pos, neg):
    pos, neg = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())


def auc_ci(d, r, col, seed=0):                  # as in evaluate.py
    w = d.pivot_table(index="src", columns="truth", values=col)
    w = w[[0, r]].dropna()
    pt = auc(w[r], w[0])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(w), len(w))
        bs.append(auc(w[r].to_numpy()[i], w[0].to_numpy()[i]))
    return pt, *np.percentile(bs, [2.5, 97.5])
D = HERE / "data"
out = [__doc__.strip(), ""]


def say(s=""):
    print(s, flush=True)
    out.append(s)


res = pd.read_csv(HERE / "results/measures.csv")
from scipy.stats import spearmanr  # noqa: E402
PAUSES = [0.15, 0.25, 0.35, 0.50]
dv = res[(res.set == "P") & (res.role == "dev")]
_sc = {mp: np.mean([spearmanr(g.truth, g[f"articulation_rate@{mp}"]).statistic for _, g in dv.groupby("src")]) for mp in PAUSES}
MP = max(PAUSES, key=lambda mp: (round(_sc[mp], 4), -mp))   # the DEV choice, exactly as evaluate.py
col = f"articulation_rate@{MP}"
say("=" * 90)
say("1. PACE: same speech with vs without silence padding (TEST)")
for lang in ("Hindi", "Tamil"):
    o = res[(res.set == "orig") & (res.language == lang)]
    p10, p90 = np.percentile(o[col], [10, 90])
    lab = lambda v: np.where(v < p10, "slow", np.where(v > p90, "fast", "normal"))
    p10n, p90n = np.percentile(o["naive_rate"], [10, 90])
    labn = lambda v: np.where(v < p10n, "slow", np.where(v > p90n, "fast", "normal"))
    a = o[o.role == "test"].set_index("src")
    b = res[(res.set == "P") & (res.role == "test") & (res.language == lang) & np.isclose(res.truth, 1.0)].set_index("src")
    b = b.loc[a.index]
    for c, lf in ((col, lab), ("speech_rate", None), ("naive_rate", labn)):
        e = np.abs(np.log2(b[c].to_numpy() / a[c].to_numpy()))
        m = boot(e)
        flip = f"   label changes {np.mean(lf(b[c].to_numpy()) != lf(a[c].to_numpy())):.2f}" if lf else ""
        say(f"  {lang:6} {c.split('@')[0]:18} |log2 ratio| {m[0]:.3f} [{m[1]:.3f}, {m[2]:.3f}]  "
            f"(median rate change {np.median(b[c].to_numpy() / a[c].to_numpy()) - 1:+.1%}){flip}")

say("")
say("=" * 90)
say("2. QUESTION: rise definition chosen on DEV")
cache = HERE / "results/f0_Q.npz"
q = res[res.set.isin(["Q", "orig"])].reset_index(drop=True)
if cache.exists():
    z = np.load(cache, allow_pickle=True)
    F0 = dict(zip(z["keys"], z["vals"]))
else:
    F0 = {}
    for p in q.audio_path:
        y, sr = sf.read(D / p, dtype="float64")
        F0[p] = np.stack(f0_semitones(y, sr))
    vals = np.empty(len(F0), dtype=object)
    vals[:] = list(F0.values())
    np.savez(cache, keys=np.array(list(F0)), vals=vals)


def win(t, st, a, b):
    T = t[-1]
    return st[(t >= T - b) & (t < T - a)] if a > 0 else st[t >= T - b]


def measures(tst):
    t, st = tst
    r = {}
    if len(t) < 10:
        return r
    end = {E: win(t, st, 0, E) for E in (0.1, 0.2, 0.3)}
    if len(end[0.2]) >= 3:
        pre = win(t, st, 0.2, 0.7)
        if len(pre) >= 3:
            r["A"] = np.median(end[0.2]) - np.median(pre)
        r["G"] = np.median(end[0.2])
    for E in (0.1, 0.2, 0.3):
        for W in (0.5, 1.0):
            pre = win(t, st, E, E + W)
            if len(end[E]) >= 3 and len(pre) >= 3:
                r[f"B{E}/{W}"] = np.median(end[E]) - np.percentile(pre, 10)
    last = t >= t[-1] - 0.3
    if last.sum() >= 5:
        r["C"] = np.polyfit(t[last], st[last], 1)[0]
    return r


q = pd.concat([q, pd.DataFrame([measures(F0[p]) for p in q.audio_path])], axis=1)
cands = [c for c in q.columns if c in ("A", "G", "C") or c.startswith("B")]
dev = q[(q.set == "Q") & (q.role == "dev")]
devauc = {}
for c in cands:
    devauc[c] = np.mean([auc_ci(dev[dev.language == l], 4, c)[0] for l in ("Hindi", "Tamil")])
say("  DEV AUC (+4 vs control, mean of languages): " + ", ".join(f"{c} {v:.3f}" for c, v in sorted(devauc.items(), key=lambda x: -x[1])))
best = max(devauc, key=devauc.get)
say(f"  => chosen: {best}")
rows = []
for lang in ("Hindi", "Tamil"):
    d = q[(q.set == "Q") & (q.language == lang)]
    dv, te = d[d.role == "dev"], d[d.role == "test"]
    pos, neg = dv[dv.truth == 4][best].dropna(), dv[dv.truth == 0][best].dropna()
    cs = np.unique(np.concatenate([pos, neg]))
    thr = max(cs, key=lambda c: 0.5 * ((pos > c).mean() + (neg <= c).mean()))
    for c in (best, "A"):
        parts = [f"r={r:+d}: " + "{:.3f} [{:.3f}, {:.3f}]".format(*auc_ci(te, r, c)) for r in (2, 4, 6, -3)]
        say(f"  {lang:6} {c:8} TEST AUC vs control  " + ";  ".join(parts))
    o = q[(q.set == "orig") & (q.language == lang) & (q.role == "test")][best]
    hits = {r: float((te[te.truth == r][best] > thr).mean()) for r in (0, 2, 4, 6, -3)}
    say(f"  {lang:6} {best:8} threshold from DEV {thr:+.3f} -> TEST 'question' rate: control {hits[0]:.2f}, +2 {hits[2]:.2f}, "
        f"+4 {hits[4]:.2f}, +6 {hits[6]:.2f}, -3 {hits[-3]:.2f}; unmodified statements {float((o > thr).mean()):.2f}; "
        f"no value {te[best].isna().mean():.1%}")
    rows.append(dict(language=lang, measure=best, threshold=thr))
pd.DataFrame(rows).to_csv(HERE / "results/question_threshold.csv", index=False)
(HERE / "results/summary2.txt").write_text("\n".join(out) + "\n")
