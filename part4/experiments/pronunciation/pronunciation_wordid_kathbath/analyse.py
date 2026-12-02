#!/usr/bin/env python3
"""Analysis fixed before scoring. Writes results/summary.txt.

Primary: accuracy on the primary set (real-word partners, <= 20 items per word pair), 'unclear'
counts as wrong (as in Part 4). Phoneme (P) vs letters (L): difference with a 95% CI from a
bootstrap over speakers (2000 resamples), and an exact McNemar test on the items where they disagree.
Secondary: by contrast type; by direction (spoken word is the marked form - longer vowel, nasal,
aspirate, geminate - or the plain one); per speaker; the uncapped real-word set; all partners
(including non-words); the ASR baseline (greedy MMS transcript).
Exploratory (labelled as such): P + L margins combined after scaling each by its spread.
"""
from math import comb

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
lines = []


def say(s=""):
    print(s); lines.append(s)


items = pd.read_csv("data/items.csv")
P = pd.read_csv("results/decisions_phoneme.csv").set_index("item")
L = pd.read_csv("results/decisions_letters.csv").set_index("item")
d = items.join(P.margin.rename("mP")).join(L[["margin", "asr"]].rename(columns={"margin": "mL"}))
missing = d.mP.isna() | d.mL.isna()
d = d[~missing]
d["P"], d["L"] = d.mP > 0, d.mL > 0
d["A"] = d.asr == "correct"
d["E"] = (d.mP / d.mP.abs().median() + d.mL / d.mL.abs().median()) > 0        # exploratory
d["marked"] = d.partner.str.len() < d.spoken.str.len()                          # spoken has the extra mark


def acc(x):
    return float(x.mean())


def boot_diff(g, a="P", b="L", n=2000):
    spk = g.speaker.unique()
    by = {s: g[g.speaker == s] for s in spk}
    out = []
    for _ in range(n):
        s = rng.choice(spk, len(spk))
        x = pd.concat([by[k] for k in s])
        out.append(x[a].mean() - x[b].mean())
    return np.percentile(out, [2.5, 97.5])


def mcnemar(x, y):
    b, c = int((x & ~y).sum()), int((~x & y).sum())
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return b, c, p


say("WORD IDENTIFICATION ON REAL NATIVE HINDI SPEECH (Kathbath validation)")
say("P = phoneme scorer (xnpx IPA wav2vec2), L = letter scorer (MMS-1b-all), A = ASR baseline")
say(f"items not scored by both models (left out): {int(missing.sum())}\n")
sets = {"primary (real words, <=20/pair)": d[d.primary], "real words, uncapped": d[d.real],
        "all partners incl. non-words": d}
say(f"{'set':34}{'items':>7}{'spk':>5}{'P':>8}{'L':>8}{'P-L [95% CI]':>24}{'McNemar P>L / L>P, p':>26}{'A':>8}{'A unclear':>11}")
for name, g in sets.items():
    lo, hi = boot_diff(g)
    b, c, p = mcnemar(g.P, g.L)
    say(f"{name:34}{len(g):7}{g.speaker.nunique():5}{acc(g.P):8.3f}{acc(g.L):8.3f}"
        f"{acc(g.P) - acc(g.L):+9.3f} [{lo:+.3f},{hi:+.3f}]{b:>10} / {c:<5} p={p:.2g}"
        f"{acc(g.A):8.3f}{(g.asr == 'unclear').mean():10.1%}")

g = d[d.primary]
say(f"\nPrimary set: P and L agree on {acc(g.P == g.L):.1%} of items; P ties (texts identical to it) {(g.mP == 0).sum()}")
say(f"Word-pair macro average (each of {g.groupby(['spoken', 'partner']).ngroups} pairs weighted equally): "
    f"P {g.groupby(['spoken', 'partner']).P.mean().mean():.3f} | L {g.groupby(['spoken', 'partner']).L.mean().mean():.3f}")

say("\nBy contrast type (primary set)")
for t, x in g.groupby("type"):
    lo, hi = boot_diff(x)
    say(f"  {t:11} n={len(x):5}  P {acc(x.P):.3f} | L {acc(x.L):.3f} | A {acc(x.A):.3f}   P-L {acc(x.P) - acc(x.L):+.3f} [{lo:+.3f},{hi:+.3f}]")

say("\nBy direction (primary set): is the spoken word the marked form?")
for m, x in g.groupby("marked"):
    say(f"  {'spoken = marked (e.g. long, nasal, double)' if m else 'spoken = plain (partner has the mark)':44} n={len(x):5}"
        f"  P {acc(x.P):.3f} | L {acc(x.L):.3f}")

say("\nPer speaker (primary set): P - L")
ps = g.groupby("speaker").apply(lambda x: x.P.mean() - x.L.mean())
say(f"  P better for {(ps > 0).sum()} of {len(ps)} speakers, L better for {(ps < 0).sum()}; median {ps.median():+.3f}")
for gen, x in g.groupby("gender"):
    say(f"  {gen:7} n={len(x):5}  P {acc(x.P):.3f} | L {acc(x.L):.3f}")

say("\nExploratory, not pre-planned: P and L margins combined (each scaled by its median |margin|)")
for name, x in sets.items():
    say(f"  {name:34} combined {acc(x.E):.3f}  (P {acc(x.P):.3f}, L {acc(x.L):.3f})")

open("results/summary.txt", "w").write("\n".join(lines) + "\n")
