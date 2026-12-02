#!/usr/bin/env python3
"""Analysis fixed before scoring. S (our frozen system) vs IC (IndicConformer CTC-GOP baseline) on audio
IndicConformer never trained on.
  PRIMARY: one-error across-clip AUC on the FLEURS test split, S - IC, per language.
  Secondary: three errors; paired win rate (same clip: true text above the text with errors); our
  human recordings (one speaker per language, phone).
95% CI: bootstrap over FLEURS sentences (all clips of a sentence together) or over human clips,
1,000 resamples, seed 0. Writes results/summary.txt.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
lines = []


def say(s=""):
    print(s); lines.append(s)


def auc(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def measures(x, col):
    w = x.pivot_table(index="src", columns="variant", values=col)
    out = {}
    for k in ("k1", "k3"):
        out[f"AUC {k}"] = auc(w.k0.dropna(), w[k].dropna())
        both = w[["k0", k]].dropna()
        out[f"paired {k}"] = float((both.k0 > both[k]).mean() + 0.5 * (both.k0 == both[k]).mean())
    return out


man = pd.read_csv("data/manifest.csv", dtype=str, keep_default_na=False)
ic = pd.read_csv("results/ic.csv")[["clip_id", "score"]].rename(columns={"score": "IC"})
sh = pd.read_csv("results/system_hindi.csv")[["clip_id", "score"]]
st = pd.read_csv("../pronunciation_phoneme_tamil_v2/results/letters_e1e2.csv")[["clip_id", "score"]]
s = pd.concat([sh, st]).rename(columns={"score": "S"})
d = man.merge(ic, on="clip_id").merge(s, on="clip_id")
assert len(d) == len(man) and d[["IC", "S"]].notna().all().all(), (len(d), len(man))

say("OUR PRONUNCIATION SYSTEM (S) vs THE INDICCONFORMER BASELINE (IC) ON AUDIO IC NEVER TRAINED ON")
say("=" * 84)
say("S: Hindi xnpx phonemes / Tamil MMS-1b-all letters, worst-10% GOP.  IC: IndicConformer CTC GOP, mean.")
say("Each clip scored with its true text (k0) and with 1 / 3 PS-contrast errors written into the text.")
for lang, sets in (("Hindi", ("H1_fleurs", "H2_human")), ("Tamil", ("T1_fleurs", "T2_human"))):
    for st_ in sets:
        x = d[d.set == st_]
        unit = "sentences" if "fleurs" in st_ else "clips"
        mS, mI = measures(x, "S"), measures(x, "IC")
        by = {g: v for g, v in x.groupby("group")}
        gs = list(by)
        diffs = {k: [] for k in mS}
        for _ in range(1000):
            b = pd.concat([by[g].assign(src=by[g].src + f"#{i}") for i, g in enumerate(rng.choice(gs, len(gs)))])
            a, c = measures(b, "S"), measures(b, "IC")
            for k in diffs:
                diffs[k].append(a[k] - c[k])
        tag = "  <- PRIMARY (1 error)" if "fleurs" in st_ else ""
        say(f"\n{lang} {st_}: {x.src.nunique()} clips, {len(gs)} {unit}{tag}")
        say(f"   {'':10} {'S system':>9} {'IC base':>8}   {'S - IC [95% CI]':>24}")
        for k in mS:
            lo, hi = np.percentile(diffs[k], [2.5, 97.5])
            say(f"   {k:10} {mS[k]:9.3f} {mI[k]:8.3f}   {mS[k] - mI[k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        k0 = x[x.variant == "k0"]
        say(f"   mean score on correct speech: S {k0.S.mean():.3f}, IC {k0.IC.mean():.3f}")
open("results/summary.txt", "w").write("\n".join(lines) + "\n")
