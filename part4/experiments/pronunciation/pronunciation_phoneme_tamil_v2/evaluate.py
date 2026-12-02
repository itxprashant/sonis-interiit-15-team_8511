#!/usr/bin/env python3
"""P2 (new Tamil phoneme model) vs L (MMS letters, final Tamil scorer), same rows, worst-10% GOP.
Primary (fixed before scoring): E1 FLEURS one-error across-clip AUC, P2 - L, 95% CI by bootstrap
over sentences (FLEURS has no speaker ids; clips of one sentence are resampled together).
Also AUC 3 errors, paired win rate, per-contrast paired (by the edit type of the k1 row / t_<type> rows),
E2 human (bootstrap over clips), E3 Kathbath test half (bootstrap over speakers), and P2's PER.
Writes results/summary.txt.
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


def metrics(d, col):
    w = d.pivot_table(index="src", columns="variant", values=col)
    out = {}
    for v in ("k1", "k3"):
        if v in w:
            out[f"AUC {v}"] = auc(w.k0.dropna(), w[v].dropna())
            both = w[["k0", v]].dropna()
            out[f"paired {v}"] = float((both.k0 > both[v]).mean() + 0.5 * (both.k0 == both[v]).mean())
    return out


def compare(name, d, unit):
    say(f"\n### {name}: {d.src.nunique()} clips, {d.group.nunique()} {unit}")
    mP, mL = metrics(d, "P2"), metrics(d, "L")
    groups = d.group.unique()
    by = {g: x for g, x in d.groupby("group")}
    boot = {m: [] for m in mP}
    for _ in range(1000):
        s = rng.choice(groups, len(groups))
        b = pd.concat([by[g].assign(src=by[g].src + f"#{i}") for i, g in enumerate(s)])
        a, c = metrics(b, "P2"), metrics(b, "L")
        for m in boot:
            boot[m].append(a[m] - c[m])
    say(f"   {'':10} {'P2 phoneme':>11} {'L letters':>10} {'P2 - L [95% CI]':>26}")
    for m in boot:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        say(f"   {m:10} {mP[m]:11.3f} {mL[m]:10.3f}   {mP[m] - mL[m]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # per contrast type, paired: true text vs the text with one error of that type
    w = d.pivot_table(index="src", columns="variant", values=["P2", "L"])
    k1 = d[d.variant.isin(["k1"] + [v for v in d.variant.unique() if v.startswith("t_")])]
    parts = []
    for typ in ("place", "length", "gemination"):
        rows = k1[(k1.variant == f"t_{typ}") | ((k1.variant == "k1") & (k1.edit_types == typ))] \
            if not any(d.variant.str.startswith("t_")) else k1[k1.variant == f"t_{typ}"]
        if len(rows):
            r = rows.merge(d[d.variant == "k0"][["src", "P2", "L"]], on="src", suffixes=("", "_0"))
            parts.append(f"{typ} {(r.P2_0 > r.P2).mean():.3f}/{(r.L_0 > r.L).mean():.3f} (n={len(r)})")
    say("   paired by contrast, P2/L: " + "; ".join(parts))
    return mP, mL


say("NEW TAMIL PHONEME RECOGNISER (P2) vs MMS LETTERS (L): EXTERNAL TEST, worst-10% GOP")
say("=" * 78)
man = pd.read_csv("data/manifest_e1e2.csv", dtype=str, keep_default_na=False)
p2 = pd.read_csv("results/p2_e1e2.csv")
L = pd.read_csv("results/letters_e1e2.csv")[["clip_id", "score"]].rename(columns={"score": "L"})
d = man.merge(p2.rename(columns={"score": "P2"}), on="clip_id").merge(L, on="clip_id")
assert len(d) == len(man), (len(d), len(man))
res = {}
res["E1"] = compare("E1 FLEURS Tamil test (PRIMARY: new speakers, new recording setup)", d[d.set == "E1_fleurs"], "sentences")
res["E2"] = compare("E2 our Tamil human recordings (1 unseen speaker, phone)", d[d.set == "E2_human"], "clips")

e3 = pd.read_csv("data/manifest_e3.csv", dtype=str, keep_default_na=False)
p3 = pd.read_csv("results/p2_e3.csv").rename(columns={"score": "P2"})
L3 = pd.read_csv("../pronunciation_gop_improve/results/variant_scores.csv")[["clip_id", "V2 tail10"]].rename(columns={"V2 tail10": "L"})
d3 = e3.merge(p3, on="clip_id").merge(L3, on="clip_id")
assert len(d3) == len(e3)
res["E3"] = compare("E3 Kathbath, P2's test half only (seen speakers, new sentences)", d3, "speakers")

say("\nP2 greedy phoneme error rate vs espeak of the true text (k0 rows):")
for name, x in [("E1 FLEURS", d[d.set == "E1_fleurs"]), ("E2 human", d[d.set == "E2_human"]), ("E3 Kathbath test half", d3)]:
    k0 = x[x.variant == "k0"]
    say(f"   {name:22} {k0.per_err.sum() / k0.per_len.sum():.3%}  ({len(k0)} clips)")
say("   (reference: model card 5.77% on all 1,380 Kathbath test-half clips; speech31 19.4% and ZIPA 14.9%")
say("    on Kathbath against Epitran, a different phoneme convention)")
say(f"\nChecked sounds per clip (P2, k0, median): {int(d[d.variant == 'k0'].n_sounds.median())}; "
    f"rivals dropped as identical after espeak (median per clip): {int(d[d.variant == 'k0'].n_rivals_dropped.median())}")
open("results/summary.txt", "w").write("\n".join(lines) + "\n")
