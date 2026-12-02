"""Cascade tables for the pilot report (part2_cascade_architecture.md section 4).

Inputs: L4/scores.csv (L4 systems), V3_OUT/scores_cascade.csv (cascade systems) and scores_ecapa.csv
(V3_OUT if scored here, else L4). The PS-points section needs the v2 real-recording ceilings
(L4/v2_scores.csv), which are not on this cluster; it is skipped without them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import L4, V3_OUT, boot  # noqa: E402

ORDER = ["zeroshot", "C1_s42", "v2C3_io", "v2C3_w75", "C3_s42", "C3_fz_s42", "v2C3_lora", "v2C3",
         "natzs", "vc_natzs", "vc_C3", "vc_zs"]
F0_FEMALE_MIN, F0_MALE_MAX = 155.0, 165.0


def first(*paths):
    return next(p for p in paths if p.exists())


frames = [pd.read_csv(L4 / "scores.csv")]
if (V3_OUT / "scores_cascade.csv").exists():
    frames.append(pd.read_csv(V3_OUT / "scores_cascade.csv"))
df = pd.concat(frames)
df = df.merge(pd.read_csv(first(V3_OUT / "scores_ecapa.csv", L4 / "scores_ecapa.csv")), on=["key", "system"],
              how="left")
ORDER = [s for s in ORDER if s in set(df.system)]
df["flip"] = np.where(df.gender == "female", df.f0 < F0_FEMALE_MIN, df.f0 > F0_MALE_MAX)
real = df[df.system == "real"]
gen = df[(df.system != "real") & df.tgt.isin(["hi", "ta"])]
gen = gen[gen.system.isin(ORDER)]
dg = ["en→hi", "en→ta", "N→hi", "N→ta"]


def piv(col, fmt="{:.3f}"):
    p = gen.pivot_table(index="system", columns="dgroup", values=col, aggfunc="mean")[dg]
    p["all"] = gen.groupby("system")[col].mean()
    return p.reindex(ORDER).map(lambda v: fmt.format(v))


pd.set_option("display.width", 200)
for col in ["sim", "ecapa", "ecapa_nat", "sim_nat", "cer"]:
    print(f"\n== {col}")
    print(piv(col).to_string())
print("\n== flips")
print(gen.pivot_table(index="system", columns="dgroup", values="flip", aggfunc="sum")[dg].reindex(ORDER))

zs = gen[gen.system == "zeroshot"].set_index("key")
print("\n== paired change vs zeroshot, all 120 hi/ta items [95% CI]")
for s in ORDER[1:]:
    g = gen[gen.system == s].set_index("key")
    k = zs.index.intersection(g.index)
    out = []
    for col in ["sim", "ecapa"]:
        m, lo, hi = boot((g.loc[k, col] - zs.loc[k, col]).values)
        out.append(f"{col} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"{s:>10}  " + "   ".join(out))

print("\n== per speaker ecapa")
print(gen.pivot_table(index="system", columns="speaker", values="ecapa", aggfunc="mean").reindex(ORDER).round(3))

# same-speaker cross-language ECAPA: real N->en recording vs the native enrollment
print("\n== real recordings: ecapa to the N enrollment (same speaker, other language)")
print(real.groupby("speaker")[["ecapa", "sim"]].mean().round(3))

# PS-style points on Hindi and Tamil targets only; ceilings from v2's real rows (other speakers)
if not (L4 / "v2_scores.csv").exists():
    sys.exit("\n(points on hi+ta skipped: no L4/v2_scores.csv for the real-recording ceilings)")
v2 = pd.read_csv(L4 / "v2_scores.csv")
ceil = v2[v2.system == "real"].groupby("tgt")[["sim", "cer"]].mean()
print("\n== points on hi+ta (sim of 2, CER of 1.5)")
for s in ORDER:
    g = gen[gen.system == s].groupby("tgt")[["sim", "cer"]].mean()
    simr = np.clip(g.sim / ceil.loc[g.index, "sim"], 0, 1).mean()
    cerr = np.clip((1 - g.cer) / (1 - ceil.loc[g.index, "cer"]), 0, 1).mean()
    print(f"{s:>10}  sim {2 * simr:.3f}  cer {1.5 * cerr:.3f}")
