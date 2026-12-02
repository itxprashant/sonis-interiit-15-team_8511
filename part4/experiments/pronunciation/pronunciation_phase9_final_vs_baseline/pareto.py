#!/usr/bin/env python3
"""Pareto frontier for the report: quality against model size and compute, for every candidate acoustic model.

Quality  = one-error AUC on T2 (MMS-TTS spoken errors, the Part 4 case) at the frozen recipe (single worst sound),
           95% CI by the clustered bootstrap of studies.py (1,000, seed 0).
Size     = parameters (millions). Compute = CPU seconds per 10 s of audio (../pronunciation_phase3e_timing, 3 threads).
GPU-hours for the whole pronunciation work: 0 (CPU only). Re-reports stored numbers; chooses nothing.
  ../TTSCOMP/pronunciation/.venv/bin/python pareto.py   -> results/pareto.{png,csv}
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pronunciation_phase3_studies"))
from studies import Clustered, clip_scores, load_ear, manifests  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

EARS = {"Hindi": ["xnpx", "ic", "vak"], "Tamil": ["mms", "ic", "vak"]}
FINAL = {"Hindi": "ic", "Tamil": "mms"}
NAME = {"xnpx": "xnpx phonemes", "mms": "MMS-1b letters", "ic": "IndicConformer", "vak": "Vakyansh letters"}
timing = {(j["ear"], j["language"]): j for j in map(json.loads, open(HERE.parent / "pronunciation_phase3e_timing/results/timing.jsonl"))}
M = manifests()
rows = []
for lang, ears in EARS.items():
    man = M["T2"][M["T2"].language == lang][["clip_id", "src", "cluster", "var", "sub", "edit_types"]]
    for e in ears:
        sc, _ = clip_scores(load_ear(e, lang), "T2", 0.0, 1)
        man = man.assign(**{e: man.clip_id.map(sc)})
    t = Clustered(man)
    for e in ears:
        a, lo, hi = t.ci(e, "k1")
        tm = timing[(e, lang)]
        rows.append(dict(language=lang, model=NAME[e], final=e == FINAL[lang], params_M=tm["params_M"],
                         s_per_10s=tm["s_per_10s"], peak_rss_GB=tm["peak_rss_GB"], t2_auc=a, lo=lo, hi=hi))
df = pd.DataFrame(rows)


def frontier(d, x):
    """Points not beaten by another that is no larger in x and no worse in AUC."""
    keep = [not any((o[x] <= r[x]) and (o.t2_auc >= r.t2_auc) and ((o[x] < r[x]) or (o.t2_auc > r.t2_auc))
                    for _, o in d.iterrows()) for _, r in d.iterrows()]
    return d[keep].sort_values(x)


INK, MUTED, ACCENT, GRID = "#1f2328", "#8c959f", "#0b6bcb", "#e6e8eb"
fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), constrained_layout=True)
for i, lang in enumerate(EARS):
    d = df[df.language == lang]
    for j, (x, lab) in enumerate([("params_M", "parameters (millions)"), ("s_per_10s", "CPU s per 10 s of audio")]):
        ax = axes[i, j]
        f = frontier(d, x)
        ax.plot(f[x], f.t2_auc, color=MUTED, lw=2, zorder=1, label="Pareto frontier")
        for _, r in d.iterrows():
            c = ACCENT if r.final else MUTED
            ax.errorbar(r[x], r.t2_auc, yerr=[[r.t2_auc - r.lo], [r.hi - r.t2_auc]], fmt="o", ms=8, color=c,
                        ecolor=c, elinewidth=2, capsize=0, zorder=2, mec="white", mew=2)
            ax.annotate(r.model + (" (final)" if r.final else ""), (r[x], r.t2_auc), xytext=(8, 4),
                        textcoords="offset points", fontsize=8.5, color=INK)
        ax.axhline(0.5, color=MUTED, lw=1, ls=":", zorder=0)
        ax.set_xlabel(lab, fontsize=9, color=INK)
        ax.set_ylabel("T2 one-error AUC" if j == 0 else "", fontsize=9, color=INK)
        ax.set_title(f"{lang}: quality vs {'size' if j == 0 else 'compute'}", fontsize=10, color=INK, loc="left")
        ax.set_ylim(0.45, 0.72)
        ax.set_xlim(0, d[x].max() * 1.45)
        ax.grid(True, color=GRID, lw=1)
        ax.tick_params(labelsize=8, colors=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
axes[0, 0].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle("Pronunciation: candidate acoustic models, single-worst-sound recipe (95% CI; dotted line = chance)",
             fontsize=10, color=INK, x=0.01, ha="left")
fig.savefig(HERE / "results/pareto.png", dpi=180)
df.round(4).to_csv(HERE / "results/pareto.csv", index=False)
print(df.round(3).to_string(index=False))
