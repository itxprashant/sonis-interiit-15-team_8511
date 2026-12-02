#!/usr/bin/env python3
"""Sweep figure for the report: one-error AUC against the aggregation (worst single sound ... plain mean),
one line per ear, rows = language, columns = dev text errors (D1), dev spoken errors (D2), test text errors
(T1 FLEURS), test spoken errors (T2). Minimum of 1 sound, so the left end is the single worst sound; the frozen
recipe (worst 10%, min 3) is ringed. Table view: results/sweep.csv.
  .venv/bin/python figure.py   -> results/sweep.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
s = pd.read_csv(OUT / "sweep.csv")
ORDER = ["worst", "5%", "10%", "15%", "20%", "30%", "50%", "mean"]
EARS = {"Hindi": ["xnpx", "ic", "vak"], "Tamil": ["mms", "ic", "vak"]}
NAME = {"xnpx": "xnpx phonemes", "mms": "MMS-1b letters", "ic": "IndicConformer", "vak": "Vakyansh letters"}
COLOR = {"xnpx": "#257de0", "mms": "#257de0", "ic": "#f47230", "vak": "#00b894"}   # current ear = slot 1
MARK = {"xnpx": "o", "mms": "o", "ic": "s", "vak": "^"}
COLS = [("D1", "Dev: error in text (D1)"), ("D2", "Dev: error in audio (D2)"),
        ("T1", "Test: error in text (T1)"), ("T2", "Test: error in audio (T2)")]
TXT, SUB, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": SUB, "axes.labelcolor": TXT, "xtick.color": SUB,
                     "ytick.color": SUB, "text.color": TXT})
fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
fig.patch.set_facecolor("white")
for i, lang in enumerate(("Hindi", "Tamil")):
    for j, (col, title) in enumerate(COLS):
        ax = axes[i, j]
        ax.set_facecolor("white")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.axhline(0.5, color=SUB, linewidth=0.8, linestyle=(0, (3, 3)))
        for ear in EARS[lang]:
            d = s[(s.language == lang) & (s.ear == ear) & (s["min"] == 1)].set_index("frac").reindex(ORDER)
            if d[col].isna().all():
                continue
            ax.plot(range(len(ORDER)), d[col], color=COLOR[ear], linewidth=2, marker=MARK[ear], markersize=6,
                    markeredgecolor="white", markeredgewidth=1, label=NAME[ear], zorder=3)
            r0 = s[(s.language == lang) & (s.ear == ear) & (s.frac == "10%") & (s["min"] == 3)]
            if len(r0):
                ax.scatter([2], r0[col], s=130, facecolors="none", edgecolors=COLOR[ear], linewidths=1.5, zorder=4)
            if j == 3:                                  # direct label at the right end
                ax.annotate(NAME[ear], (len(ORDER) - 1, d[col].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8, color=TXT, annotation_clip=False)
        ax.set_xticks(range(len(ORDER)), ORDER, rotation=0)
        if i == 0:
            ax.set_title(title, fontsize=10, color=TXT)
        if j == 0:
            ax.set_ylabel(f"{lang}\none-error AUC")
        ax.set_ylim(0.45, 1.0)
handles, labels = [], []
for ax in axes.flat:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, "Clip score = mean of the worst x% of sounds (min 1 sound; 'worst' = the single worst sound). "
         "Ring = the frozen recipe (worst 10%, min 3). Dashed line = chance.", ha="center", color=SUB, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 0.97, 0.94))
fig.savefig(OUT / "sweep.png", dpi=160)
print("wrote results/sweep.png")
