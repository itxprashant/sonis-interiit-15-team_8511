"""Draw the Pareto-frontier figures of docs/compute_and_pareto.md from pareto_data.csv.

    python docs/figures/make_pareto_figures.py

Reads docs/figures/pareto_data.csv next to this script and writes, per criterion, a
quality-vs-size plot (log x, parameters in millions) and a quality-vs-compute plot (log x,
seconds per clip on the laptop CPU). A point is on the frontier when no other point is at least
as small (or fast) and at least as good, with one of the two strictly better. Frontier points are
filled black and joined by a step line; the others are open grey. Every point has its own marker
so the figures read in black and white. Rows with no size (or no seconds per clip) are left out
of that plot and listed under it. Rows whose quality metric says DEV are never plotted (they are
not comparable with the TEST rows). Also prints, for each plot, the frontier and the omitted rows.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h", "<", ">", "p"]
OFFSETS = [(8, 6), (8, -14), (-8, 8), (-8, -14), (10, 14), (10, -22)]

CRITERIA = {
    "naturalness": ("Naturalness", "GEN on held-out TEST (higher is better)", None),
    "speaker_similarity": ("Speaker similarity", "cross-recording top-1 on TEST (higher is better)", None),
    "pronunciation": ("Pronunciation", "one-error AUC on Kathbath TEST (higher is better)", ("hi", "ta")),
}


def num(text: str):
    try:
        return float(text)
    except ValueError:
        return None


def load() -> list[dict]:
    rows = []
    with (HERE / "pareto_data.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row["q"] = num(row["quality"])
            row["p"] = num(row["params"])
            row["s"] = num(row["seconds_per_clip"])
            rows.append(row)
    return rows


def frontier(points: list[tuple[float, float, int]]) -> set[int]:
    """points: (cost, quality, id). Returns ids not dominated (lower cost, higher quality)."""
    keep = set()
    for cost, quality, ident in points:
        dominated = any(
            (c2 <= cost and q2 >= quality) and (c2 < cost or q2 > quality)
            for c2, q2, i2 in points
            if i2 != ident
        )
        if not dominated:
            keep.add(ident)
    return keep


def draw(ax, rows: list[dict], xkey: str, xscale: float, title: str, ylabel: str, xlabel: str):
    usable = [r for r in rows if r["q"] is not None and r[xkey] is not None and "DEV" not in r["quality_metric"]]
    omitted = [r["method"] for r in rows if r not in usable]
    pts = [(r[xkey] / xscale, r["q"], i) for i, r in enumerate(usable)]
    front = frontier(pts)
    ordered = sorted((p for p in pts if p[2] in front), key=lambda p: p[0])
    if len(ordered) > 1:
        xs = [p[0] for p in ordered]
        ys = [p[1] for p in ordered]
        ax.step(xs, ys, where="post", color="black", linewidth=1.2, zorder=1)
    handles = []
    for k, (x, y, i) in enumerate(pts):
        on = i in front
        label = usable[i]["method"]
        if "lower bound" in usable[i]["notes"]:
            label += " (size is a lower bound)"
        h = ax.scatter(
            [x], [y], s=70 if on else 55, marker=MARKERS[i % len(MARKERS)],
            facecolor="black" if on else "white", edgecolor="black" if on else "0.45",
            linewidth=1.3, zorder=3, label=f"{i + 1}. {label}" + ("  [frontier]" if on else ""),
        )
        handles.append(h)
        dx, dy = OFFSETS[i % 2]
        ax.annotate(str(i + 1), (x, y), textcoords="offset points", xytext=(7, 5), fontsize=9,
                    fontweight="bold" if on else "normal", color="black" if on else "0.35")
    if handles:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7, frameon=False, ncol=1)
    ax.set_xscale("log")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, which="both", color="0.9", linewidth=0.6)
    ax.margins(x=0.25, y=0.12)
    return [usable[i]["method"] for i in sorted(front)], omitted


def main() -> None:
    data = load()
    for key, (name, ylabel, langs) in CRITERIA.items():
        for xkey, xscale, xlabel, tag in (
            ("p", 1e6, "model size (million parameters, log scale)", "size"),
            ("s", 1.0, "CPU seconds per 10 s clip (4 threads, log scale)", "compute"),
        ):
            groups = [(key, name)] if langs is None else [(f"{key}_{l}", f"{name}, {'Hindi' if l == 'hi' else 'Tamil'}") for l in langs]
            fig, axes = plt.subplots(1, len(groups), figsize=(7.2 * len(groups), 6.4), squeeze=False)
            notes = []
            for ax, (crit, title) in zip(axes[0], groups):
                rows = [r for r in data if r["criterion"] == crit]
                fr, om = draw(ax, rows, xkey, xscale, title, ylabel, xlabel)
                notes.append((title, fr, om))
                print(f"{key} {tag} | {title} | frontier: {fr} | omitted: {om}")
            om_text = "; ".join(f"{t}: {', '.join(o) if o else 'none'}" for t, _, o in notes)
            fig.text(0.01, 0.005, "Left out (no value recorded): " + om_text, fontsize=6.5, color="0.3", wrap=True)
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            for ext in ("png", "pdf"):
                fig.savefig(HERE / f"{key}_pareto_{tag}.{ext}", dpi=170)
            plt.close(fig)


if __name__ == "__main__":
    main()
