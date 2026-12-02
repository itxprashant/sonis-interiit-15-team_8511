#!/usr/bin/env python3
"""Training curves for the four fine-tuning runs (CPU, seconds).

  python viz/train_curves.py

Reads runs/{a_full,a_cp0,b_ws,b_it}/train_log.jsonl (a line every 50 steps) and writes results/train_curves/:
  omnivoice_loss.png   masked-token audio loss, A-full vs A-cp0 (raw points + 1k-step moving mean)
  omnivoice_prompts.png  L2 norm of the soft prompts and the two learning-rate schedules
  seedvc_loss.png      flow-matching loss, B-ws vs B-it (raw + 1k-step moving mean)
  throughput.png       steps/s and data-loader wait, all four runs
  curves.csv           the windowed (2k-step) means behind the figures
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from common import RESULTS, ROOT  # noqa: E402
from viz import style  # noqa: E402

plt = style.plt
OUT = RESULTS / "train_curves"
RUNS = {"A-full": ("a_full", "audio_loss"), "A-cp0": ("a_cp0", "audio_loss"),
        "B-ws": ("b_ws", "loss"), "B-it": ("b_it", "loss")}


def load(run):
    rows = [json.loads(l) for l in open(ROOT / "runs" / run / "train_log.jsonl") if l.strip()]
    return pd.DataFrame([{k: v for k, v in r.items() if k != "data_stats"} for r in rows])


def smooth(s, steps=1000, every=50):
    return s.rolling(max(1, steps // every), min_periods=1).mean()


def loss_fig(names, title, ylabel, path, col):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    colors = style.colors(names)
    for n in names:
        d = DF[n]
        ax.plot(d.step, d[col[n]], color=colors[n], alpha=0.18, lw=1)
        ax.plot(d.step, smooth(d[col[n]]), color=colors[n], lw=2, label=f"{n} (1k-step mean)")
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    style.apply()
    OUT.mkdir(parents=True, exist_ok=True)
    global DF
    DF = {n: load(r) for n, (r, _) in RUNS.items() if (ROOT / "runs" / r / "train_log.jsonl").exists()}
    col = {n: c for n, (_, c) in RUNS.items()}
    om = [n for n in ["A-full", "A-cp0"] if n in DF]
    sv = [n for n in ["B-ws", "B-it"] if n in DF]
    if om:
        loss_fig(om, "OmniVoice LoRA + soft prompts: training loss", "masked-token cross-entropy",
                 OUT / "omnivoice_loss.png", col)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
        c = style.colors(om)
        for n in om:
            d = DF[n]
            if "prompt_norm" in d:
                a1.plot(d.step, d.prompt_norm, color=c[n], label=n)
            a2.plot(d.step, d.lr, color=c[n], label=f"{n} LoRA lr")
            if "prompt_lr" in d:
                a2.plot(d.step, d.prompt_lr / 10, color=c[n], ls="--", label=f"{n} prompt lr / 10")
        a1.set_title("Soft-prompt L2 norm")
        a1.set_xlabel("step")
        a1.legend()
        a2.set_title("Learning rate")
        a2.set_xlabel("step")
        a2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "omnivoice_prompts.png", dpi=130)
        plt.close(fig)
    if sv:
        loss_fig(sv, "Seed-VC fine-tune: training loss", "flow-matching L1 loss", OUT / "seedvc_loss.png", col)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    c = style.colors(list(DF))
    for n, d in DF.items():
        a1.plot(d.step, smooth(d.steps_per_s), color=c[n], label=n)
        w = d.get("loader_wait_frac", d.get("data_wait_frac"))
        if w is not None:
            a2.plot(d.step, smooth(w) * 100, color=c[n], label=n)
    a1.set_title("Steps per second")
    a2.set_title("Data-loader wait (% of step time)")
    for a in (a1, a2):
        a.set_xlabel("step")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "throughput.png", dpi=130)
    plt.close(fig)

    rows = []
    for n, d in DF.items():
        for w in range(0, int(d.step.max()) + 1, 2000):
            g = d[(d.step >= w) & (d.step < w + 2000)]
            if len(g):
                rows.append({"run": n, "from_step": w, "loss": g[col[n]].mean(),
                             "prompt_norm": g["prompt_norm"].mean() if "prompt_norm" in g else None,
                             "steps_per_s": g.steps_per_s.mean()})
    pd.DataFrame(rows).to_csv(OUT / "curves.csv", index=False)
    print(f"wrote {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main()
