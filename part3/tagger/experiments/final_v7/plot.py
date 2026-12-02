"""Plots and summary for final_v7 runs (matplotlib, Agg; no torch).

  python -m tagger.experiments.final_v7.plot RUN_DIR [RUN_DIR ...] --out PNG_DIR

Per run: <name>_loss.png (total, components, subheads; EMA 0.98 over faint raw) and <name>_dev.png (dev macro-F1, micro-F1, subhead
macro-F1 mean, language accuracy). overlay.png: all runs, colour = variant, line style = seed. summary.json: per run the checkpoint
with the best dev macro_f1 (tie: mean subhead macro_f1) and its dev line.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EMA = 0.98
COLORS = {"A": "#1f77b4", "B": "#d95f02"}
STYLES = ["-", "--", ":", "-."]


def read_jsonl(p):
    p = Path(p)
    if not p.exists(): return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def ema(xs, beta=EMA):
    out, m = [], None
    for x in xs:
        m = x if m is None else beta * m + (1 - beta) * x
        out.append(m)
    return out


def series(rows, get):
    """(steps, values) of the rows where get(row) is not None"""
    pts = [(r["step"], get(r)) for r in rows]
    pts = [(s, v) for s, v in pts if v is not None]
    return [s for s, _ in pts], [v for _, v in pts]


def sub_mean(line):
    v = [d["macro_f1"] for d in line.get("sub", {}).values() if d.get("n", 0) > 0]
    return sum(v) / len(v) if v else None


def run_info(d):
    d = Path(d)
    m = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
    return {"name": d.name, "variant": m.get("variant", "?"), "seed": (m.get("args") or {}).get("seed"), "loss": read_jsonl(d / "loss.jsonl"),
                "dev": read_jsonl(d / "dev.jsonl")}


def best_checkpoint(dev):
    return max(dev, key=lambda l: (l["macro_f1"], sub_mean(l) if sub_mean(l) is not None else -1)) if dev else None


def plot_run(info, out):
    L, D, name = info["loss"], info["dev"], info["name"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    s, v = series(L, lambda r: r["total"]); ax[0].plot(s, v, alpha=0.2, color="k"); ax[0].plot(s, ema(v), color="k"); ax[0].set_title("total loss")
    for key, c in (("crf", "C0"), ("leaf", "C1"), ("lang", "C2")):
        s, v = series(L, lambda r, k=key: r.get(k))
        if v: ax[1].plot(s, v, alpha=0.15, color=c); ax[1].plot(s, ema(v), color=c, label=key)
    ax[1].set_title("components"); ax[1].legend()
    for i, leaf in enumerate(sorted({k for r in L for k in r.get("sub", {})})):
        s, v = series(L, lambda r, k=leaf: r.get("sub", {}).get(k))
        if v: ax[2].plot(s, v, alpha=0.12, color=f"C{i}"); ax[2].plot(s, ema(v), color=f"C{i}", label=leaf)
    ax[2].set_title("subhead losses"); ax[2].legend()
    for a_ in ax: a_.set_xlabel("step"); a_.set_yscale("log"); a_.grid(alpha=0.3)
    fig.suptitle(f"{name} (variant {info['variant']}, seed {info['seed']})"); fig.tight_layout(); fig.savefig(Path(out) / f"{name}_loss.png", dpi=110); plt.close(fig)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for a_, title, get in ((ax[0], "dev macro-F1 (leaves)", lambda r: r["macro_f1"]), (ax[1], "dev micro-F1", lambda r: r["micro_f1"]),
                           (ax[2], "subhead macro-F1 (mean)", sub_mean)):
        s, v = series(D, get); a_.plot(s, v, "o-"); a_.set_title(title)
    for key in ("lang_acc_plain", "lang_acc_span"):
        s, v = series(D, lambda r, k=key: r.get(k)); ax[3].plot(s, v, "o-", label=key)
    ax[3].set_title("language accuracy"); ax[3].legend()
    for a_ in ax: a_.set_xlabel("step"); a_.grid(alpha=0.3)
    fig.suptitle(name); fig.tight_layout(); fig.savefig(Path(out) / f"{name}_dev.png", dpi=110); plt.close(fig)


def plot_overlay(infos, out):
    fig, ax = plt.subplots(2, 3, figsize=(18, 9)); ax = ax.ravel()
    seeds = sorted({i["seed"] for i in infos if i["seed"] is not None})
    for info in infos:
        c = COLORS.get(info["variant"], "gray")
        ls = STYLES[seeds.index(info["seed"]) % len(STYLES)] if info["seed"] in seeds else "-"
        lab = f"{info['variant']} s{info['seed']}"
        s, v = series(info["loss"], lambda r: r["total"]); ax[0].plot(s, ema(v), color=c, ls=ls, label=lab)
        for a_, get in zip(ax[1:], (lambda r: r["macro_f1"], lambda r: r["micro_f1"], sub_mean, lambda r: r.get("lang_acc_plain"), lambda r: r.get("lang_acc_span"))):
            s, v = series(info["dev"], get); a_.plot(s, v, color=c, ls=ls, marker="o", ms=3, label=lab)
    for a_, t in zip(ax, ("total loss (EMA)", "dev macro-F1", "dev micro-F1", "subhead macro-F1 mean", "lang acc plain", "lang acc span")):
        a_.set_title(t); a_.set_xlabel("step"); a_.grid(alpha=0.3)
    ax[0].set_yscale("log"); ax[0].legend(); fig.tight_layout(); fig.savefig(Path(out) / "overlay.png", dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    infos = [run_info(d) for d in a.runs]
    names = [i["name"] for i in infos]
    summary = {}
    for info, d in zip(infos, a.runs):
        key = info["name"] if names.count(info["name"]) == 1 else str(d)
        if info["loss"]: plot_run(info, out)
        best = best_checkpoint(info["dev"])
        summary[key] = {"variant": info["variant"], "seed": info["seed"], "n_dev_lines": len(info["dev"]), "best_step": best["step"] if best else None,
                            "best": best, "best_sub_macro_f1_mean": sub_mean(best) if best else None}
    if infos: plot_overlay(infos, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(infos)} runs to {out}")


if __name__ == "__main__":
    main()
