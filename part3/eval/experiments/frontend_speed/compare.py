"""Summarise a frontend_speed run (README.md "Criterion"): per arm and paired before - after, 95% bootstrap CIs over replies.

    python -m eval.experiments.frontend_speed.compare OUT [--a before --b after]     # -> OUT/summary.json, OUT/summary.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from shared.rng import rng_for

B = 10_000
QS = {"mean": None, "p50": 50, "p90": 90, "p99": 99}


def _stat(x: np.ndarray, q):
    return x.mean(-1) if q is None else np.percentile(x, q, axis=-1)


def boot(a: np.ndarray, b: np.ndarray, seed_parts=("frontend_speed", "boot"), n_boot: int = B) -> dict:
    """paired bootstrap over replies: each arm's mean / p50 / p90 / p99, their differences (a - b), the ratio of means (a / b) and
    the median of the per-reply differences, each with a 95% CI"""
    rng = np.random.default_rng(rng_for(*seed_parts).randrange(2**32))
    n = len(a)
    res = {}
    draws = {f"{arm}_{k}": [] for arm in ("a", "b", "diff") for k in QS}
    draws["ratio_mean"], draws["median_paired_diff"] = [], []
    for s in range(0, n_boot, 500):
        idx = rng.integers(0, n, size=(min(500, n_boot - s), n))
        A, Bm = a[idx], b[idx]
        for k, q in QS.items():
            sa, sb = _stat(A, q), _stat(Bm, q)
            draws[f"a_{k}"].append(sa); draws[f"b_{k}"].append(sb); draws[f"diff_{k}"].append(sa - sb)
        draws["ratio_mean"].append(A.mean(-1) / Bm.mean(-1))
        draws["median_paired_diff"].append(np.median(A - Bm, axis=-1))
    point = {f"a_{k}": _stat(a, q) for k, q in QS.items()} | {f"b_{k}": _stat(b, q) for k, q in QS.items()}
    point |= {f"diff_{k}": point[f"a_{k}"] - point[f"b_{k}"] for k in QS}
    point["ratio_mean"] = a.mean() / b.mean()
    point["median_paired_diff"] = float(np.median(a - b))
    for k, v in draws.items():
        v = np.concatenate(v)
        res[k] = {"est": round(float(point[k]), 3), "lo": round(float(np.percentile(v, 2.5)), 3), "hi": round(float(np.percentile(v, 97.5)), 3)}
    res["n"] = n
    return res


def summarise(out: Path, A: str = "before", Bn: str = "after", n_boot: int = B) -> dict:
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ok = [r for r in rows if r[A].get("ms") is not None and r[Bn].get("ms") is not None]
    errors = {n: [r["id"] for r in rows if r[n].get("error")] for n in (A, Bn)}
    differ = [r for r in ok if r[A]["out"] != r[Bn]["out"]]
    strata = {"all": ok}
    for key in ("pair", "source"):
        for v in sorted({r[key] for r in ok}):
            strata[f"{key}={v}"] = [r for r in ok if r[key] == v]
    timing = {}
    for name, rs in strata.items():
        a = np.array([r[A]["ms"] for r in rs]); b = np.array([r[Bn]["ms"] for r in rs])
        timing[name] = boot(a, b, ("frontend_speed", "boot", name), n_boot)
    stages = {}
    for n in (A, Bn):
        keys = sorted({k for r in ok for k in (r[n].get("stages") or {})})
        stages[n] = {k: round(float(np.mean([(r[n].get("stages") or {}).get(k, 0.0) for r in ok])), 3) for k in keys}
        stages[n]["total"] = round(float(np.mean([r[n]["ms"] for r in ok])), 3)
        stages[n]["fallback_replies"] = sum(1 for r in ok if (r[n].get("stages") or {}).get("fallback", 0) > 0)
        stages[n]["sense_replies"] = sum(1 for r in ok if (r[n].get("stages") or {}).get("sense", 0) > 0)
    summary = {"a": A, "b": Bn, "n_rows": len(rows), "n_timed": len(ok), "errors": errors,
               "outputs": {"identical": len(ok) - len(differ), "differ": len(differ),
                           "differ_rows": [{"id": r["id"], A: r[A]["out"], Bn: r[Bn]["out"]} for r in differ[:40]]},
               "timing": timing, "stages_mean_ms": stages}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    (out / "summary.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def _ci(x: dict, unit: str = " ms") -> str:
    return f"{x['est']:.1f}{unit} [{x['lo']:.1f}, {x['hi']:.1f}]"


def markdown(s: dict) -> str:
    A, Bn = s["a"], s["b"]
    lines = [f"# frontend_speed: {A} vs {Bn}", "",
             f"Replies timed: {s['n_timed']} of {s['n_rows']}; errors {A} {len(s['errors'][A])}, {Bn} {len(s['errors'][Bn])}.",
             f"Outputs: {s['outputs']['identical']} identical, {s['outputs']['differ']} differ.", "",
             f"| stratum | n | {A} mean | {Bn} mean | mean diff ({A} - {Bn}) | ratio | {A} p50 | {Bn} p50 | median paired diff | {A} p90 | {Bn} p90 | {A} p99 | {Bn} p99 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in s["timing"].items():
        lines.append(f"| {name} | {t['n']} | {_ci(t['a_mean'])} | {_ci(t['b_mean'])} | {_ci(t['diff_mean'])} | "
                     f"{t['ratio_mean']['est']:.3f} [{t['ratio_mean']['lo']:.3f}, {t['ratio_mean']['hi']:.3f}] | {_ci(t['a_p50'])} | "
                     f"{_ci(t['b_p50'])} | {_ci(t['median_paired_diff'])} | {_ci(t['a_p90'])} | {_ci(t['b_p90'])} | {_ci(t['a_p99'])} | {_ci(t['b_p99'])} |")
    lines += ["", "Mean ms per reply by stage (timing wrappers; diagnostics):", "", f"| stage | {A} | {Bn} |", "|---|---|---|"]
    keys = sorted(set(s["stages_mean_ms"][A]) | set(s["stages_mean_ms"][Bn]))
    for k in keys:
        lines.append(f"| {k} | {s['stages_mean_ms'][A].get(k, '')} | {s['stages_mean_ms'][Bn].get(k, '')} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--a", default="before")
    ap.add_argument("--b", default="after")
    ap.add_argument("--boot", type=int, default=B)
    a = ap.parse_args(argv)
    s = summarise(Path(a.out), a.a, a.b, a.boot)
    print(markdown(s))


if __name__ == "__main__":
    main()
