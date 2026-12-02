"""Reply-clustered paired statistics for model-judged reader decisions."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from shared.rng import rng_for


def read(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def metrics(rows, picks):
    n = len(rows)
    if n != len(picks) or not n:
        raise ValueError("nonempty aligned rows/picks required")
    if any(type(p) is not int or p < 0 or p > len(r["cands"]) for r, p in zip(rows, picks)):
        raise ValueError("pick must index a candidate or its following abstention slot")
    hits = [p in r["acceptable"] for r, p in zip(rows, picks)]
    answered = sum(p < len(r["cands"]) for r, p in zip(rows, picks))
    oracle = sum(bool(r["acceptable"]) for r in rows)
    replies = collections.defaultdict(list)
    for row, hit in zip(rows, hits):
        replies[row["reply_id"]].append(int(hit))
    return {"n": n, "correct": sum(hits), "accuracy": sum(hits) / n,
                "reply_accuracy": sum(sum(v)/len(v) for v in replies.values())/len(replies), "replies": len(replies),
                "answered": answered, "abstained": n-answered, "precision": sum(hits) / answered if answered else None,
                "oracle_coverage": oracle / n, "conditional_selection_accuracy": sum(hits) / oracle if oracle else None,
                "wrong": answered-sum(hits), "utility": (3*sum(hits)-2*answered) / n}


def paired(rows, first, second, resamples=2000):
    """Resample original replies, retaining every selected span per reply."""
    if len(rows) != len(first) or len(rows) != len(second) or not rows:
        raise ValueError("aligned, nonempty paired predictions required")
    by = collections.defaultdict(list)
    for r, a, b in zip(rows, first, second):
        by[r["reply_id"]].append(int(a in r["acceptable"])-int(b in r["acceptable"]))
    clusters = [by[k] for k in sorted(by)]
    sums = [sum(c) for c in clusters]
    sizes = [len(c) for c in clusters]
    reply_deltas = [s/n for s, n in zip(sums, sizes)]
    rng = rng_for("retrieval_paired_bootstrap")
    values = []
    for _ in range(resamples):
        sample = [rng.randrange(len(clusters)) for _ in clusters]
        values.append(sum(reply_deltas[i] for i in sample) / len(sample))
    return {"delta": sum(reply_deltas)/len(reply_deltas), "span_delta": sum(sums)/sum(sizes),
                "ci95": np.quantile(values, [0.025, 0.975]).tolist(), "metric": "mean_of_reply_accuracies",
                "clusters": len(clusters), "resamples": resamples, "seed": 4, "unit": "original_reply"}


def guarded_top(row):
    checks = row["candidate_checks"]
    if len(checks) != len(row["cands"]) or any(c.get("status") not in ("pass", "unknown", "reject") for c in checks):
        raise ValueError("guarded control requires aligned, explicit candidate checks")
    return next((i for i, check in enumerate(checks) if check["status"] != "reject"), len(row["cands"]))


def analyze(rows, systems, resamples=2000):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate decision ids")
    wanted = {r["id"] for r in rows}
    selections = {"top_candidate": [0 for _ in rows]}
    guarded = all("candidate_checks" in r for r in rows)
    if not guarded and any("candidate_checks" in r for r in rows):
        raise ValueError("candidate checks are missing from part of the comparison")
    if guarded:
        selections["guarded_top_candidate"] = [guarded_top(r) for r in rows]
    for name, preds in systems.items():
        if name in ("top_candidate", "guarded_top_candidate"):
            raise ValueError("top_candidate and guarded_top_candidate are reserved matched controls")
        if len({p["id"] for p in preds}) != len(preds):
            raise ValueError("duplicate prediction ids")
        table = {p["id"]: p["pick"] for p in preds}
        if set(table) != wanted:
            raise ValueError("prediction set differs; refusing a favorable subset comparison")
        selections[name] = [table[r["id"]] for r in rows]
    subsets = {"all": list(range(len(rows)))}
    for key in ("pair", "lang", "tag", "level"):
        for value in sorted({r[key] for r in rows}):
            subsets[f"{key}:{value}"] = [i for i, r in enumerate(rows) if r[key] == value]
    report = {"labels": "open_model_proxy", "training_seed_count": 1,
                  "guarded_control_available": guarded, "slices": {}, "paired": {}}
    for key, indices in subsets.items():
        part = [rows[i] for i in indices]
        report["slices"][key] = {name: metrics(part, [p[i] for i in indices]) for name, p in selections.items()}
        if key == "all" or key.startswith(("pair:", "level:")):
            report["paired"][key] = {name + " - top_candidate": paired(part, [p[i] for i in indices],
                       [selections["top_candidate"][i] for i in indices], resamples)
                       for name, p in selections.items() if name != "top_candidate"}
            if "evidence" in selections and "no_evidence" in selections:
                report["paired"][key]["evidence - no_evidence"] = paired(part,
                    [selections["evidence"][i] for i in indices], [selections["no_evidence"][i] for i in indices], resamples)
            if "evidence" in selections and guarded:
                report["paired"][key]["evidence - guarded_top_candidate"] = paired(part,
                    [selections["evidence"][i] for i in indices], [selections["guarded_top_candidate"][i] for i in indices], resamples)
    report["selection_gate_passes"] = bool(report["paired"].get("all", {}).get("evidence - top_candidate", {}).get("ci95", [0])[0] > 0)
    report["evidence_contribution_gate_passes"] = bool(report["paired"].get("all", {}).get("evidence - no_evidence", {}).get("ci95", [0])[0] > 0)
    report["guarded_selection_gate_passes"] = (bool(report["paired"].get("all", {}).get(
        "evidence - guarded_top_candidate", {}).get("ci95", [0])[0] > 0) if guarded else None)
    report["promotion"] = "not assessed: additional end-to-end, guard and audio gates required"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decisions", type=Path, required=True)
    p.add_argument("--predictions", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=2000)
    a = p.parse_args()
    systems = dict(x.split("=", 1) for x in a.predictions)
    report = analyze(read(a.decisions), {k: read(v) for k, v in systems.items()}, a.resamples)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("labels", "selection_gate_passes", "promotion")}, indent=2))
    print(json.dumps(report["slices"]["all"], indent=2))


if __name__ == "__main__":
    main()
