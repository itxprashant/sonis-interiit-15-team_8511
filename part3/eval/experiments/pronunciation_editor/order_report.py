"""Score both role orders without treating rewritten views as independent data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_generation.data.pronunciation_editor.context_order import VIEWS, grouped
from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for

from .context_report import summarize as context_summary
from .report import prediction, report


def paired_interval(pairs, left, right, *, samples=2000):
    groups = grouped(pairs)
    # Complete predictions and legal execution are checked, never stored flags.
    for predictions in (left, right):
        report(pairs, predictions)
    a, b = [{r["id"]: r for r in predictions} for predictions in (left, right)]
    differences = []
    for key in sorted(groups):
        rows = [r for p in groups[key] for r in (p["original"], p["mutation"])]
        differences.append(sum(int(prediction(r, a[r["id"]]["plan"])["complete_edit"])-
                               int(prediction(r, b[r["id"]]["plan"])["complete_edit"])
                               for r in rows)/len(rows))
    n = len(differences)
    rng = rng_for("editor_order_parent_bootstrap", str(n))
    draws = sorted(sum(differences[rng.randrange(n)] for _ in range(n))/n for _ in range(samples))
    lo, hi = draws[int(samples*.025)], draws[int(samples*.975)]
    return {"delta": sum(differences)/n, "ci95": [lo, hi], "families": n, "pairs": len(pairs), "rows": 2*len(pairs),
                "cluster_key": "cluster_id", "samples": samples, "seed": 4, "selected_validation_descriptive": True,
                "positive_lower_bound": lo > 0, "scope": "shared_parent_views_not_independent_mutation_families"}


def summarize(pairs, predictions, contrasts=()):
    groups = grouped(pairs)
    if any(r["split"] != "validation" for p in pairs for r in (p["original"], p["mutation"])):
        raise ValueError("order report is an exposed validation diagnostic")
    orientations = context_summary(pairs, predictions)
    # Six validation base clauses remain six blocks, not twelve independent ones.
    base = [dict(p, **{side: dict(p[side], context_template=p[side]["base_context_template"])
                      for side in ("original", "mutation")}) for p in pairs]
    result = context_summary(base, predictions, contrasts)
    result["by_order_block"] = orientations["by_template"]
    result["by_order"] = {}
    for name, values in predictions.items():
        table = {r["id"]: r for r in values}
        result["by_order"][name] = {}
        for view in VIEWS:
            subset = [p for p in pairs if p["original"]["context_order"] == view]
            result["by_order"][name][view] = report(subset,
                [table[r["id"]] for p in subset for r in (p["original"], p["mutation"])])
    result["contrasts"] = {a+"_minus_"+b: paired_interval(pairs, predictions[a], predictions[b]) for a, b in contrasts}
    result["cohort"] = {"parents": len(groups), "pairs": len(pairs), "rows": 2*len(pairs),
                            "cluster_key": "cluster_id", "validation_only": True, "fresh_confirmation": False}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--predictions", nargs=2, action="append", required=True, metavar=("NAME", "FILE"))
    p.add_argument("--contrast", nargs=2, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or len({name for name, _ in a.predictions}) != len(a.predictions):
        raise ValueError("unique systems and new immutable report required")
    result = summarize(read(a.pairs), {name: read(Path(path)) for name, path in a.predictions}, a.contrast)
    result["inputs"] = {"pairs_sha256": sha(a.pairs), "predictions": {name: sha(Path(path)) for name, path in a.predictions}}
    write_json(a.out, result)
    print(json.dumps(result["contrasts"], indent=2))


if __name__ == "__main__":
    main()
