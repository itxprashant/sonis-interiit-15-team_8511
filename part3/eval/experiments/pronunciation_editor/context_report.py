"""Expose clause-level performance; do not hide scope errors behind many values."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.rng import rng_for

from .report import report


def summarize(pairs, predictions, contrasts=()):
    templates = defaultdict(list)
    for pair in pairs:
        a, b = pair["original"], pair["mutation"]
        if not a.get("context_template") or a["context_template"] != b.get("context_template"):
            raise ValueError("complete aligned context templates required")
        templates[a["context_template"]].append(pair)
    whole, blocks = {}, {}
    for name, rows in predictions.items():
        whole[name] = report(pairs, rows)  # Complete cohort, flags recomputed.
        table = {r["id"]: r for r in rows}
        blocks[name] = {}
        for template, subset in sorted(templates.items()):
            values = [table[r["id"]] for p in subset for r in (p["original"], p["mutation"])]
            scored = report(subset, values)
            blocks[name][template] = {"all": scored["slices"]["all"], "pairs": scored["pairs"]}
    comparisons = {}
    for left, right in contrasts:
        if left == right or left not in blocks or right not in blocks:
            raise ValueError("two distinct declared systems required")
        deltas = [blocks[left][t]["all"]["accuracy"]-blocks[right][t]["all"]["accuracy"] for t in sorted(templates)]
        rng = rng_for("editor_context_template_bootstrap", str(len(deltas)))
        draws = sorted(sum(deltas[rng.randrange(len(deltas))] for _ in deltas)/len(deltas) for _ in range(2000))
        comparisons[left+"_minus_"+right] = {"equal_template_delta": sum(deltas)/len(deltas),
            "ci95": [draws[50], draws[1950]], "blocks": len(deltas), "improved_blocks": sum(d > 0 for d in deltas),
            "regressed_blocks": sum(d < 0 for d in deltas), "samples": 2000, "seed": 4,
            "scope": "descriptive_resampling_of_small_fixed_template_inventory_not_population_language_inference"}
    return {"reports": whole, "by_template": blocks, "template_contrasts": comparisons,
                "limitation": "constructed_clause_inventory; no human_grammar_or_pronunciation_rating"}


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
    print(json.dumps(result["template_contrasts"], indent=2))


if __name__ == "__main__":
    main()
