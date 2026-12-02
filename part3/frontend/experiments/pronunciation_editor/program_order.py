"""Apply the unchanged frozen instruction policy to balanced development views."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read, write
from eval.experiments.pronunciation_editor.order_report import summarize
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha

from .order_probe import check_target
from .program_choice import POLICY, request, score
from .train import capped


def prepare(pairs_path, parent_validation, out, cap=0):
    if out.exists() or cap < 0:
        raise ValueError("new immutable request version and nonnegative parent cap required")
    pairs = read(pairs_path)
    check_target(pairs, read(parent_validation))
    selected = capped(pairs, cap)
    rows = [r for p in selected for r in (p["original"], p["mutation"])]
    write(out/"source.pairs.jsonl", selected)
    write(out/"requests.jsonl", [request(r) for r in rows])
    cfg = {"policy": POLICY, "dataset": "context_order_v1", "parent_sha256": sha(pairs_path),
        "v2_validation_sha256": sha(parent_validation), "pairs": len(selected), "rows": len(rows),
        "cap_per_language_kind": cap, "cap_unit": "parent_family_with_both_order_views", "seed": 4,
        "confirmation_read": False, "trained_here": False, "fresh_confirmation": False,
        "source_sha256": sha(out/"source.pairs.jsonl"), "requests_sha256": sha(out/"requests.jsonl")}
    write_json(out/"manifest.json", cfg)
    return cfg


def score_order(data, responses, out):
    cfg = json.loads((data/"manifest.json").read_text())
    if cfg.get("dataset") != "context_order_v1" or cfg.get("fresh_confirmation") is not False:
        raise ValueError("explicit balanced development request version required")
    # Original parser, prompt reconstruction, complete-cohort and runtime checks.
    result = score(data, responses, out)
    grouped = summarize(read(data/"source.pairs.jsonl"),
                        {"frozen_program_model": read(out/"predictions.jsonl")})
    grouped.update(source_report_sha256=sha(out/"report.json"), confirmation_read=False)
    write_json(out/"order_report.json", grouped)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--pairs", type=Path, required=True)
    prep.add_argument("--parent-validation", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--cap-per-cell", type=int, default=0)
    scoring = sub.add_parser("score")
    scoring.add_argument("--data", type=Path, required=True)
    scoring.add_argument("--responses", type=Path, required=True)
    scoring.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = (prepare(a.pairs, a.parent_validation, a.out, a.cap_per_cell) if a.mode == "prepare"
              else score_order(a.data, a.responses, a.out))
    print(json.dumps(result if a.mode == "prepare" else {"valid_responses": result["valid_responses"],
        "all": result["reports"]["frozen_program_model"]["slices"]["all"]}, indent=2))


if __name__ == "__main__":
    main()
