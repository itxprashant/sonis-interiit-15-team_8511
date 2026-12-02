"""Prepare a joint comparison of source-preserving MONEY and frozen regex.

Outputs are predictions, never training targets. The deterministic proposal was
motivated by validation errors; any gain needs frozen held-out confirmation.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    read,
    with_fact_comparison,
    write,
)
from frontend.retrieval.bank import normalize
from frontend.retrieval.source_reader import SOURCE_READER_VERSION, read_source_numbers

from .campaign import write_json
from .llm import request_hash, sha


def joint_candidates(rows, incumbent):
    baseline = {row["id"]: row for row in incumbent}
    identities = {row["id"] for row in rows}
    if not rows or len(identities) != len(rows) or len(baseline) != len(incumbent):
        raise ValueError("nonempty unique source and incumbent IDs required")
    if identities != set(baseline):
        raise ValueError("source and incumbent IDs must match exactly")
    decorated, predictions = [], []
    for row in rows:
        other = baseline[row["id"]]
        if any(key not in other or other[key] != value for key, value in row.items()):
            raise ValueError("incumbent prediction belongs to a different source span")
        if (not isinstance(other["cands"], list) or len(other["cands"]) > 1
                or any(not isinstance(text, str) or not text.strip() for text in other["cands"])):
            raise ValueError("expected zero or one nonempty incumbent reading")
        proposed = {"regex": other["cands"][0] if other["cands"] else None,
                        "source_preserving": read_source_numbers(row)}
        texts = [text for text in proposed.values() if text]
        decorated.append(dict(row, system_readings=proposed))
        predictions.append({"id": row["id"], "texts": texts, "scores": [0.0]*len(texts),
                                "request_sha256": request_hash({
                                    "policy": SOURCE_READER_VERSION, "row": row, "system_readings": proposed})})
    return decorated, predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True, help="frozen single-candidate unlabeled decisions")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.data_dir.exists():
        raise SystemExit("use new immutable output and data directories")
    rows, baseline = read(a.inputs), read(a.baseline)
    if any(row["split"] != "validation" for row in rows):
        raise ValueError("this exploratory driver accepts validation only; held-out evaluation needs a frozen policy")
    start = time.perf_counter()
    decorated, predictions = joint_candidates(rows, baseline)
    elapsed = time.perf_counter()-start
    predictions_path = a.out/"predictions.jsonl"
    write(predictions_path, predictions)
    candidate_judging(decorated, predictions_path, a.data_dir)
    write(a.data_dir/"factual_requests.jsonl", [with_fact_comparison(r)
                                               for r in read(a.data_dir/"candidate_judge_requests.jsonl")])
    counts = collections.Counter(requested=len(rows))
    by_language = {}
    for row in decorated:
        proposed = row["system_readings"]
        covered = proposed["source_preserving"] is not None
        changed = covered and normalize(proposed["source_preserving"]) != normalize(proposed["regex"] or "")
        counts["covered"] += covered
        counts["changed"] += changed
        group = by_language.setdefault(row["lang"], collections.Counter())
        group.update(requested=1, covered=int(covered), changed=int(changed))
    cfg = {"system": SOURCE_READER_VERSION, "purpose": "joint_proxy_comparison_not_supervision", "seed": 4,
               "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "inputs_sha256": sha(a.inputs), "baseline_sha256": sha(a.baseline),
               "predictions_sha256": sha(predictions_path),
               "decisions_sha256": sha(a.data_dir/"unlabeled_decisions.jsonl"),
               "requests_sha256": sha(a.data_dir/"factual_requests.jsonl"),
               "counts": dict(counts), "by_language": by_language, "preparation_seconds": elapsed,
               "heldout": "unopened", "motivation": "validation_error_analysis",
               "correctness": "unscored; independent joint judgments required"}
    write_json(a.out/"manifest.json", cfg)
    print(json.dumps(cfg, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
