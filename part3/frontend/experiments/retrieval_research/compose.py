"""Prepare complete, joint validation of existing readers and fixed routing policies."""
from __future__ import annotations

import argparse
import collections
import json
import math
import subprocess
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    read,
    with_fact_comparison,
    write,
)
from eval.experiments.retrieval_research.report import guarded_top
from frontend.retrieval.constraints import check_reading
from frontend.retrieval.source_reader import SOURCE_READER_VERSION, read_source_numbers

from .campaign import write_json
from .llm import request_hash, sha

POLICY = "source_money_range_router_v1"
ROUTED_TAGS = frozenset({"MONEY", "RANGE"})
LEARNED = ("evidence", "no_evidence")
SYSTEMS = ("regex", "source_regex", "guarded_top", *LEARNED,
           "routed_guarded", "routed_evidence", "routed_no_evidence")


def table(rows, wanted, label):
    indexed = {r["id"]: r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != wanted:
        raise ValueError(f"complete unique {label} IDs must match the source cohort")
    return indexed


def compose(rows, incumbent, candidates, systems):
    identities = {r["id"] for r in rows}
    if not rows or len(identities) != len(rows) or any(r["split"] != "validation" for r in rows):
        raise ValueError("complete unique validation source rows required")
    if set(systems) != set(LEARNED):
        raise ValueError("both matched evidence and no-evidence selectors are required")
    baseline = table(incumbent, identities, "incumbent")
    reader = table(candidates, identities, "reader")
    selected = {name: table(predictions, identities, name) for name, predictions in systems.items()}
    decorated, predictions = [], []
    counts = collections.Counter(requested=len(rows))
    for row in rows:
        original, beam = baseline[row["id"]], reader[row["id"]]
        if any(any(k not in other or other[k] != v for k, v in row.items()) for other in (original, beam)):
            raise ValueError("incumbent or reader belongs to a different source record")
        if "acceptable" in original or "acceptable" in beam:
            raise ValueError("comparison must use unjudged candidate records")
        if len(original["cands"]) > 1:
            raise ValueError("incumbent must have at most one reading")
        if beam["candidate_checks"] != [check_reading(beam, text) for text in beam["cands"]]:
            raise ValueError("reader literal checks changed")

        def chosen(index, beam=beam):
            if type(index) is not int or not 0 <= index <= len(beam["cands"]):
                raise ValueError("selector pick must index a reading or NONE")
            return beam["cands"][index] if index < len(beam["cands"]) else None

        regex = original["cands"][0] if original["cands"] else None
        literal = read_source_numbers(row)
        readings = {"regex": regex, "source_regex": literal or regex,
                        "guarded_top": chosen(guarded_top(beam))}
        for name in LEARNED:
            prediction = selected[name][row["id"]]
            logits = prediction["logits"]
            if (len(logits) != len(beam["cands"])+1 or not all(math.isfinite(x) for x in logits)
                    or prediction["pick"] != max(range(len(logits)), key=logits.__getitem__)):
                raise ValueError("selector logits and argmax do not match the complete candidate set")
            readings[name] = chosen(prediction["pick"])
        routed = literal is None and row["tag"] in ROUTED_TAGS
        counts["source_branch"] += literal is not None
        counts["eligible_reader_calls"] += routed
        for output, selected_name in (("routed_guarded", "guarded_top"),
                                      ("routed_evidence", "evidence"), ("routed_no_evidence", "no_evidence")):
            readings[output] = literal or ((readings[selected_name] or regex) if routed else regex)
        assert tuple(readings) == SYSTEMS
        decorated.append(dict(row, system_readings=readings))
        texts = [text for text in readings.values() if text]
        predictions.append({"id": row["id"], "texts": texts, "scores": [0.0]*len(texts),
                                "request_sha256": request_hash({"policy": POLICY, "row": row, "system_readings": readings})})
    return decorated, predictions, dict(counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True, help="the complete frozen validation source file")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--reader-decisions", type=Path, required=True, help="complete unjudged validation candidates")
    p.add_argument("--reader-run", type=Path, required=True, help="full reader run's out directory")
    p.add_argument("--predictions-dir", type=Path, required=True, help="frozen unjudged inference outputs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.data_dir.exists():
        raise SystemExit("use new immutable joint comparison output and data versions")
    cycle = json.loads((a.reader_run/"cycle_config.json").read_text())
    if cycle["input_hashes"]["validation"] != sha(a.inputs):
        raise ValueError("full reader used a different validation source file")
    rows, candidates = read(a.inputs), read(a.reader_decisions)
    systems, lineage = {}, {}
    for name in LEARNED:
        predictions = a.predictions_dir/f"{name}.jsonl"
        metrics_path = predictions.with_suffix(".metrics.json")
        metrics = json.loads(metrics_path.read_text())
        freeze = a.reader_run/name/"freeze.json"
        frozen = json.loads(freeze.read_text())
        config = a.reader_run/name/"config.json"
        cfg = json.loads(config.read_text())
        if (metrics["decisions_sha256"] != sha(a.reader_decisions) or metrics["freeze_sha256"] != sha(freeze)
                or metrics["labels"] != "not_supplied" or metrics["report"] is not None
                or metrics["evidence"] != "original" or metrics["n"] != len(rows)
                or frozen["files"]["config.json"] != sha(config) or cfg["evidence"] != (name == "evidence")):
            raise ValueError("prediction source, checkpoint or inference mode differs from the freeze")
        systems[name] = read(predictions)
        lineage[name] = {"predictions_sha256": sha(predictions), "metrics_sha256": sha(metrics_path),
                             "checkpoint_freeze_sha256": sha(freeze), "inference_code": metrics["code_sha"]}
    decorated, predictions, counts = compose(rows, read(a.baseline), candidates, systems)
    path = a.out/"predictions.jsonl"
    write(path, predictions)
    candidate_judging(decorated, path, a.data_dir)
    write(a.data_dir/"factual_requests.jsonl", [with_fact_comparison(r)
                                               for r in read(a.data_dir/"candidate_judge_requests.jsonl")])
    cfg = {"policy": POLICY, "source_reader": SOURCE_READER_VERSION, "systems": list(SYSTEMS),
               "routed_tags": sorted(ROUTED_TAGS), "seed": 4, "counts": counts,
               "reader_call_fraction": counts["eligible_reader_calls"]/len(rows),
               "cost": "routing opportunity only; the original run generated candidates for every input",
               "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               "inputs_sha256": sha(a.inputs), "baseline_sha256": sha(a.baseline),
               "reader_decisions_sha256": sha(a.reader_decisions), "models": lineage,
               "predictions_sha256": sha(path), "decisions_sha256": sha(a.data_dir/"unlabeled_decisions.jsonl"),
               "requests_sha256": sha(a.data_dir/"factual_requests.jsonl"),
               "correctness": "unscored; fresh independent joint judgments required", "heldout": "unopened"}
    write_json(a.out/"manifest.json", cfg)
    print(json.dumps(cfg, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
