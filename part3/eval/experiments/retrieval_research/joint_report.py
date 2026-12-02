"""Audit a completed joint judge run, then report a matched validation comparison."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import (
    FACT_JUDGE_POLICIES,
    decisions,
    judge_request,
    read,
    response_indices,
    with_fact_comparison,
)
from frontend.experiments.retrieval_research.agentic_cycle import comparison
from frontend.experiments.retrieval_research.campaign import write_json
from frontend.experiments.retrieval_research.llm import sha
from frontend.retrieval.bank import normalize
from frontend.retrieval.constraints import CONSTRAINT_VERSION, check_reading

from .judge_controls import passes, score


def _table(rows, label):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate {label} IDs")
    return result


def _complete(requests, predictions):
    wanted, actual = _table(requests, "request"), _table(predictions, "prediction")
    if set(wanted) != set(actual):
        raise ValueError("complete prediction/request sets must match exactly")
    for identity, request in wanted.items():
        response_indices(actual[identity], request, constrained=True)


def audit(pending, requests_path, judge_dir, controls_dir, system, preparation):
    """Read-only admission checks. No decision or score is written on failure."""
    paths = {"pending": pending, "requests": requests_path, "preparation": preparation,
                 "controls": controls_dir/"control_requests.jsonl", "expected": controls_dir/"control_expected.jsonl",
                 "control_predictions": judge_dir/"controls.jsonl", "predictions": judge_dir/"judgments.jsonl",
                 "calibration": judge_dir/"calibration.json", "readiness": judge_dir/"supervision_ready.json",
                 "control_config": judge_dir/"controls.config.json", "bulk_config": judge_dir/"judgments.config.json"}
    hashes = {key: sha(path) for key, path in paths.items()}
    prepared = json.loads(preparation.read_text())
    if prepared["decisions_sha256"] != hashes["pending"] or prepared["requests_sha256"] != hashes["requests"]:
        raise ValueError("source/system mapping or request hash differs from frozen preparation")
    rows, requests = read(pending), read(requests_path)
    identities = _table(rows, "source")
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("nonempty validation decisions required; held-out evaluation needs a frozen policy")
    systems = [system] if isinstance(system, str) else list(system)
    if (not systems or len(set(systems)) != len(systems) or "regex" in systems
            or any(set(row["system_readings"]) != {"regex", *systems} for row in rows)):
        raise ValueError("exactly the declared challengers and regex control are required")
    for row in rows:
        for target in row["system_readings"].values():
            if target is not None and (not target or normalize(target) not in {normalize(c) for c in row["cands"]}):
                raise ValueError("system reading is missing from its candidate set")
        if row["candidate_checks"] != [check_reading(row, c) for c in row["cands"]]:
            raise ValueError("candidate checks differ from the declared literal guard")
    policy = prepared.get("judge_policy", "fact_comparison_v2")
    if policy not in FACT_JUDGE_POLICIES:
        raise ValueError("preparation names an unknown judge policy")
    generated = {r["id"]: with_fact_comparison(judge_request(r, r["cands"]), policy=policy) for r in rows if r["cands"]}
    if generated != _table(requests, "request"):
        raise ValueError("joint requests do not match the exact source and candidate records")
    controls, expected = read(paths["controls"]), read(paths["expected"])
    if any(r.get("judge_policy") != policy for r in controls):
        raise ValueError("calibration and bulk judge prompt policies must match")
    if set(_table(controls, "control")) != set(_table(expected, "expected control")):
        raise ValueError("control requests and expected IDs differ")
    if set(identities) & {r["id"] for r in controls}:
        raise ValueError("calibration diagnostics overlap validation cases")
    control_predictions, predictions = read(paths["control_predictions"]), read(paths["predictions"])
    _complete(controls, control_predictions)
    _complete(requests, predictions)
    calibration = json.loads(paths["calibration"].read_text())
    ready = json.loads(paths["readiness"].read_text())
    checked = score(controls, expected, control_predictions, constrained=True)
    if not passes(checked) or calibration.get("passed") is not True:
        raise ValueError("fresh calibration did not pass the declared threshold")
    for key in ("n", "correct", "false_accepts", "invalid_or_unusable", "by_language", "inconsistent_order_pairs"):
        if checked[key] != calibration[key]:
            raise ValueError("stored calibration differs from recomputed controls")
    if checked.get("by_suite") != calibration.get("by_suite"):
        raise ValueError("stored suite calibration differs from recomputed controls")
    for obj, fields in [(calibration, {"requests_sha256": "controls", "expected_sha256": "expected",
                                      "prediction_sha256": "control_predictions"}),
                        (ready, {"requests_sha256": "requests", "prediction_sha256": "predictions",
                                 "calibration_sha256": "calibration"})]:
        if obj.get("label_policy") != CONSTRAINT_VERSION or any(obj[key] != hashes[value] for key, value in fields.items()):
            raise ValueError("judge artifact hash or literal-guard policy mismatch")
    if ready["n"] != len(requests):
        raise ValueError("readiness request count differs from completed judgments")
    ccfg, cfg = [json.loads(paths[key].read_text()) for key in ("control_config", "bulk_config")]
    required = {"model", "model_configs", "model_weights", "tokenizer_files", "versions", "git_sha", "fix_mistral_regex", "use_cache"}
    if (not required <= set(cfg) or not required <= set(ccfg) or ccfg != calibration["config"]
            or ccfg["requests_sha256"] != hashes["controls"] or cfg["requests_sha256"] != hashes["requests"]
            or {k: v for k, v in cfg.items() if k != "requests_sha256"}
            != {k: v for k, v in ccfg.items() if k != "requests_sha256"}
            or ready["model"] != cfg["model"] or ready["git_sha"] != cfg["git_sha"]):
        raise ValueError("judge model/runtime configuration differs between phases")
    return rows, {"sha256": hashes, "all_request_bindings_verified": True, "runtime_bindings_verified": True,
                      "calibration": {k: v for k, v in checked.items() if k != "details"},
                      "requested": len(rows), "judged_requests": len(requests), "system": system,
                      "label_policy": CONSTRAINT_VERSION, "judge_policy": policy, "judge_git_sha": cfg["git_sha"],
                      "preparation_git_sha": prepared["git_sha"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pending", type=Path, required=True)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--judge-dir", type=Path, required=True)
    p.add_argument("--controls-dir", type=Path, required=True)
    p.add_argument("--system", action="append", required=True, help="repeat for every non-regex system")
    p.add_argument("--contrast", action="append", nargs=2, default=[], metavar=("LEFT", "RIGHT"))
    p.add_argument("--preparation", type=Path, required=True, help="frozen candidate-preparation manifest")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=2000)
    a = p.parse_args()
    audit_path = a.out.with_name(a.out.stem+".audit.json")
    if a.out.exists() or audit_path.exists() or a.data_dir.exists():
        raise SystemExit("use a new immutable decision/report version")
    if a.resamples <= 0:
        p.error("positive bootstrap count required")
    systems = a.system
    if any(left not in {"regex", *systems} or right not in {"regex", *systems} or left == right
           for left, right in a.contrast):
        p.error("contrasts require two distinct declared systems")
    system = systems[0] if len(systems) == 1 else systems
    rows, evidence = audit(a.pending, a.requests, a.judge_dir, a.controls_dir, system, a.preparation)
    decisions(rows, a.requests, a.judge_dir/"judgments.jsonl", a.data_dir)
    report = comparison(read(a.data_dir/"validation.jsonl"), len(rows), systems, a.resamples,
                        contrasts=a.contrast, include_last_fallback=len(systems) == 1)
    write_json(audit_path, evidence)
    report.update(audit_sha256=sha(audit_path),
                  scorer_git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  inference="descriptive selected-validation comparison; frozen held-out confirmation required")
    write_json(a.out, report)
    print(json.dumps({"requested": report["requested"], "usable": report["judged_usable"],
                         "all": report["slices"].get("all"), "paired": report["paired"].get("all")}, indent=2))


if __name__ == "__main__":
    main()
