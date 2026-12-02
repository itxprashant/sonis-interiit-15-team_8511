"""Run fresh judge controls, then bulk inference only if calibration passes.

Both phases run inside the same allocated standard-queue job. They use separate
processes and files; diagnostic targets never enter the example bank or reader
training. A failed calibration stops the allocation before bulk labeling.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from eval.experiments.retrieval_research.judge_controls import passes, score
from frontend.retrieval.constraints import CONSTRAINT_VERSION

from .campaign import write_json
from .llm import load_jsonl, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-requests", type=Path, required=True)
    p.add_argument("--control-expected", type=Path, required=True)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True, help="pinned campaign asset")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new", type=int, default=96)
    p.add_argument("--fix-mistral-regex", action="store_true")
    p.add_argument("--constraints", action="store_true", help="calibrate the model plus literal-rejection guard")
    a = p.parse_args()
    controls, expected, bulk = map(load_jsonl, (a.control_requests, a.control_expected, a.requests))
    ids = {r["id"] for r in controls}
    if len(ids) != len(controls) or ids != {r["id"] for r in expected}:
        raise ValueError("calibration requests and expected decisions must match exactly")
    if ids & {r["id"] for r in bulk}:
        raise ValueError("calibration diagnostics must stay outside bulk supervision")
    a.out.mkdir(parents=True, exist_ok=True)

    def run(requests, name):
        output = a.out / f"{name}.jsonl"
        args = [sys.executable, "-m", "frontend.experiments.retrieval_research.llm",
                        "--requests", str(requests), "--output", str(output), "--model", a.model,
                        "--batch-size", str(a.batch_size), "--max-new", str(a.max_new)]
        if a.fix_mistral_regex:
            args.append("--fix-mistral-regex")
        subprocess.run(args, check=True)
        return output, json.loads(output.with_suffix(".config.json").read_text())

    output, control_config = run(a.control_requests, "controls")
    predictions = load_jsonl(output)
    raw_report = score(controls, expected, predictions)
    report = score(controls, expected, predictions, constrained=a.constraints)
    report.update(passed=passes(report), criterion="zero false accepts; >=95% exact overall; >=90% each language; same gate for each named suite",
                  label_policy=CONSTRAINT_VERSION if a.constraints else "model_only", raw_model=raw_report,
                  requests_sha256=sha(a.control_requests), expected_sha256=sha(a.control_expected),
                  prediction_sha256=sha(output), config=control_config)
    write_json(a.out / "calibration.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("details", "config", "raw_model")}), flush=True)
    if not report["passed"]:
        raise SystemExit("judge calibration failed; bulk labeling was not started")
    output, bulk_config = run(a.requests, "judgments")
    for key in ("model", "model_configs", "model_weights", "tokenizer_files", "versions", "git_sha", "fix_mistral_regex", "use_cache"):
        if control_config[key] != bulk_config[key]:
            raise RuntimeError("judge model or runtime changed between calibration and bulk; quarantine output")
    write_json(a.out / "supervision_ready.json", {
        "labels": "open_model_proxy_not_human_gold", "calibration_sha256": sha(a.out / "calibration.json"),
        "requests_sha256": sha(a.requests), "prediction_sha256": sha(output), "n": len(bulk),
        "label_policy": report["label_policy"], "model": bulk_config["model"], "git_sha": bulk_config["git_sha"]})


if __name__ == "__main__":
    main()
