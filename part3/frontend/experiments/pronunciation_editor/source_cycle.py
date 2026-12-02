"""Finish the declared full six-head run and one frozen exposed transfer."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import math
import shlex
import subprocess
import time
from pathlib import Path

from dataset_generation.data.retrieval_research.supervision import read
from eval.experiments.pronunciation_editor.source_report import (
    NAMES,
    audit_training,
    exposed_cohort,
)
from frontend.experiments.retrieval_research.campaign import command, ssh, write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .backbone_control import load_prepared
from .program_residual import load_tasks
from .program_source import comparisons
from .value_binding_cycle import invoke

POLICY = "frozen_source_head_training_and_transfer_cycle_v1"
TRAINING = "editor_source_full_01"
TRANSFER = "editor_source_transfer_01"


def action(training, transfer):
    if training.get("poll_error") or (transfer and transfer.get("poll_error")):
        return "wait"
    for job in (training, transfer):
        if job and (job["state"] == "submitting" or not job.get("job_id")):
            raise ValueError("ambiguous owned submission needs reconciliation; never duplicate it")
    if transfer:
        if training["state"] != "F" or training.get("exit_status") not in (0, "0"):
            raise ValueError("transfer requires successful completed full training")
        if transfer["state"] != "F":
            return "wait"
        return "finish" if transfer.get("exit_status") in (0, "0") else "failed_transfer"
    if training["state"] != "F":
        return "wait"
    return "audit_and_submit" if training.get("exit_status") in (0, "0") else "failed_training"


def transfer_seconds(used, result):
    metrics = result["feature_metrics"]
    feature = metrics["seconds"]
    head = sum(p["seconds"] for p in result["performance"].values())
    if (result["pilot_only"] or metrics["rows"] != 10320 or len(result["performance"]) != 6
            or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (used, feature, head))
            or not 0 < feature + head <= used):
        raise ValueError("complete six-head/full-prefill measured timing required")
    extra = 2 * sum(c["rows"] for c in metrics["forward_checks"])
    estimate = feature * (3600 + 2 * extra) / (10320 + extra) + 2 * (used - feature - head) + 80
    seconds = max(60, math.ceil(1.25 * estimate / 10) * 10)
    if seconds > 96 * 3600:
        raise ValueError("measured request exceeds the standard queue limit")
    return seconds


def training_argv(workspace):
    return ["{python}", "-m", "frontend.experiments.pronunciation_editor.program_source",
        "--index-run", workspace + "/runs/editor_residual_full_01/out",
        "--group-run", workspace + "/runs/editor_group_full_01/out",
        "--numeric-data-dir", workspace + "/data/mechanical_editor_v1",
        "--context-data-dir", workspace + "/data/context_order_v1", "--out", "{out}"]


def transfer_argv(workspace, data_name, data_sha):
    argv = ["program_source_transfer", "--run", workspace + "/runs/" + TRAINING + "/out",
        "--numeric-data-dir", workspace + "/data/mechanical_editor_v1",
        "--context-data-dir", workspace + "/data/context_order_v1",
        "--exposed-data", workspace + "/data/" + data_name, "--exposed-sha", data_sha, "--out", "{out}"]
    script = "import os,subprocess,sys\nos.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')\n"
    script += "subprocess.run([sys.executable,'-m','unittest','frontend.experiments.pronunciation_editor.test_source_transfer','eval.experiments.pronunciation_editor.test_source_report'],check=True)\n"
    script += "from frontend.experiments.pronunciation_editor.program_source_transfer import main\nsys.argv=" + repr(argv) + "\nmain()\n"
    return ["{python}", "-c", script]


def check_job(job, expected, phase):
    if (job["command"] != expected or job["phase"] != phase or job["queue"] != "standard"
            or job["ngpus"] != 1 or job["ncpus"] != 16):
        raise ValueError("only the fixed same-data single-A100 allocation may continue")


def collect_training(args, job):
    invoke(args.campaign, "pull", job["run_id"])
    run = args.campaign.parent / "runs" / job["run_id"] / "out"
    tasks, sources = load_tasks(args.numeric_data, args.context_data, 0, 0)
    _, predictions, _, checked = audit_training(run, tasks, sources)
    result = json.loads((run / "comparison.json").read_text())
    replay = run / "cycle_audit_v1"
    if not replay.exists():
        repeated = comparisons(tasks, predictions, replay)
        if repeated != result["tasks"] or any(sha(p) != sha(run / p.relative_to(replay)) for p in replay.rglob("*.jsonl")):
            raise ValueError("complete training report/interval/prediction replay differs")
        checked.update(all_reports_intervals_predictions_recomputed=True,
                       auditor_sha256=sha(ROOT / "eval/experiments/pronunciation_editor/source_report.py"))
        write_json(replay / "audit.json", checked)
    saved = json.loads((replay / "audit.json").read_text())
    if (not saved["all_reports_intervals_predictions_recomputed"]
            or saved["report_sha256"] != sha(run / "comparison.json")
            or saved["bundle_sha256"] != sha(run / "frozen_heads.json")):
        raise ValueError("existing full-training audit changed or is incomplete")
    return result


def collect_transfer(args, job):
    invoke(args.campaign, "pull", job["run_id"])
    run = args.campaign.parent / "runs" / job["run_id"] / "out"
    result = json.loads((run / "comparison.json").read_text())
    execution = json.loads((run.parent / "execution.json").read_text())
    training = args.campaign.parent / "runs" / TRAINING / "out"
    gate = json.loads((run / "validation_gate.json").read_text())
    if (execution["exit_status"] != 0 or not execution["snapshot_verified"]
            or execution["archive_sha256"] != sha(run.parent / "code.tar")
            or result["training_bundle_sha256"] != sha(training / "frozen_heads.json")
            or result["exposed_manifest_sha256"] != sha(args.exposed_data / "manifest.json")
            or result["validation_gate_sha256"] != sha(run / "validation_gate.json")
            or not gate["all_checks_pass"] or not gate["tensors"]["all_tensors_identical"]
            or not result["no_fitting"] or not result["no_model_selection"]
            or result["original_corpus_holdout_read"] or result["fresh_confirmation_read"]):
        raise ValueError("complete frozen transfer and actual validation replay required")
    data = load_prepared(args.exposed_data)
    for cohort, task in result["tasks"].items():
        for name, digest in task["prediction_files"].items():
            if sha(run / "predictions" / cohort / (name + ".jsonl")) != digest:
                raise ValueError("frozen transfer prediction changed")
    if (result["errors_sha256"] != sha(run / "errors.jsonl")
            or result["equivalence_sha256"] != sha(run / "equivalent_outputs.jsonl")
            or any(sha(ROOT / p) != h for p, h in result["runtime_sources"].items())):
        raise ValueError("frozen transfer evidence or reporting runtime changed")
    trained_features = json.loads((training / "feature_manifest.json").read_text())
    for phase, digest in result["feature_manifests"].items():
        path = run / phase / "feature_manifest.json"
        features = json.loads(path.read_text())
        if (sha(path) != digest or features["model"] != trained_features["model"]
                or features["versions"] != trained_features["versions"]
                or features["source_features_sha256"] != sha(run / phase / "source_features.jsonl")
                or any(sha(ROOT / p) != h for p, h in features["feature_sources"].items())):
            raise ValueError("transferred source features or frozen backbone binding changed")
    audit_path = run / "independent_transfer_audit_v1.json"
    if audit_path.exists():
        checked = json.loads(audit_path.read_text())
        if not checked["all_checks_pass"] or checked["report_sha256"] != sha(run / "comparison.json"):
            raise ValueError("existing transfer audit changed")
        return result
    errors, equivalents = [], []
    for cohort, expected in result["tasks"].items():
        info = data["cohorts"][cohort]
        pairs = read(args.exposed_data / info["source"])
        names = [*info["references"], *NAMES]
        values = {n: read(run / "predictions" / cohort / (n + ".jsonl")) for n in names}
        for name, bound in info["references"].items():
            if values[name] != read(args.exposed_data / bound["file"]):
                raise ValueError("exposed frozen reference changed")
        repeated, policies, evidence, failures = exposed_cohort(cohort, pairs, values)
        if repeated != {k: v for k, v in expected.items() if k != "prediction_files"}:
            raise ValueError("complete exposed metrics/intervals differ on replay")
        for name, entries in policies.items():
            if entries != read(run / "predictions" / cohort / (name + ".jsonl")):
                raise ValueError("raw/shared-fix execution changed on replay")
        errors.extend(failures)
        equivalents.extend(dict(e, cohort=cohort) for e in evidence)
    # Compare membership by canonical JSON because dictionary iteration order
    # is immaterial to these complete evidence lists.
    canonical = lambda rows: sorted(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows)
    if (canonical(errors) != canonical(read(run / "errors.jsonl"))
            or canonical(equivalents) != canonical(read(run / "equivalent_outputs.jsonl"))):
        raise ValueError("complete failure/equivalence evidence differs")
    write_json(audit_path, {"all_checks_pass": True, "all_reports_intervals_predictions_recomputed": True,
        "report_sha256": sha(run / "comparison.json"), "actual_validation_tensors_recomputed_in_allocation": True,
        "errors_sha256": sha(run / "errors.jsonl"), "equivalence_sha256": sha(run / "equivalent_outputs.jsonl")})
    return result


def log_run(args, job, result=None):
    marker = f"<!-- {POLICY}:{job['run_id']} -->"
    with (args.out / "logbook.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = args.logbook.read_text()
        if marker in original:
            return
        lines = [f"### {dt.datetime.now(dt.UTC).date()} — automatic learned-readout record: {job['run_id']}", "", marker, "",
            (f"- Job **{job['job_id']}**, standard /one A100, snapshot `{job['git_sha']}`, "
            f"**{job['requested_seconds']} s requested /{job.get('used_seconds')} s used**, exit{job.get('exit_status')}.")]
        if result:
            for task, values in result["tasks"].items():
                for name in NAMES:
                    raw = values["reports"][name]["slices"]["all"]
                    fixed = values["reports"][name + "_fixes"]["slices"]["all"]["complete_edit"]
                    union = values["execution_equivalence"][name + "_fixes"]["verified_execution_union"]
                    lines.append(f"- `{task}` /`{name}`: raw **{raw['complete_edit']}/{raw['n']}**, "
                                 f"shared-fix complete programs **{fixed}**, fixed positive execution union **{union}**.")
            lines.append("- Complete CPU report/interval replay passes. All six arms retained; these are exposed development results, "
                         "not new confirmation or listening evidence. Independent interpretation and open-case documentation remain to review.")
        else:
            lines.append("- Allocation failed. Outputs retained; no automatic retry or dependent submission.")
        header = "## Entries\n\n"
        if header not in original or args.logbook.read_text() != original:
            raise ValueError("append-only logbook changed concurrently")
        temporary = args.logbook.with_suffix(".source_cycle.tmp")
        temporary.write_text(original.replace(header, header + "\n".join(lines) + "\n\n", 1))
        temporary.replace(args.logbook)


def submit_transfer(args, state, training, result):
    if (command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot
            or command(["git", "status", "--porcelain"], cwd=ROOT)):
        raise ValueError("unchanged clean pinned controller snapshot required")
    seconds = transfer_seconds(training["used_seconds"], result)
    remote = state["workspace"] + "/runs/" + TRANSFER
    ssh(state, shlex.join(["mkdir", "-p", remote]))
    ssh(state, shlex.join(["cp", "-n", training["remote_run"] + "/code.tar", remote + "/code.tar"]))
    argv = transfer_argv(state["workspace"], args.exposed_data.name, sha(args.exposed_data / "manifest.json"))
    write_json(args.out / "transfer_request.json", {"requested_seconds": seconds, "margin": 1.25,
        "training_used_seconds": training["used_seconds"], "feature_metrics": result["feature_metrics"],
        "head_metrics": result["performance"], "reporting_allowance_seconds": 80,
        "formula": "ceil10(1.25*(prefill*(3600+2*extra_checks)/(10320+extra_checks)+2*(used-prefill-heads)+80))",
        "no_accuracy_selection": True})
    wall = f"{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}"
    invoke(args.campaign, "submit", TRANSFER, "--queue", "standard", "--walltime", wall,
           "--phase", "frozen_source_head_exposed_transfer", "--", *argv)


def tick(args):
    invoke(args.campaign, "poll")
    state = json.loads(args.campaign.read_text())
    jobs = {j["run_id"]: j for j in state["jobs"]}
    training, transfer = jobs[TRAINING], jobs.get(TRANSFER)
    check_job(training, training_argv(state["workspace"]), "source_token_and_wide_head_full")
    if transfer:
        check_job(transfer, transfer_argv(state["workspace"], args.exposed_data.name,
                  sha(args.exposed_data / "manifest.json")), "frozen_source_head_exposed_transfer")
    step = action(training, transfer)
    if step == "audit_and_submit":
        result = collect_training(args, training)
        log_run(args, training, result)
        submit_transfer(args, state, training, result)
        return "transfer_submitted"
    if step == "finish":
        result = collect_transfer(args, transfer)
        log_run(args, transfer, result)
        return "complete_needs_review"
    if step.startswith("failed_"):
        failed = transfer if step == "failed_transfer" else training
        invoke(args.campaign, "pull", failed["run_id"])
        log_run(args, failed)
        return step + "_needs_review"
    return "waiting_" + (transfer or training)["state"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "numeric-data", "context-data", "exposed-data", "logbook", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    for name in ("campaign", "numeric_data", "context_data", "exposed_data", "logbook", "out"):
        setattr(args, name, getattr(args, name).resolve())
    if args.logbook != args.campaign.parents[2] / "docs/LOGBOOK.md":
        raise ValueError("only the owning campaign logbook may be appended")
    if command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot:
        raise ValueError("declared controller snapshot required")
    data = load_prepared(args.exposed_data)
    if data["pilot_only"]:
        raise ValueError("complete exposed cohort pack required")
    load_tasks(args.numeric_data, args.context_data, 0, 0)
    config = {"policy": POLICY, "snapshot": args.snapshot, "campaign": str(args.campaign), "logbook": str(args.logbook),
        "training_run": TRAINING, "transfer_run": TRANSFER, "exposed_manifest_sha256": sha(args.exposed_data / "manifest.json"),
        "poll_seconds": 45, "no_accuracy_selection": True, "no_automatic_retry": True}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out / "config.json").exists() and json.loads((args.out / "config.json").read_text()) != config:
            raise ValueError("immutable controller configuration changed")
        write_json(args.out / "config.json", config)
        while True:
            try:
                status = tick(args)
                result = {"at": dt.datetime.now(dt.UTC).isoformat(), "status": status,
                              "terminal": status.endswith("needs_review")}
            except subprocess.CalledProcessError as error:
                result = {"at": dt.datetime.now(dt.UTC).isoformat(), "transient_transport_error": str(error), "terminal": False}
            except Exception as error:
                write_json(args.out / "status.json", {"terminal": True, "needs_review": True, "error": repr(error)})
                raise
            write_json(args.out / "status.json", result)
            print(json.dumps(result), flush=True)
            if args.once or result["terminal"]:
                return
            time.sleep(45)


if __name__ == "__main__":
    main()
