"""Advance one audited full objective run to one frozen exposed transfer."""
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
from types import SimpleNamespace

from eval.experiments.pronunciation_editor.execution_training_audit import (
    audit_training,
)
from eval.experiments.pronunciation_editor.execution_transfer_report import (
    EXPOSED_SHA,
    audit,
)
from frontend.experiments.retrieval_research.campaign import command, ssh, write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .execution_cycle import FULL, full_argv
from .execution_targets import ARMS
from .program_residual import load_tasks
from .value_binding_cycle import invoke

POLICY = "single_frozen_execution_transfer_cycle_v1"
TRANSFER = "editor_execution_transfer_01"
TIMING_REFERENCE = "editor_source_transfer_01"


def action(training, transfer, training_status):
    if (training and training.get("poll_error")) or (transfer and transfer.get("poll_error")):
        return "wait"
    for job in (training, transfer):
        if job and (job["state"] == "submitting" or not job.get("job_id")):
            raise ValueError("ambiguous allocation requires reconciliation, never resubmission")
    if training is None:
        if transfer:
            raise ValueError("a transfer requires its complete full training allocation")
        return "failed_training" if training_status.get("terminal") else "wait"
    if training["state"] != "F":
        if transfer:
            raise ValueError("transfer exists before successful full training")
        return "wait"
    if training.get("exit_status") != 0:
        return "failed_training"
    if (training_status.get("status") != "full_complete_needs_review"
            or not training_status.get("terminal")):
        return "failed_training_audit" if training_status.get("terminal") else "wait"
    if transfer:
        if transfer["state"] != "F":
            return "wait"
        return "finish" if transfer.get("exit_status") == 0 else "failed_transfer"
    return "audit_and_submit"


def transfer_seconds(reference_used, training_used, result):
    if result["pilot_only"] or set(result["performance"]) != set(ARMS):
        raise ValueError("complete full objective measurements required")
    heads = sum(p["seconds"] for p in result["performance"].values())
    if (any(not math.isfinite(x) for x in (reference_used, training_used, heads))
            or not 0 < heads < training_used or reference_used <= 0):
        raise ValueError("positive measured full-run head and non-head times required")
    seconds = math.ceil(1.25 * (reference_used + training_used - heads) / 10) * 10
    if not 60 <= seconds <= 96 * 3600:
        raise ValueError("measured transfer request outside queue limits")
    return seconds


def transfer_argv(workspace, data_name):
    argv = ["program_execution_transfer", "--run", workspace + "/runs/" + FULL + "/out",
        "--index-run", workspace + "/runs/editor_residual_full_01/out",
        "--group-run", workspace + "/runs/editor_group_full_01/out",
        "--numeric-data-dir", workspace + "/data/mechanical_editor_v1",
        "--context-data-dir", workspace + "/data/context_order_v1",
        "--exposed-data", workspace + "/data/" + data_name, "--exposed-sha", EXPOSED_SHA, "--out", "{out}"]
    script = "import os,subprocess,sys\nos.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')\n"
    script += "subprocess.run([sys.executable,'-m','unittest','frontend.experiments.pronunciation_editor.test_execution_transfer'],check=True)\n"
    script += "from frontend.experiments.pronunciation_editor.program_execution_transfer import main\nsys.argv=" + repr(argv) + "\nmain()\n"
    return ["{python}", "-c", script]


def training_ready(args, job):
    runs = args.campaign.parent / "runs"; run = runs / FULL / "out"
    # The prior controller has already pulled and completed this exact audit.
    old = json.loads((run / "cycle_audit_v1/audit.json").read_text())
    _, _, _, checked = audit_training(run, args.numeric_data, args.context_data,
        runs / "editor_residual_full_01/out", runs / "editor_group_full_01/out")
    if (not old["all_reports_intervals_predictions_recomputed"]
            or any(old[k] != v for k, v in checked.items()) or job["git_sha"] != checked["training_snapshot"]):
        raise ValueError("completed full-training controller audit differs from the frozen artifacts")
    return json.loads((run / "comparison.json").read_text())


def submit(args, state, training, result):
    if command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot or command(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean unchanged pinned transfer snapshot required")
    request = args.out / "transfer_request.json"
    if request.exists():
        raise ValueError("prior submission intent requires reconciliation before another attempt")
    reference = next(j for j in state["jobs"] if j["run_id"] == TIMING_REFERENCE)
    if reference["state"] != "F" or reference.get("exit_status") != 0:
        raise ValueError("successful measured source-transfer reference required")
    seconds = transfer_seconds(reference["used_seconds"], training["used_seconds"], result)
    argv = transfer_argv(state["workspace"], args.exposed_data.name)
    write_json(request, {"snapshot": args.snapshot, "command": argv, "requested_seconds": seconds,
        "timing_reference": TIMING_REFERENCE, "reference_used_seconds": reference["used_seconds"],
        "training_used_seconds": training["used_seconds"], "head_metrics": result["performance"],
        "formula": "ceil10(1.25*(reference_used+training_used-sum(training_head_seconds)))", "no_accuracy_selection": True})
    remote = state["workspace"] + "/runs/" + TRANSFER
    ssh(state, shlex.join(["mkdir", "-p", remote]))
    ssh(state, shlex.join(["cp", "-n", training["remote_run"] + "/code.tar", remote + "/code.tar"]))
    wall = f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
    invoke(args.campaign, "submit", TRANSFER, "--queue", "standard", "--walltime", wall,
           "--phase", "frozen_execution_objective_exposed_transfer", "--", *argv)


def collect(args, job):
    invoke(args.campaign, "pull", TRANSFER)
    runs = args.campaign.parent / "runs"; run = runs / TRANSFER / "out"
    stderr = (run.parent / "job.err").read_text()
    if "Ran 5 tests" not in stderr or "\nOK\n" not in stderr or "skipped=" in stderr:
        raise ValueError("all five allocated contract/tensor checks must pass without skips")
    replay = run / "independent_transfer_audit_v1"
    if not replay.exists():
        audit(SimpleNamespace(run=run, training_run=runs / FULL / "out", numeric_data_dir=args.numeric_data,
            context_data_dir=args.context_data, index_run=runs / "editor_residual_full_01/out",
            group_run=runs / "editor_group_full_01/out", exposed_data=args.exposed_data, out=replay))
    checked = json.loads((replay / "audit.json").read_text())
    if not checked["all_checks_pass"] or checked["report_sha256"] != sha(run / "comparison.json"):
        raise ValueError("existing transfer audit is incomplete or changed")
    return json.loads((run / "comparison.json").read_text())


def log_run(args, job, result=None):
    marker = f"<!-- {POLICY}:{job['run_id']} -->"
    with args.logbook_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = args.logbook.read_text()
        if marker in before:
            return
        lines = [f"### {dt.datetime.now(dt.UTC).date()} — frozen objective transfer: {job['run_id']}", "", marker, "",
            (f"- Job **{job['job_id']}**, snapshot `{job['git_sha']}`, standard /one A100, "
            f"**{job['requested_seconds']} s requested /{job.get('used_seconds')} s used**, exit{job.get('exit_status')}.")]
        if result:
            for task, values in result["tasks"].items():
                for name in ARMS:
                    canonical = values["reports"][name]["slices"]["all"]["complete_edit"]
                    raw = values["execution_equivalence"][name]["verified_execution_union"]
                    fixed = values["execution_equivalence"][name + "_fixes"]["verified_execution_union"]
                    lines.append(f"- `{task}` /`{name}`: complete programs **{canonical}/720**, raw positive execution union **{raw}**, fixed union **{fixed}**.")
            lines.append("- All seven full freezes and actual validation replay pass; independent CPU reports/proofs reproduce. "
                         "Previously exposed development data only; no fitting, fresh confirmation or listening result. Interpretation/error review remains pending.")
        else:
            lines.append("- Allocation failed; outputs retained. No automatic retry or dependent submission.")
        header = "## Entries\n\n"
        if before.count(header) != 1:
            raise ValueError("one append-only owning logbook marker required")
        temporary = args.logbook.with_suffix(".execution_transfer.tmp")
        temporary.write_text(before.replace(header, header + "\n".join(lines) + "\n\n", 1))
        temporary.replace(args.logbook)


def tick(args):
    invoke(args.campaign, "poll")
    state = json.loads(args.campaign.read_text()); jobs = {j["run_id"]: j for j in state["jobs"]}
    training, transfer = jobs.get(FULL), jobs.get(TRANSFER)
    previous = json.loads((args.training_cycle / "status.json").read_text())
    config = json.loads((args.training_cycle / "config.json").read_text())
    if training and (training["command"] != full_argv(state["workspace"])
                     or training["git_sha"] != config["snapshot"] or training["phase"] != "positive_execution_supervision_full"):
        raise ValueError("only the existing fixed full objective run may precede transfer")
    for job in (training, transfer):
        if job and (job["queue"] != "standard" or job["ngpus"] != 1 or job["ncpus"] != 16):
            raise ValueError("declared standard single-GPU allocations required")
    if transfer and (transfer["git_sha"] != args.snapshot
            or transfer["command"] != transfer_argv(state["workspace"], args.exposed_data.name)
            or transfer["phase"] != "frozen_execution_objective_exposed_transfer"):
        raise ValueError("transfer differs from the pinned all-arm recipe")
    step = action(training, transfer, previous)
    if step == "audit_and_submit":
        submit(args, state, training, training_ready(args, training))
        return "transfer_submitted"
    if step == "finish":
        result = collect(args, transfer); log_run(args, transfer, result)
        return "complete_needs_review"
    if step.startswith("failed_"):
        if step == "failed_transfer":
            invoke(args.campaign, "pull", TRANSFER); log_run(args, transfer)
        return step + "_needs_review"
    return "waiting_" + (transfer or training or {}).get("state", "training_controller")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "numeric-data", "context-data", "exposed-data", "training-cycle", "logbook", "logbook-lock", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--snapshot", required=True); parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    for name in ("campaign", "numeric_data", "context_data", "exposed_data", "training_cycle", "logbook", "logbook_lock", "out"):
        setattr(args, name, getattr(args, name).resolve())
    if (args.logbook != args.campaign.parents[2] / "docs/LOGBOOK.md"
            or not args.logbook_lock.is_relative_to(args.campaign.parent)
            or not args.training_cycle.is_relative_to(args.campaign.parent)
            or command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot
            or sha(args.exposed_data / "manifest.json") != EXPOSED_SHA):
        raise ValueError("owning paths, exact exposed pack and pinned snapshot required")
    _, sources = load_tasks(args.numeric_data, args.context_data, 0, 0)
    config = {"policy": POLICY, "snapshot": args.snapshot, "campaign": str(args.campaign), "sources": sources,
        "training_cycle": str(args.training_cycle), "training_config_sha256": sha(args.training_cycle / "config.json"),
        "exposed_manifest_sha256": EXPOSED_SHA, "logbook": str(args.logbook), "logbook_lock": str(args.logbook_lock),
        "training": FULL, "transfer": TRANSFER, "poll_seconds": 45, "no_accuracy_selection": True, "no_automatic_retry": True}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out / "config.json").exists() and json.loads((args.out / "config.json").read_text()) != config:
            raise ValueError("immutable continuation configuration changed")
        write_json(args.out / "config.json", config)
        while True:
            try:
                if sha(args.training_cycle / "config.json") != config["training_config_sha256"]:
                    raise ValueError("upstream controller configuration changed")
                status = tick(args)
                result = {"at": dt.datetime.now(dt.UTC).isoformat(), "status": status,
                              "terminal": status.endswith("needs_review")}
            except subprocess.CalledProcessError as error:
                result = {"at": dt.datetime.now(dt.UTC).isoformat(), "transient_transport_error": str(error), "terminal": False}
            except Exception as error:
                write_json(args.out / "status.json", {"at": dt.datetime.now(dt.UTC).isoformat(),
                    "terminal": True, "needs_review": True, "error": repr(error)})
                raise
            write_json(args.out / "status.json", result); print(json.dumps(result), flush=True)
            if args.once or result["terminal"]:
                return
            time.sleep(45)


if __name__ == "__main__":
    main()
