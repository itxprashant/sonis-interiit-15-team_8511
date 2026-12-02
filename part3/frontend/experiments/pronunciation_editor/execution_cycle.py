"""Audit the declared seven-arm pilot, then run one unchanged full experiment."""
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

from eval.experiments.pronunciation_editor.execution_objective_report import comparisons
from eval.experiments.pronunciation_editor.execution_training_audit import (
    audit_training,
)
from frontend.experiments.retrieval_research.campaign import command, ssh, write_json
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .execution_targets import ARMS
from .program_residual import load_tasks
from .value_binding_cycle import invoke

POLICY = "positive_execution_compatibility_and_full_cycle_v1"
PILOT = "editor_execution_compat_01"
FULL = "editor_execution_full_01"


def action(pilot, full):
    if pilot.get("poll_error") or (full and full.get("poll_error")):
        return "wait"
    for job in (pilot, full):
        if job and (job["state"] == "submitting" or not job.get("job_id")):
            raise ValueError("ambiguous submission requires reconciliation, never duplication")
    if full:
        if pilot.get("exit_status") != 0 or pilot["state"] != "F":
            raise ValueError("full training requires completed successful compatibility")
        return ("finish" if full.get("exit_status") == 0 else "failed_full") if full["state"] == "F" else "wait"
    if pilot["state"] != "F":
        return "wait"
    return "audit_and_submit" if pilot.get("exit_status") == 0 else "failed_pilot"


def full_seconds(used, result):
    if not result["pilot_only"] or set(result["performance"]) != set(ARMS):
        raise ValueError("complete measured seven-arm compatibility required")
    heads = sum(p["seconds"] for p in result["performance"].values())
    if not math.isfinite(used) or not 0 < heads < used:
        raise ValueError("positive measured head and non-head walltimes required")
    scale = max(800 / 30, (2160 / 90) * (9 / 4))
    seconds = math.ceil(1.25 * (heads * scale + 2 * (used - heads)) / 10) * 10
    if not 60 <= seconds <= 96 * 3600:
        raise ValueError("measured request is outside the declared queue range")
    return seconds


def full_argv(workspace):
    return ["{python}", "-m", "frontend.experiments.pronunciation_editor.program_execution",
        "--index-run", workspace + "/runs/editor_residual_full_01/out",
        "--group-run", workspace + "/runs/editor_group_full_01/out",
        "--numeric-data-dir", workspace + "/data/mechanical_editor_v1",
        "--context-data-dir", workspace + "/data/context_order_v1", "--out", "{out}"]


def collect(args, job):
    write_json(args.out / "status.json", {"at": dt.datetime.now(dt.UTC).isoformat(),
        "status": "auditing_" + job["run_id"], "terminal": False})
    invoke(args.campaign, "pull", job["run_id"])
    runs = args.campaign.parent / "runs"; run = runs / job["run_id"] / "out"
    if job["run_id"] == PILOT:
        stderr = (run.parent / "job.err").read_text()
        if "Ran 10 tests" not in stderr or "\nOK\n" not in stderr:
            raise ValueError("all ten allocated compatibility tests must pass without skips")
    tasks, predictions, _, checked = audit_training(run, args.numeric_data, args.context_data,
        runs / "editor_residual_full_01/out", runs / "editor_group_full_01/out", allow_pilot=job["run_id"] == PILOT)
    result = json.loads((run / "comparison.json").read_text())
    output = run / "cycle_audit_v1"
    if not output.exists():
        replay = comparisons(tasks, predictions, output)
        if replay != result["tasks"] or any(sha(p) != sha(run / p.relative_to(output)) for p in output.rglob("*.jsonl")):
            raise ValueError("complete independent objective report replay differs")
        checked.update(all_reports_intervals_predictions_recomputed=True,
            auditor_sha256=sha(ROOT / "eval/experiments/pronunciation_editor/execution_training_audit.py"))
        write_json(output / "audit.json", checked)
    saved = json.loads((output / "audit.json").read_text())
    if (not saved["all_checks_pass"] or not saved["all_reports_intervals_predictions_recomputed"]
            or saved["bundle_sha256"] != sha(run / "frozen_heads.json")
            or saved["report_sha256"] != sha(run / "comparison.json")):
        raise ValueError("existing independent audit is incomplete or changed")
    return result


def log_run(args, job, result=None):
    marker = f"<!-- {POLICY}:{job['run_id']} -->"
    with args.logbook_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = args.logbook.read_text()
        if marker in before:
            return
        lines = [f"### {dt.datetime.now(dt.UTC).date()} — automatic execution-supervision record: {job['run_id']}",
            "", marker, "", (f"- Job **{job['job_id']}**, standard /one A100, snapshot `{job['git_sha']}`, "
            f"**{job['requested_seconds']} s requested /{job.get('used_seconds')} s used**, exit{job.get('exit_status')}.")]
        if result:
            for task, values in result["tasks"].items():
                for name in ARMS:
                    raw = values["reports"][name]["slices"]["all"]
                    union = values["execution_equivalence"][name]["verified_execution_union"]
                    fixed = values["execution_equivalence"][name + "_fixes"]
                    lines.append(f"- `{task}` /`{name}`: raw canonical **{raw['complete_edit']}/{raw['n']}**, "
                        f"raw positive union **{union}**, fixed canonical/positive union "
                        f"**{fixed['complete_program']}/{fixed['verified_execution_union']}**.")
            lines.append("- Complete independent source, supervision, schedule, selection and report replay passes. "
                "All seven arms retained. Compatibility accuracy does not choose an arm; full results remain selected "
                "development evidence. Interpretation, open-case documentation and any separate exposed transfer still require review.")
        else:
            lines.append("- Allocation failed; outputs retained. No automatic retry or dependent allocation.")
        header = "## Entries\n\n"
        if header not in before or args.logbook.read_text() != before:
            raise ValueError("owning append-only logbook changed concurrently")
        temp = args.logbook.with_suffix(".execution_cycle.tmp")
        temp.write_text(before.replace(header, header + "\n".join(lines) + "\n\n", 1)); temp.replace(args.logbook)


def submit_full(args, state, pilot, result):
    if command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot or command(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("clean unchanged pinned execution controller required")
    request = args.out / "full_request.json"
    if request.exists():
        raise ValueError("prior full submission intent requires reconciliation before any retry")
    seconds = full_seconds(pilot["used_seconds"], result)
    write_json(request, {"requested_seconds": seconds, "pilot_used_seconds": pilot["used_seconds"],
        "head_metrics": result["performance"], "margin": 1.25, "snapshot": args.snapshot,
        "formula": "ceil10(1.25*(pilot_heads*max(800/30,(2160/90)*(9/4))+2*(pilot_used-pilot_heads)))",
        "command": full_argv(state["workspace"]), "no_accuracy_selection": True})
    remote = state["workspace"] + "/runs/" + FULL
    ssh(state, shlex.join(["mkdir", "-p", remote]))
    ssh(state, shlex.join(["cp", "-n", pilot["remote_run"] + "/code.tar", remote + "/code.tar"]))
    wall = f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"
    invoke(args.campaign, "submit", FULL, "--queue", "standard", "--walltime", wall,
           "--phase", "positive_execution_supervision_full", "--", *full_argv(state["workspace"]))


def tick(args):
    invoke(args.campaign, "poll")
    state = json.loads(args.campaign.read_text()); jobs = {j["run_id"]: j for j in state["jobs"]}
    pilot, full = jobs[PILOT], jobs.get(FULL)
    declared = json.loads((args.campaign.parent / "diagnostics/execution_compat_submission_v1.json").read_text())
    if (pilot["command"] != declared["command"] or pilot["git_sha"] != declared["snapshot"]
            or pilot["phase"] != "positive_execution_supervision_compat"):
        raise ValueError("only the declared immutable compatibility run may advance")
    for job in (pilot, full):
        if job and (job["queue"] != "standard" or job["ngpus"] != 1):
            raise ValueError("declared standard one-GPU job required")
    if full and (full["command"] != full_argv(state["workspace"]) or full["phase"] != "positive_execution_supervision_full"
                 or full["git_sha"] != args.snapshot):
        raise ValueError("full allocation differs from the declared recipe/snapshot")
    step = action(pilot, full)
    if step == "audit_and_submit":
        result = collect(args, pilot); log_run(args, pilot, result); submit_full(args, state, pilot, result)
        return "full_submitted"
    if step == "finish":
        result = collect(args, full); log_run(args, full, result)
        return "full_complete_needs_review"
    if step.startswith("failed_"):
        job = full if step == "failed_full" else pilot
        invoke(args.campaign, "pull", job["run_id"]); log_run(args, job)
        return step + "_needs_review"
    return "waiting_" + (full or pilot)["state"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "numeric-data", "context-data", "logbook", "logbook-lock", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--snapshot", required=True); parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    for name in ("campaign", "numeric_data", "context_data", "logbook", "logbook_lock", "out"):
        setattr(args, name, getattr(args, name).resolve())
    if (args.logbook != args.campaign.parents[2] / "docs/LOGBOOK.md"
            or not args.logbook_lock.is_relative_to(args.campaign.parent)
            or command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot):
        raise ValueError("owning campaign/logbook lock and pinned snapshot required")
    _, sources = load_tasks(args.numeric_data, args.context_data, 0, 0)
    config = {"policy": POLICY, "snapshot": args.snapshot, "campaign": str(args.campaign),
        "logbook": str(args.logbook), "logbook_lock": str(args.logbook_lock), "sources": sources,
        "pilot": PILOT, "full": FULL, "poll_seconds": 45, "no_accuracy_selection": True, "no_automatic_retry": True,
        "exposed_transfer_submitted_by_this_controller": False}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (args.out / "config.json").exists() and json.loads((args.out / "config.json").read_text()) != config:
            raise ValueError("immutable continuation configuration changed")
        write_json(args.out / "config.json", config)
        while True:
            try:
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
