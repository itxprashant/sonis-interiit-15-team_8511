"""Finish both matched numeral-visibility controls as GPU slots free up."""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import io
import json
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from eval.experiments.pronunciation_editor.value_binding_report import score
from frontend.experiments.retrieval_research.campaign import command, ssh, write_json
from frontend.experiments.retrieval_research.campaign import main as campaign
from frontend.experiments.retrieval_research.llm import sha
from shared.paths import ROOT

from .program_confirm import verify_files
from .value_binding import MODEL_ROLES, load_prepared

POLICY = "two_exposed_value_binding_controls_v1"
RUNS = (("judge_qwen35", "editor_value4b_compat_01", "editor_value4b_full_01"),
        ("baseline", "editor_value_sarvam_compat_01", "editor_value_sarvam_full_01"))


def action(pilot, full):
    if pilot.get("poll_error") or (full and full.get("poll_error")):
        return "wait"
    if full is not None:
        if pilot["state"] != "F" or pilot.get("exit_status") not in (0, "0"):
            raise ValueError("a full allocation requires its completed successful pilot")
        if full["state"] == "submitting" or not full.get("job_id"):
            raise ValueError("ambiguous full submission requires reconciliation, never a duplicate")
        return ("finish" if full.get("exit_status") in (0, "0") else "failed") if full["state"] == "F" else "wait"
    if pilot["state"] != "F":
        return "wait"
    return "admit" if pilot.get("exit_status") in (0, "0") else "failed"


def full_seconds(used, metrics):
    seconds = metrics["seconds"]
    if (not metrics["complete"] or metrics["n"] != 300 or metrics["generated"] != 300
            or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (used, seconds))
            or not 0 < seconds <= used):
        raise ValueError("complete measured 300-request compatibility timing required")
    requested = max(60, math.ceil(1.25 * (24 * seconds + 2 * (used - seconds)) / 10) * 10)
    if requested > 96 * 3600:
        raise ValueError("measured request exceeds queue limit")
    return requested


def invoke(state, *args):
    before = sys.argv
    try:
        sys.argv = ["campaign", "--state", str(state), *args]
        with contextlib.redirect_stdout(io.StringIO()):
            campaign()
    finally:
        sys.argv = before


def frozen_job(job, role, data_sha):
    argv = job["command"]
    def option(name):
        return argv[argv.index(name)+1]
    if (job["phase"] not in ("exposed_value_binding_compatibility", "exposed_value_binding_full")
            or option("--model-role") != role or option("--data-sha") != data_sha
            or "frontend.experiments.pronunciation_editor.value_binding" not in argv
            or job["queue"] != "standard" or job["ngpus"] != 1):
        raise ValueError("only the declared same-model exposed-data allocation may continue")


def collect(args, job, data):
    invoke(args.campaign, "pull", job["run_id"])
    run = args.campaign.parent/"runs"/job["run_id"]/"out"
    scored = run/"scored"
    if not scored.exists():
        with contextlib.redirect_stdout(io.StringIO()):
            score(SimpleNamespace(data=data, run=run, out=scored))
    result = json.loads((scored/"comparison.json").read_text())
    if (result["prepared_manifest_sha256"] != sha(data/"manifest.json")
            or result["configuration_sha256"] != sha(run/"responses.config.json")
            or result["protocol_sha256"] != sha(run/"protocol.json")
            or result["responses_sha256"] != sha(run/"responses.jsonl")
            or result["errors_sha256"] != sha(scored/"errors.jsonl")
            or result["metrics"] != json.loads((run/"responses.metrics.json").read_text())):
        raise ValueError("existing scoring belongs to another complete run")
    for cohort, task in result["tasks"].items():
        verify_files(scored/cohort, {name+".jsonl":digest for name,digest in task["prediction_files"].items()})
    return result


def log_run(args, job, result=None):
    marker = f"<!-- {POLICY}:{job['run_id']} -->"
    with (args.out/"logbook.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = args.logbook.read_text()
        if marker in original:
            return
        date = dt.datetime.now(dt.UTC).date().isoformat()
        lines = [f"### {date} — automatic numeral-visibility record: {job['run_id']}", "", marker, "",
            (f"- Job **{job['job_id']}**, standard / one A100, snapshot `{job['git_sha']}`, "
            f"**{job['requested_seconds']} s requested / {job.get('used_seconds')} s used**, exit {job.get('exit_status')}.")]
        if result:
            pilot = result["pilot_only"]; metrics = result["metrics"]
            lines.append(f"- {'Compatibility only' if pilot else 'Complete exposed development control'}; "
                f"model asset `{result['model_role']}`, {metrics['loaded_parameters']:,} loaded parameters, "
                f"generation {metrics['seconds']:.3f} s, peak {metrics['peak_memory_bytes']/1e9:.3f} GB. "
                "Archive/source/request/model/configuration bindings pass the mechanical scorer.")
            for cohort, task in result["tasks"].items():
                for variant in ("surface", "masked"):
                    raw = task["reports"][variant]["slices"]["all"]["complete_edit"]
                    fixed = task["reports"][variant+"_fixes"]["slices"]["all"]["complete_edit"]
                    valid = task["valid_json"][variant]
                    lines.append(f"- `{cohort}` / `{variant}`: raw **{raw}/{task['rows']}**, "
                        f"shared fixes **{fixed}/{task['rows']}**, valid JSON **{valid}/{task['rows']}**.")
            lines.append("- Complete per-family/parent/source-block reports and predictions remain in "
                f"`runs/{job['run_id']}/out/scored`. No pilot-score selection, new fitting, fresh confirmation "
                "or listening claim. Interpretation and independent result review remain pending.")
        else:
            lines.append("- Allocation failed. Outputs are retained; this model does not automatically advance or retry.")
        entry = "\n".join(lines)+"\n\n"
        header = "## Entries\n\n"
        if header not in original:
            raise ValueError("append-only logbook insertion point missing")
        # Preserve every existing entry byte-for-byte and never commit from here.
        if args.logbook.read_text() != original:
            raise ValueError("logbook changed concurrently; retry without overwriting")
        tmp = args.logbook.with_suffix(".cycle.tmp")
        tmp.write_text(original.replace(header, header+entry, 1))
        tmp.replace(args.logbook)


def submit_full(args, state, role, pilot, run_id, result):
    if command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot:
        raise ValueError("controller snapshot changed")
    if command(["git", "status", "--porcelain"], cwd=ROOT):
        raise ValueError("controller worktree must remain clean")
    seconds = full_seconds(pilot["used_seconds"], result["metrics"])
    workspace = state["workspace"]; remote = workspace+"/runs/"+run_id
    ssh(state, shlex.join(["mkdir", "-p", remote]))
    ssh(state, shlex.join(["cp", "-n", pilot["remote_run"]+"/code.tar", remote+"/code.tar"]))
    argv = ["{python}", "-m", "frontend.experiments.pronunciation_editor.value_binding", "infer",
        "--data", workspace+"/data/"+args.full_data.name, "--data-sha", sha(args.full_data/"manifest.json"),
        "--model-role", role, "--pilot-config", pilot["remote_run"]+"/out/responses.config.json", "--out", "{out}"]
    wall = f"{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}"
    write_json(args.out/(run_id+"_request.json"), {"pilot": pilot["run_id"], "requested_seconds": seconds,
        "measured_pilot_wall_seconds": pilot["used_seconds"], "pilot_metrics": result["metrics"], "margin": 1.25,
        "formula": "ceil_to_10(1.25*(24*generation+2*(pilot_wall-generation)))", "no_accuracy_selection": True})
    invoke(args.campaign, "submit", run_id, "--queue", "standard", "--walltime", wall,
           "--phase", "exposed_value_binding_full", "--", *argv)


def tick(args):
    invoke(args.campaign, "poll")
    state = json.loads(args.campaign.read_text()); statuses = {}
    for role, pilot_name, full_name in RUNS:
        jobs = {j["run_id"]: j for j in state["jobs"]}
        pilot = jobs[pilot_name]; full = jobs.get(full_name)
        frozen_job(pilot, role, sha(args.pilot_data/"manifest.json"))
        if full:
            frozen_job(full, role, sha(args.full_data/"manifest.json"))
        step = action(pilot, full)
        if step == "admit":
            result = collect(args, pilot, args.pilot_data); log_run(args, pilot, result)
            submit_full(args, state, role, pilot, full_name, result)
            statuses[role] = "full_submitted"
        elif step == "finish":
            result = collect(args, full, args.full_data); log_run(args, full, result)
            statuses[role] = "complete_needs_review"
        elif step == "failed":
            failed = full or pilot
            invoke(args.campaign, "pull", failed["run_id"]); log_run(args, failed)
            statuses[role] = "failed_needs_review"
        else:
            active = full or pilot
            statuses[role] = "waiting_"+active["state"]
        state = json.loads(args.campaign.read_text())
    return statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "pilot-data", "full-data", "out", "logbook"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    for name in ("campaign", "pilot_data", "full_data", "out", "logbook"):
        setattr(args, name, getattr(args, name).resolve())
    if args.logbook != args.campaign.parents[2]/"docs/LOGBOOK.md":
        raise ValueError("only this campaign's owning logbook may be appended")
    if command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot:
        raise ValueError("declared controller snapshot required")
    pilot, _ = load_prepared(args.pilot_data); full, _ = load_prepared(args.full_data)
    if not pilot["pilot_only"] or full["pilot_only"] or tuple(full["prepared_models"]) != MODEL_ROLES:
        raise ValueError("exact preregistered pilot/full data required")
    cfg = {"policy": POLICY, "snapshot": args.snapshot, "campaign": str(args.campaign), "logbook": str(args.logbook),
        "pilot_manifest_sha256": sha(args.pilot_data/"manifest.json"), "full_manifest_sha256": sha(args.full_data/"manifest.json"),
        "runs": RUNS, "poll_seconds": 45, "no_accuracy_selection": True}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg_path = args.out/"config.json"
        if cfg_path.exists() and json.loads(cfg_path.read_text()) != json.loads(json.dumps(cfg)):
            raise ValueError("existing controller configuration changed")
        write_json(cfg_path, cfg)
        while True:
            try:
                statuses = tick(args)
                result = {"at": dt.datetime.now(dt.UTC).isoformat(), "statuses": statuses,
                    "terminal": all(s.endswith("needs_review") for s in statuses.values())}
            except subprocess.CalledProcessError as e:
                result = {"at": dt.datetime.now(dt.UTC).isoformat(), "transient_transport_error": str(e), "terminal": False}
            except Exception as e:
                write_json(args.out/"status.json", {"terminal": True, "needs_review": True, "error": repr(e)})
                raise
            write_json(args.out/"status.json", result); print(json.dumps(result), flush=True)
            if args.once or result["terminal"]:
                return
            time.sleep(45)


if __name__ == "__main__":
    main()
