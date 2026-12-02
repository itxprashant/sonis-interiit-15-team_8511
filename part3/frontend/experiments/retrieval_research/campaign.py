"""Own-job submission, immutable snapshots, and conservative GPU-hour accounting.

python -m frontend.experiments.retrieval_research.campaign --help
All SSH arguments are quoted, credentials stay in SSH's configuration, and no
command computes on a login node. A failed/ambiguous submission stays reserved.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

from shared.paths import ROOT, outputs_for

STATE = outputs_for("retrieval_research") / "campaign.json"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "StrictHostKeyChecking=yes"]


def now():
    return dt.datetime.now(dt.UTC).isoformat()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, capture_output=True, **kwargs).stdout.strip()


def ssh(state, cmd):
    return command(SSH + [state["remote"], cmd])


def seconds(value):
    h, m, s = map(int, value.split(":"))
    return h * 3600 + m * 60 + s


def charged_hours(job):
    if job.get("state") == "F" and job.get("used_seconds") is not None:
        return job["ngpus"] * job["used_seconds"] / 3600
    return job["ngpus"] * job["requested_seconds"] / 3600


def remaining(state):
    budget = state["budget_gpu_hours"]
    return None if budget is None else budget - sum(charged_hours(j) for j in state["jobs"])


def set_budget(state, hours, reason):
    """Record an explicitly authorized budget change; None means no hour cap."""
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("an explicit authorization reason is required")
    if hours is not None and (not math.isfinite(hours) or hours <= 0):
        raise ValueError("budget must be positive and finite, or explicitly unlimited")
    previous = state["budget_gpu_hours"]
    state["budget_gpu_hours"] = hours
    state.setdefault("budget_history", []).append({"at": now(), "previous_hours": previous,
                                                       "new_hours": hours, "authorization": reason})


def reserve(state, run_id, walltime, queue, phase, argv):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,35}", run_id):
        raise ValueError("run id must be a short lowercase identifier")
    if any(j["run_id"] == run_id for j in state["jobs"]):
        raise ValueError("run id already exists; poll it before considering another run")
    duration = seconds(walltime)
    if duration <= 0 or queue not in ("debug", "standard", "high"):
        raise ValueError("positive walltime and debug/standard/high queue required")
    if queue == "debug" and duration > 1800:
        raise ValueError("debug is limited to a 30-minute smoke test")
    available = remaining(state)
    if available is not None and duration / 3600 > available + 1e-9:
        raise ValueError("submission would exceed the campaign GPU-hour cap")
    job = {"run_id": run_id, "state": "submitting", "phase": phase, "queue": queue,
               "ngpus": 1, "ncpus": 16, "requested_seconds": duration, "command": argv,
               "created_at": now(), "project": "PROJECT"}
    state["jobs"].append(job)
    return job


def reconcile(job, record):
    # Never replace a measured finished run with an absent scheduler record.
    job["state"] = record.get("job_state", job["state"])
    job["last_polled_at"] = now()
    job["scheduler_comment"] = record.get("comment", "")
    job.pop("poll_error", None)
    if record.get("queue"):
        job["scheduler_queue"] = record["queue"]
    if record.get("resources_used", {}).get("walltime"):
        job["used_seconds"] = seconds(record["resources_used"]["walltime"])
    if "Exit_status" in record:
        job["exit_status"] = record["Exit_status"]


def resume_source(state, run_id, state_path):
    source = next((j for j in state["jobs"] if j["run_id"] == run_id), None)
    if (source is None or source.get("state") != "F" or source.get("poll_error")
            or source.get("exit_status") in (None, 0, "0")):
        raise ValueError("resume requires a confirmed finished, unsuccessful source job")
    manifest = json.loads((state_path.parent / "runs" / run_id / "manifest.json").read_text())
    if (manifest["git_sha"] != source["git_sha"]
            or manifest["code_archive_sha256"] != source["code_archive_sha256"]
            or manifest["remote_workspace"] != state["workspace"]):
        raise ValueError("source snapshot or workspace does not match the recorded run")
    # Keep the original outputs and dataset versions while the new allocation
    # gets its own execution record. Its cwd/archive must also use the OLD code.
    argv = [s.replace("{out}", source["remote_run"] + "/out") for s in manifest["command"]]
    return source, manifest, argv


def submit(state, a, state_path):
    dirty = command(["git", "status", "--porcelain"], cwd=ROOT)
    if dirty:
        raise ValueError("commit the code first: cluster jobs use an immutable tracked snapshot")
    argv = a.command[1:] if a.command[:1] == ["--"] else a.command
    source = None
    assets = {"python": state["python"], "models": state["models"], "data": state.get("data", {})}
    if a.resume_of:
        if argv:
            raise ValueError("resume inherits the original command; do not supply a replacement")
        poll(state)
        write_json(state_path, state)
        source, original, argv = resume_source(state, a.resume_of, state_path)
        sha = original["git_sha"]
        assets = {k: original[k] for k in ("python", "models", "data")}
    else:
        sha = command(["git", "rev-parse", "HEAD"], cwd=ROOT)
    if not argv:
        raise ValueError("a command is required after --")
    job = reserve(state, a.run_id, a.walltime, a.queue, a.phase, argv)
    job["git_sha"] = sha
    if source:
        job.update(resume_of=source["run_id"], artifact_run=source.get("artifact_run", source["remote_run"]))
    run = state_path.parent / "runs" / a.run_id
    run.mkdir(parents=True, exist_ok=False)
    remote_run = f"{state['workspace']}/runs/{a.run_id}"
    job["remote_run"] = remote_run
    write_json(state_path, state)  # persisted before any remote side effect
    archive = run / "code.tar"
    command(["git", "archive", "--format=tar", "-o", str(archive), sha], cwd=ROOT)
    job["code_archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    if source and job["code_archive_sha256"] != source["code_archive_sha256"]:
        raise ValueError("resumed archive differs from the original; reservation retained for reconciliation")
    manifest = dict(job, **assets, seed=4, remote_workspace=state["workspace"])
    write_json(run / "manifest.json", manifest)
    q = shlex.quote
    ssh(state, f"mkdir -p {q(remote_run + '/code')} {q(remote_run + '/out')} {q(remote_run + '/cache')}")
    # A cluster-side seed archive may have the new archive's size and mtime.
    # Content checks are essential: rsync's default quick check can skip it.
    command(["rsync", "-a", "--checksum", "-e", shlex.join(SSH), str(archive), str(run / "manifest.json"),
             f"{state['remote']}:{q(remote_run)}/"])
    remote_digest = ssh(state, shlex.join(["sha256sum", remote_run + "/code.tar"])).split()[0]
    if remote_digest != job["code_archive_sha256"]:
        raise ValueError("remote code archive differs; refusing extraction and submission")
    job["uploaded_archive_sha256"] = remote_digest
    write_json(state_path, state)
    ssh(state, f"tar -xf {q(remote_run + '/code.tar')} -C {q(remote_run + '/code')}")
    launcher = """#!/bin/bash
set -euo pipefail
source /etc/profile.d/modules.sh
module load cuda/12.6
TASK_RUN=__RUN__
TASK_PYTHON=__PYTHON__
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TASK_RUN/code" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME="$TASK_RUN/cache" HF_HOME="$TASK_RUN/cache/hf"
export TORCH_HOME="$TASK_RUN/cache/torch" TORCH_EXTENSIONS_DIR="$TASK_RUN/cache/extensions"
export TRITON_CACHE_DIR="$TASK_RUN/cache/triton" CUDA_CACHE_PATH="$TASK_RUN/cache/cuda"
export VLLM_CACHE_ROOT="$TASK_RUN/cache/vllm" NUMBA_CACHE_DIR="$TASK_RUN/cache/numba"
export MPLCONFIGDIR="$TASK_RUN/cache/matplotlib" PYTHONPYCACHEPREFIX="$TASK_RUN/cache/pycache"
export TMPDIR="$TASK_RUN/cache/tmp"
mkdir -p "$TMPDIR"
export PATH="${TASK_PYTHON%/*}:$PATH"
cd "$TASK_RUN/code"
exec "$TASK_PYTHON" -u -m frontend.experiments.retrieval_research.run_job "$TASK_RUN/manifest.json"
""".replace("__RUN__", q(remote_run)).replace("__PYTHON__", q(assets["python"]))
    (run / "job.sh").write_text(launcher, encoding="utf-8")
    command(["rsync", "-a", "-e", shlex.join(SSH), str(run / "job.sh"), f"{state['remote']}:{q(remote_run)}/"])
    name = "p3r_" + a.run_id
    job["job_name"] = name
    write_json(state_path, state)
    select = "select=1:ncpus=16:ngpus=1:mem=96gb" + (f":host={a.host}" if getattr(a, "host", None) else "")
    if getattr(a, "host", None):
        job["host"] = a.host                               # pinned (a node's GPU faulted: ps_optional, 26 Nov 2026)
    args = ["submit", "-q", a.queue, "-P", "PROJECT", "-N", name,
            "-l", select, "-l", "walltime=" + a.walltime,
            "-o", remote_run + "/job.out", "-e", remote_run + "/job.err", remote_run + "/job.sh"]
    reply = ssh(state, "bash -lc " + q(shlex.join(args)))
    if not re.fullmatch(r"\d+(?:\.[\w.-]+)?", reply):
        job["submission_reply"] = reply
        write_json(state_path, state)
        raise ValueError("ambiguous submission: reservation retained; reconcile by batch job name")
    job["job_id"], job["state"] = reply, "Q"
    write_json(state_path, state)
    print(json.dumps(job, indent=2))


def poll(state):
    for j in state["jobs"]:
        if not j.get("job_id") or j["state"] == "F":
            continue
        query = shlex.join(["jobstatus", "-xf", "-F", "json", j["job_id"]])
        try:
            result = json.loads(ssh(state, "bash -lc " + shlex.quote(query)))
            rec = result.get("Jobs", {}).get(j["job_id"])
            if rec:
                reconcile(j, rec)
            else:
                j["poll_error"] = "scheduler record absent; reservation retained"
        except (subprocess.CalledProcessError, ValueError) as e:
            j["poll_error"] = str(e)


def move_queue(state, run_id, queue):
    """Move only a confirmed queued campaign job; preserve its reservation."""
    job = next((j for j in state["jobs"] if j["run_id"] == run_id), None)
    if job is None or not job.get("job_id"):
        raise ValueError("run has no owned scheduler job")
    poll(state)
    if job["state"] != "Q" or job.get("poll_error"):
        raise ValueError("queue move requires a freshly confirmed queued job")
    if queue == "debug" and job["requested_seconds"] > 1800:
        raise ValueError("debug walltime limit exceeded")
    if queue == job["queue"]:
        return
    ssh(state, "bash -lc " + shlex.quote(shlex.join(["jobmove", queue, job["job_id"]])))
    job.setdefault("queue_events", []).append({"at": now(), "previous": job["queue"], "queue": queue})
    job["queue"] = queue
    poll(state)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, default=STATE)
    sub = p.add_subparsers(dest="mode", required=True)
    init = sub.add_parser("init")
    init.add_argument("--remote", required=True)
    init.add_argument("--workspace", required=True)
    init.add_argument("--python", required=True)
    init.add_argument("--assets", type=Path, required=True, help="local JSON with models/data paths; no secrets")
    init.add_argument("--budget", type=float, default=24)
    s = sub.add_parser("submit")
    s.add_argument("run_id")
    s.add_argument("--queue", choices=("debug", "standard", "high"), required=True)   # high: user-approved 29 Nov (cost factor 2.5)
    s.add_argument("--walltime", required=True)
    s.add_argument("--phase", required=True)
    s.add_argument("--resume-of", help="continue a finished failed run using its exact snapshot, command and outputs")
    s.add_argument("--host", help="pin the job to one compute node (e.g. to avoid a node whose GPU faults)")
    sub.add_parser("poll")
    sub.add_parser("status")
    pull = sub.add_parser("pull")
    pull.add_argument("run_id")
    move = sub.add_parser("move-queue")
    move.add_argument("run_id")
    move.add_argument("--queue", choices=("debug", "standard", "high"), required=True)
    budget = sub.add_parser("budget", help="record an explicitly user-authorized budget change")
    limits = budget.add_mutually_exclusive_group(required=True)
    limits.add_argument("--unlimited", action="store_true")
    limits.add_argument("--hours", type=float)
    budget.add_argument("--reason", required=True)
    args = sys.argv[1:]
    runner = []
    if "--" in args:
        at = args.index("--")
        args, runner = args[:at], args[at + 1:]
    a = p.parse_args(args)
    a.state = a.state.resolve()
    a.command = runner
    a.state.parent.mkdir(parents=True, exist_ok=True)
    with a.state.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.mode == "init":
            if a.state.exists():
                raise SystemExit("campaign already exists")
            assets = json.loads(a.assets.read_text())
            state = dict(version=1, created_at=now(), remote=a.remote, workspace=a.workspace,
                         python=a.python, budget_gpu_hours=a.budget, jobs=[], **assets)
            write_json(a.state, state)
        else:
            state = json.loads(a.state.read_text())
            if a.mode == "submit":
                submit(state, a, a.state)
            elif a.mode == "budget":
                set_budget(state, None if a.unlimited else a.hours, a.reason)
                write_json(a.state, state)
            elif a.mode == "poll":
                poll(state)
                write_json(a.state, state)
            elif a.mode == "move-queue":
                move_queue(state, a.run_id, a.queue)
                write_json(a.state, state)
            elif a.mode == "pull":
                j = next(j for j in state["jobs"] if j["run_id"] == a.run_id)
                dest = a.state.parent / "runs" / a.run_id
                command(["rsync", "-a", "-e", shlex.join(SSH), "--exclude=code", "--exclude=code.tar", "--exclude=cache",
                         f"{state['remote']}:{shlex.quote(j['remote_run'])}/", str(dest) + "/"])
        available = remaining(state)
        print(json.dumps({"budget": state["budget_gpu_hours"],
                              "remaining_reserved_gpu_hours": None if available is None else round(available, 4),
                              "accounted_gpu_hours": round(sum(charged_hours(j) for j in state["jobs"]), 4),
                              "jobs": [{k: j.get(k) for k in ("run_id", "job_id", "state", "used_seconds", "exit_status")} for j in state["jobs"]]}, indent=2))


if __name__ == "__main__":
    main()
