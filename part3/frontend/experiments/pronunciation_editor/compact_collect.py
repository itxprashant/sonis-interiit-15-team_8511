"""Collect exactly one existing frozen-head compression allocation; never submit."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import time
from pathlib import Path

from eval.experiments.pronunciation_editor.compact_report import audit
from frontend.experiments.retrieval_research.campaign import command, write_json
from shared.paths import ROOT

from .compact_inputs import arguments
from .value_binding_cycle import invoke

RUN = "editor_compact_replay_01"
SNAPSHOT = "04a9d14f92f341787bef93d64d012dd59bf9b466"
ARCHIVE = "2ab827d4944d6a159fe3030c1be0d5ca94d998900edd0b77195d721aa95f142a"
POLICY = "single_frozen_compression_collection_v1"


def action(job):
    if (job["run_id"] != RUN or job["git_sha"] != SNAPSHOT or job["code_archive_sha256"] != ARCHIVE
            or job["phase"] != "frozen_wide_head_rank7_compression_replay"
            or job["queue"] != "standard" or job["ngpus"] != 1 or job["requested_seconds"] != 170):
        raise ValueError("only the one predeclared compression allocation may be collected")
    if job["state"] == "submitting" or not job.get("job_id"):
        raise ValueError("ambiguous submission requires reconciliation, never another allocation")
    if job.get("poll_error") or job["state"] != "F":
        return "wait"
    return "collect" if job.get("exit_status") == 0 else "failed"


def log_result(args, job, report=None):
    marker = f"<!-- {POLICY}:{RUN} -->"
    with args.logbook_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = args.logbook.read_text()
        if marker in before:
            return
        lines = [f"### {dt.datetime.now(dt.UTC).date()} — automatic frozen-head compression record", "", marker, "",
            (f"- Job **{job['job_id']}**, standard /one A100, snapshot `{job['git_sha']}`, "
            f"**{job['requested_seconds']} s requested /{job.get('used_seconds')} s used**, exit{job.get('exit_status')}.")]
        if report:
            total = report["comparison"]["all"]
            lines.extend([(f"- All **{total['n']}** paired decisions retained: **{total['choices_changed']}** changed edits; "
                f"maximum COPY-relative logit drift **{total['max_relative_logit_difference']!r}**. "
                f"Predeclared replay admission: **{report['comparison']['admission']}**."),
                ("- All three original/augmentation/consistency heads shrink from1,313,547 to35,928 stored parameters. "
                "Complete original-reference replay and independent CPU decision/execution/drift audit pass."),
                ("- No fitting, fresh examples or backbone reload. This is a head representation diagnostic, "
                "not an accuracy gain, end-to-end speedup or deployment change. Interpretation remains to review.")])
        else:
            lines.append("- Allocation failed; partial artifacts retained. No automatic retry or dependent submission.")
        entry = "\n".join(lines) + "\n\n"
        after = before.replace("## Entries\n\n", "## Entries\n\n" + entry, 1)
        if after == before or after.replace(entry, "", 1) != before:
            raise ValueError("append-only owning logbook marker required")
        temporary = args.logbook.with_suffix(".compact_collect.tmp")
        temporary.write_text(after); temporary.replace(args.logbook)


def tick(args):
    invoke(args.campaign, "poll")
    state = json.loads(args.campaign.read_text())
    jobs = [j for j in state["jobs"] if j["run_id"] == RUN]
    if len(jobs) != 1:
        raise ValueError("exactly one already-submitted compression run required")
    job = jobs[0]; next_action = action(job)
    if next_action == "wait":
        return "waiting_" + job["state"], False
    invoke(args.campaign, "pull", RUN)
    if next_action == "failed":
        log_result(args, job)
        return "allocation_failed_needs_review", True
    run = args.campaign.parent / "runs" / RUN / "out"
    checked = audit(run, args)
    path = run / "independent_compression_audit_v1.json"
    if path.exists() and json.loads(path.read_text()) != checked:
        raise ValueError("existing independent compression audit changed")
    if not path.exists():
        write_json(path, checked)
    log_result(args, job, json.loads((run / "report.json").read_text()))
    return "complete_needs_review", True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    for name in ("campaign", "logbook", "logbook-lock", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=45)
    args = parser.parse_args()
    if (not 15 <= args.poll_seconds <= 60 or command(["git", "rev-parse", "HEAD"], cwd=ROOT) != args.snapshot
            or command(["git", "status", "--porcelain"], cwd=ROOT)):
        raise ValueError("clean pinned collector worktree and bounded poll interval required")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                status, terminal = tick(args)
                record = {"at": dt.datetime.now(dt.UTC).isoformat(), "status": status, "terminal": terminal}
            except Exception as error:
                record = {"at": dt.datetime.now(dt.UTC).isoformat(), "status": "collection_failed_needs_review",
                              "terminal": True, "error": repr(error)}
                write_json(args.out / "status.json", record)
                raise
            write_json(args.out / "status.json", record)
            print(json.dumps(record), flush=True)
            if terminal or args.once:
                return
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
