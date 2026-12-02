"""GPU-hours ledger for the compute report (stdlib only; ``collect.sh`` calls ``jobs``, you call ``sum``).

    python3 ledger.py jobs RAW_JOBSTATUS_FILE... [--csv jobs.csv]      # jobstatus -x -f dumps -> jobs.csv (rows of jobs jobstatus no longer knows are kept)
    python3 ledger.py sum [--jobs jobs.csv] [--phases phases.csv]  # GPU-hours by phase

jobs.csv:   job_id,name,queue,ngpus,walltime_used,gpu_hours,state
phases.csv: job_id,phase,note,estimate[,gpu_hours]   (estimate 1: the hours are a hand estimate; gpu_hours is read only for a job
            that is not in jobs.csv, e.g. an old one jobstatus has forgotten)
GPU-hours = ngpus x walltime used (not the reserved walltime the account is billed for).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
JOB_FIELDS = ["job_id", "name", "queue", "ngpus", "walltime_used", "gpu_hours", "state"]


def parse_jobstatus(text: str) -> list[dict]:
    """``jobstatus -x -f`` output (one or more ``Job Id:`` blocks) -> one dict per job with the JOB_FIELDS"""
    jobs = []
    for block in re.split(r"^Job Id:\s*", text, flags=re.MULTILINE)[1:]:
        head, _, body = block.partition("\n")
        attrs, key = {}, None
        for line in body.splitlines():
            if line.startswith(("\t", "        ")) and key:                      # a wrapped value continues on an indented line
                attrs[key] += line.strip()
            elif " = " in line:
                key, _, val = line.strip().partition(" = ")
                attrs[key] = val
            else:
                key = None
        ngpus = attrs.get("Resource_List.ngpus") or str(_gpus_from_select(attrs.get("Resource_List.select", "")))
        wall = attrs.get("resources_used.walltime", "00:00:00")
        n = int(ngpus or 0)
        jobs.append({"job_id": head.strip(), "name": attrs.get("Job_Name", ""), "queue": attrs.get("queue", ""), "ngpus": n,
                         "walltime_used": wall, "gpu_hours": round(n * hours(wall), 4), "state": attrs.get("job_state", "")})
    return jobs


def _gpus_from_select(select: str) -> int:
    """``2:ncpus=16:ngpus=1:mem=8G+1:ncpus=4`` -> chunks x ngpus, summed"""
    total = 0
    for chunk in select.split("+"):
        parts = chunk.split(":")
        count = int(parts[0]) if parts and parts[0].isdigit() else 1
        m = re.search(r"ngpus=(\d+)", chunk)
        total += count * (int(m.group(1)) if m else 0)
    return total


def hours(wall: str) -> float:
    """HH:MM:SS (HH may exceed 24) -> hours"""
    try:
        h, m, s = (int(x) for x in wall.strip().split(":"))
    except ValueError:
        return 0.0
    return h + m / 60 + s / 3600


def key(job_id: str) -> str:
    """``12345.server01`` -> ``12345``"""
    return job_id.strip().split(".")[0]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_jobs(path: Path, jobs: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, JOB_FIELDS, lineterminator="\n")
        w.writeheader()
        for j in sorted(jobs, key=lambda j: int(re.sub(r"\D", "", key(j["job_id"])) or 0)):
            w.writerow({k: j[k] for k in JOB_FIELDS})


def update_jobs(csv_path: Path, new: list[dict]) -> list[dict]:
    """new rows win; rows of earlier collections that are not in ``new`` stay"""
    have = {key(r["job_id"]): r for r in read_csv(csv_path)}
    have.update({key(j["job_id"]): j for j in new})
    rows = list(have.values())
    write_jobs(csv_path, rows)
    return rows


def sum_by_phase(jobs: list[dict], phases: list[dict]) -> list[dict]:
    """-> per phase dict(phase, jobs, gpu_h, estimated_h, debug_h), phases in file order, then ``(unassigned)``"""
    by_job = {key(j["job_id"]): j for j in jobs}
    out, seen = {}, set()

    def add(phase, hrs, est, debug):
        r = out.setdefault(phase, {"phase": phase, "jobs": 0, "gpu_h": 0.0, "estimated_h": 0.0, "debug_h": 0.0})
        r["jobs"] += 1; r["gpu_h"] += hrs
        r["estimated_h"] += hrs if est else 0.0
        r["debug_h"] += hrs if debug else 0.0

    for p in phases:
        k = key(p["job_id"]); seen.add(k)
        est = str(p.get("estimate", "")).strip().lower() in ("1", "y", "yes", "true")
        j = by_job.get(k)
        if j is not None:
            add(p["phase"], float(j["gpu_hours"]), est, j["queue"] == "debug")
        elif (p.get("gpu_hours") or "").strip():
            add(p["phase"], float(p["gpu_hours"]), est, False)
        else:
            raise ValueError(f"job {p['job_id']} is in phases.csv, not in jobs.csv, and has no gpu_hours")
    for k, j in by_job.items():
        if k not in seen:
            add("(unassigned)", float(j["gpu_hours"]), False, j["queue"] == "debug")
    return list(out.values())


def render(rows: list[dict]) -> str:
    lines = [f"{'phase':<28}{'jobs':>6}{'GPU-h':>10}{'estimated':>11}{'debug':>8}"]
    for r in rows:
        lines.append(f"{r['phase']:<28}{r['jobs']:>6}{r['gpu_h']:>10.2f}{r['estimated_h']:>11.2f}{r['debug_h']:>8.2f}")
    lines.append(f"{'total':<28}{sum(r['jobs'] for r in rows):>6}{sum(r['gpu_h'] for r in rows):>10.2f}"
                 f"{sum(r['estimated_h'] for r in rows):>11.2f}{sum(r['debug_h'] for r in rows):>8.2f}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs"); j.add_argument("raw", nargs="+"); j.add_argument("--csv", default=str(HERE / "jobs.csv"))
    s = sub.add_parser("sum"); s.add_argument("--jobs", default=str(HERE / "jobs.csv")); s.add_argument("--phases", default=str(HERE / "phases.csv"))
    a = ap.parse_args(argv)
    if a.cmd == "jobs":
        new = [x for f in a.raw for x in parse_jobstatus(Path(f).read_text(encoding="utf-8", errors="replace"))]
        rows = update_jobs(Path(a.csv), new)
        print(f"{len(new)} jobs read, {len(rows)} in {a.csv}")
        return 0
    print(render(sum_by_phase(read_csv(Path(a.jobs)), read_csv(Path(a.phases)))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
