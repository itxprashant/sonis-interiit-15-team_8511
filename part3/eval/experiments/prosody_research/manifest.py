"""Pin the results of the pulled runs: what was asked, by which code, and the SHA-256 of every result table.

    python -m eval.experiments.prosody_research.manifest outputs/prosody_research            # writes results_manifest.json
    python -m eval.experiments.prosody_research.manifest outputs/prosody_research --check    # compare, change nothing

The audio stays out of git (a team member's cloned voice). ``results_manifest.json`` is the committed pointer to it:
per run the job id, the snapshot, the request table's digests, the hash of each JSONL / CSV result and one hash over
the names and recorded SHA-256 of all its clips (``tts.jsonl`` holds the per-clip hashes the job computed on the cluster).
``frozen_tables.json`` is rewritten from the same runs: the request tables that must never change again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from eval.experiments.prosody_research import design as D

HERE = Path(__file__).parent
RESULTS = ("requests.jsonl", "cases.json", "bind.json", "tts.jsonl", "compose.jsonl", "align.jsonl", "asr.jsonl", "f0.jsonl", "report.json",
           "natural_ta.jsonl", "natural_hi.jsonl", "measures/clips.csv", "measures/boundaries.csv", "measures/asr.csv", "measures/f0.csv",
           "measures/contrasts.json", "measures/pooled.json", "measures/validation.json", "speaker.jsonl", "speaker_prompts.json", "whisper.jsonl",
           "own_pause.json")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clips_digest(out: Path) -> dict | None:
    """One hash over (clip id, the SHA-256 the job recorded for its waveform), and how many of the files are here and
    match."""
    path = out / "tts.jsonl"
    if not path.exists():
        return None
    rows = sorted((json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()), key=lambda r: r["id"])
    listed = hashlib.sha256("".join(f"{r['id']} {r['wav_sha256']}\n" for r in rows).encode()).hexdigest()
    here = [r for r in rows if (out / "wav" / f"{r['id']}.wav").exists()]
    good = sum(sha(out / "wav" / f"{r['id']}.wav") == r["wav_sha256"] for r in here)
    return {"clips": len(rows), "sha256": listed, "wav_present": len(here), "wav_matching": good}


def build(root: Path) -> tuple[dict, dict]:
    ledger = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    runs, tables = {}, {}
    for job in ledger["jobs"]:
        out = root / "runs" / job["run_id"] / "out"
        # an interrupted submission has no job id and no archive; it stays listed, as it stays reserved in the ledger
        entry = {"job_id": job.get("job_id"), "state": job.get("state"), "queue": job["queue"], "phase": job["phase"], "git_sha": job.get("git_sha"),
                     "exit_status": job.get("exit_status"), "used_seconds": job.get("used_seconds"), "requested_seconds": job["requested_seconds"],
                     "code_archive_sha256": job.get("code_archive_sha256"), "command": job["command"]}
        if job.get("requested_host"):
            entry["requested_host"] = job["requested_host"]
        if job.get("resume_of"):                                   # a resumed job writes into the run it continues
            entry["resume_of"] = job["resume_of"]
        resumed = [j["run_id"] for j in ledger["jobs"] if j.get("resume_of") == job["run_id"]]
        if resumed:
            entry["resumed_by"] = resumed
        if (out / "report.json").exists():
            report = json.loads((out / "report.json").read_text(encoding="utf-8"))
            entry.update(design=report.get("design"), requests=report.get("requests"), requests_sha256=report.get("requests_sha256"),
                         cases_sha256=report.get("cases_sha256"), complete=report.get("complete"))
        entry["files"] = {name: sha(out / name) for name in RESULTS if (out / name).exists()}
        clips = clips_digest(out)
        if clips:
            entry["audio"] = clips
        runs[job["run_id"]] = entry
        if (out / "requests.jsonl").exists() and entry.get("design") in D.DESIGNS:
            rows = [json.loads(l) for l in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            if D.digest(rows) != entry["requests_sha256"]:
                raise SystemExit(f"{job['run_id']}: requests.jsonl does not have the digest its job recorded")
            if not entry.get("complete"):
                continue                                           # a table is frozen by a run that finished (itself or resumed)
            tables[entry["design"]] = {"run": job["run_id"], "job_id": job["job_id"], "git_sha": job["git_sha"], "requests": len(rows),
                                           "requests_sha256": entry["requests_sha256"], "effective_sha256": D.effective_digest(rows)}
    return runs, tables


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    runs, tables = build(a.root)
    text = {"results_manifest.json": json.dumps(runs, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            "frozen_tables.json": json.dumps(tables, indent=1, sort_keys=True) + "\n"}
    if a.check:
        bad = [name for name, body in text.items() if not (HERE / name).exists() or (HERE / name).read_text(encoding="utf-8") != body]
        print(json.dumps({"runs": len(runs), "differ": bad}, indent=1))
        raise SystemExit(1 if bad else 0)
    for name, body in text.items():
        (HERE / name).write_text(body, encoding="utf-8")
    print(json.dumps({r: {"design": e.get("design"), "files": len(e["files"]), "audio": e.get("audio")} for r, e in runs.items()}, indent=1))


if __name__ == "__main__":
    main()
