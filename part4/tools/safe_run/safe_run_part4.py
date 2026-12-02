#!/usr/bin/env python3
"""Run the frozen Part 4 system on the released inputs safely. It changes no frozen code; it only wraps the documented
commands (scoring.pool_manifests and scoring.make_part4_outputs) with three guards:

  1. ENCODING. Copies the released part4/ folder to a neutral work folder and rewrites every team manifest CSV that
     is not UTF-8 (UTF-16 with or without BOM, UTF-8 with BOM, cp1252 as a last resort) as plain UTF-8. The frozen pooler
     silently skips a team whose manifest it cannot read as UTF-8; that team's clips would get no outputs.
  2. COMPLETENESS. After pooling, every team folder in the release that holds a CSV must appear in the pool report
     (our own team excepted). Otherwise it stops before any scoring.
  3. NO IDENTIFYING PATHS. Release copy, pooled manifest and outputs all live under the neutral work folder, so a clip
     that fails to load can only be logged with a path like /tmp/p4run/... After the run, it scans every file of
     outputs.zip for /home, /scratch, /flash, /Users, /mnt, /data and the user's name; any hit stops the run with exit 1,
     BEFORE you copy or hash anything.

Usage (from anywhere; Linux or macOS):
  python3 safe_run_part4.py --repo <path to the part4 folder of the frozen code> \
      --release <released inputs folder that holds one folder per team> --seed <released seed> \
      --code_commit <freeze commit> [--own_team 8511] [--work /tmp/p4run] \
      [--core_python <part4>/.venv/bin/python] [--pron_python <part4>/pronunciation/.venv/bin/python]
Result: <work>/out/part4/{system,baseline}/ (copy this folder to outputs/part4/ of the team outputs) and
<work>/out/outputs.zip + outputs_hash.txt (Part-4-only; NOT for the team zip). A log is written to <work>/safe_run.log.
"""
import argparse
import csv
import getpass
import io
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ANSWERS = "answers"


def log(msg, fh):
    print(msg, flush=True)
    fh.write(msg + "\n")
    fh.flush()


def decode(raw: bytes):
    """-> (text, encoding name) or (None, None)."""
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16 (BOM)"
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8"), "utf-8 with BOM"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass
    if raw[:200].count(b"\x00") > 20:          # UTF-16 without a BOM: every other byte is 0 for ASCII text
        for enc in ("utf-16-le", "utf-16-be"):
            try:
                t = raw.decode(enc)
                if "clip_id" in t[:500]:
                    return t, enc
            except UnicodeDecodeError:
                pass
    try:
        return raw.decode("cp1252"), "cp1252 (Indic text cannot be in cp1252: check this team by eye)"
    except UnicodeDecodeError:
        return None, None


def normalise_csvs(team_dir: Path, fh) -> list[str]:
    notes = []
    for p in sorted(team_dir.rglob("*.csv")):
        if ANSWERS in {q.lower() for q in p.relative_to(team_dir).parts[:-1]}:
            continue
        raw = p.read_bytes()
        text, enc = decode(raw)
        if text is None:
            notes.append(f"UNREADABLE {p.relative_to(team_dir.parent)}")
            continue
        if enc != "utf-8":                       # plain UTF-8 files are left byte for byte as released
            p.write_text(text.replace("\r\n", "\n").replace("\r", "\n"), encoding="utf-8", newline="")
            notes.append(f"rewrote {p.relative_to(team_dir.parent)} from {enc} to utf-8")
    return notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="the part4 folder of the frozen code")
    ap.add_argument("--release", required=True, help="the released Part 4 inputs: one folder per team")
    ap.add_argument("--seed", required=True)
    ap.add_argument("--code_commit", required=True)
    ap.add_argument("--own_team", default="8511")
    ap.add_argument("--work", default="/tmp/p4run")
    ap.add_argument("--core_python")
    ap.add_argument("--pron_python")
    a = ap.parse_args()

    repo = Path(a.repo).resolve()
    release = Path(a.release).resolve()
    work = Path(a.work)
    core = a.core_python or str(repo / ".venv/bin/python")
    pron = a.pron_python or str(repo / "pronunciation/.venv/bin/python")
    if work.exists():
        sys.exit(f"{work} exists: remove it or pass another --work (a neutral path such as /tmp/p4run)")
    work.mkdir(parents=True)
    fh = open(work / "safe_run.log", "w", encoding="utf-8")

    # 1. copy the release to the neutral folder and make every manifest UTF-8
    rel = work / "release"
    shutil.copytree(release, rel)
    teams_on_disk = sorted(d.name for d in rel.iterdir()
                           if d.is_dir() and d.name.lower() != ANSWERS and any(d.rglob("*.csv")))
    log(f"[safe_run] release copied to {rel}: {len(teams_on_disk)} team folders with CSVs: {', '.join(teams_on_disk)}", fh)
    unreadable = []
    for t in teams_on_disk:
        for n in normalise_csvs(rel / t, fh):
            log(f"[safe_run]   {n}", fh)
            if n.startswith("UNREADABLE"):
                unreadable.append(n)
    if unreadable:
        log("[safe_run] STOP: a manifest could not be decoded; open it and convert it by hand, then rerun", fh)
        sys.exit(1)

    # 2. pool and check that every team made it
    pool_dir = work / "pool"
    pool_dir.mkdir()
    r = subprocess.run([core, "-m", "scoring.pool_manifests", "--inputs", str(rel), "--own_team", a.own_team,
                        "--out", str(pool_dir / "manifest.csv"), "--report", str(pool_dir / "pool_report.json")],
                       cwd=repo, capture_output=True, text=True)
    fh.write(r.stdout + r.stderr)
    if r.returncode != 0:
        log(f"[safe_run] STOP: pool_manifests failed:\n{r.stderr[-2000:]}", fh)
        sys.exit(1)
    pooled = set()
    with open(pool_dir / "manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pooled.add(row["clip_id"].split("/", 1)[0])
    expected = {t for t in teams_on_disk if t != a.own_team}
    missing = sorted(expected - pooled)
    log(f"[safe_run] pooled teams: {', '.join(sorted(pooled))}; expected: {', '.join(sorted(expected))}", fh)
    if missing:
        log(f"[safe_run] STOP: these team folders have CSVs but no pooled clips: {', '.join(missing)}. "
            "Open their folders: is the manifest there, with clip_id and audio_path columns?", fh)
        sys.exit(1)
    log(f"[safe_run] {r.stdout.strip().splitlines()[-1]}", fh)

    # 3. run the frozen system and baselines, offline, everything under the neutral folder
    out = work / "out"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
    cmd = [core, "-m", "scoring.make_part4_outputs", "--input_manifest", str(pool_dir / "manifest.csv"),
           "--seed", str(a.seed), "--output_dir", str(out / "part4"), "--zip", str(out / "outputs.zip"),
           "--pron_python", pron, "--code_commit", a.code_commit, "--no_lock"]
    log("[safe_run] running: " + " ".join(cmd), fh)
    with open(work / "make_part4_outputs.log", "w", encoding="utf-8") as lf:
        r = subprocess.run(cmd, cwd=repo, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log(f"[safe_run] STOP: make_part4_outputs exited {r.returncode}; see {work / 'make_part4_outputs.log'}", fh)
        sys.exit(1)

    # 4. scan everything that goes into outputs for identifying paths
    user = re.escape(getpass.getuser())
    pat = re.compile(rf"(/home/|/scratch/|/flash/|/Users/|/mnt/|/data/|/gpfs/|/lustre/|\b{user}\b)", re.I)
    hits = []
    with zipfile.ZipFile(out / "outputs.zip") as z:
        for name in z.namelist():
            for i, line in enumerate(io.TextIOWrapper(z.open(name), encoding="utf-8", errors="replace"), 1):
                if pat.search(line):
                    hits.append(f"outputs.zip:{name}:{i}: {line.strip()[:160]}")
    for p in (out / "part4").rglob("*"):
        if p.is_file() and "logs" not in p.parts:
            for i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pat.search(line):
                    hits.append(f"{p.relative_to(out)}:{i}: {line.strip()[:160]}")
    if hits:
        for h in hits[:30]:
            log(f"[safe_run]   PATH {h}", fh)
        log(f"[safe_run] STOP: {len(hits)} lines carry an identifying path. Do NOT copy or hash these outputs; rerun with "
            "--work under a neutral path (the release must not be reached through a home folder).", fh)
        sys.exit(1)

    neutral = sum(1 for p in (out / "part4").rglob("*") if p.is_file() and "logs" not in p.parts
                  and str(work) in p.read_text(encoding="utf-8", errors="replace"))
    log(f"[safe_run] path scan: clean ({neutral} output files mention only the neutral work folder {work})", fh)
    log(f"[safe_run] DONE. Copy {out / 'part4'} to outputs/part4/ of the team outputs (leave logs/ out, as the packer does).", fh)


if __name__ == "__main__":
    main()
