"""Execute one frozen manifest on a compute node, recording failures as well as successes."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from .campaign import now, write_json


def verify_snapshot(run, expected):
    archive_path = run / "code.tar"
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError("allocated code archive differs from the submitted manifest")
    root = (run / "code").resolve()
    checked = 0
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            if member.isdir():
                continue
            target = root / member.name
            if not target.parent.resolve().is_relative_to(root):
                raise ValueError("archive source path escapes its owned code directory")
            if member.issym():
                if not target.is_symlink() or os.readlink(target) != member.linkname:
                    raise ValueError("extracted source symlink differs: " + member.name)
            elif member.isfile():
                if (target.is_symlink() or not target.is_file()
                        or hashlib.sha256(target.read_bytes()).digest()
                        != hashlib.sha256(archive.extractfile(member).read()).digest()):
                    raise ValueError("extracted source differs: " + member.name)
            else:
                raise ValueError("unsupported code archive member: " + member.name)
            checked += 1
    if not checked:
        raise ValueError("nonempty extracted source snapshot required")
    return {"snapshot_verified": True, "archive_sha256": digest, "verified_source_files": checked}


def main():
    path = Path(sys.argv[1]).resolve()
    run = path.parent
    m = json.loads(path.read_text())
    if not os.environ.get("JOB_ID") or socket.gethostname().startswith("login"):
        raise SystemExit("GPU jobs must run inside a batch compute allocation")
    env = dict(os.environ, RESEARCH_MANIFEST=str(path), RESEARCH_OUT=str(run / "out"))
    cmd = [sys.executable if x == "{python}" else x.replace("{out}", str(run / "out")) for x in m["command"]]
    start = time.monotonic()
    record = {"started_at": now(), "hostname": socket.gethostname(), "job_id": os.environ["JOB_ID"],
                  "command": cmd, "git_sha": m["git_sha"], "seed": m["seed"], "snapshot_verified": False}
    write_json(run / "execution.json", record)
    try:
        record.update(verify_snapshot(run, m["code_archive_sha256"]))
        write_json(run / "execution.json", record)
        print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)
        result = subprocess.run(cmd, env=env, check=False)
        record["exit_status"] = result.returncode
    except BaseException as e:
        record.update(exit_status=1, error=f"{type(e).__name__}: {e}")
        raise
    finally:
        record.update(finished_at=now(), elapsed_seconds=round(time.monotonic() - start, 3))
        write_json(run / "execution.json", record)
    raise SystemExit(record["exit_status"])


if __name__ == "__main__":
    main()
