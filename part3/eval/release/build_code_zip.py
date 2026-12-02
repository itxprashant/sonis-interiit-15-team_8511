"""Build code.zip: a curated `git archive` of the frozen commit.

    python -m eval.release.build_code_zip [--ref HEAD] [--out code.zip] [--list]   # the frozen commit: the one named at the top of the team freeze.txt

The pathspecs come from `eval/release/subset.txt` (read from the working tree).
Nothing is uploaded; the zip stays local.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBSET = Path(__file__).with_name("subset.txt")


def pathspecs(subset: Path = SUBSET) -> list[str]:
    """One pathspec per line; `#` starts a comment; blank lines are skipped."""
    out = []
    for line in subset.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def _git(*args: str, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=text, check=False)


def ref_exists(ref: str) -> bool:
    return _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode == 0


def specs_at(ref: str) -> list[str]:
    """The pathspecs, minus plain paths that do not exist at `ref` (git archive would fail on them)."""
    keep = []
    for s in pathspecs():
        if s.startswith(":") or _git("ls-tree", "--name-only", ref, "--", s).stdout.strip():
            keep.append(s)
    return keep


def archive_bytes(ref: str, fmt: str = "zip") -> bytes:
    p = _git("archive", f"--format={fmt}", ref, "--", *specs_at(ref), text=False)
    if p.returncode:
        raise RuntimeError(p.stderr.decode("utf-8", "replace").strip())
    return p.stdout


def files_at(ref: str) -> list[str]:
    """The files the zip would hold, sorted."""
    with tarfile.open(fileobj=io.BytesIO(archive_bytes(ref, "tar"))) as tf:
        return sorted(m.name for m in tf.getmembers() if m.isfile())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--out", default="code.zip")
    ap.add_argument("--list", action="store_true", help="print the files, write nothing")
    a = ap.parse_args(argv)
    if not ref_exists(a.ref):
        print(f"error: ref {a.ref!r} does not exist", file=sys.stderr)
        return 2
    if a.list:
        names = files_at(a.ref)
        print("\n".join(names))
        print(f"{len(names)} files", file=sys.stderr)
        return 0
    data = archive_bytes(a.ref)
    Path(a.out).write_bytes(data)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes(a.ref, "tar"))) as tf:
        n = sum(m.isfile() for m in tf.getmembers())
    print(f"{n} files")
    print(f"sha256 {hashlib.sha256(data).hexdigest()}  {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
