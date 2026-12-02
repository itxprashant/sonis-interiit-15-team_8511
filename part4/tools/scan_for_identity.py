"""Scan a directory, a zip, or the git-tracked files of a checkout for identity / credential leaks.

    python tools/scan_for_identity.py PATH [--patterns FILE] [--git_tracked]

PATH is a directory, a .zip (nested zips are opened too) or, with --git_tracked, a git checkout whose tracked
files are scanned. Every text file is scanned line by line, and so are file names and zip entry names. Matches are
reported as file:line with the matched text redacted (only the pattern number is shown). Binary files (a NUL byte in
the first 8 KB) are skipped and listed. Exit code 0 = PASS (no hits), 1 = FAIL.

Patterns are case-insensitive regular expressions. A few generic credential patterns (private keys, Hugging Face
tokens, Windows user folders) are built in. The team's identity patterns are never committed: they are read from
--patterns FILE, else from $TTS_IDENTITY_PATTERNS, else from tools/identity_denylist.local.txt next to this script
(git-ignored), one per line, # comments allowed. Without any of these the scan uses the built-in patterns only and
says so. The pattern file itself is skipped by name, wherever it appears.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

LOCAL_PATTERNS = Path(__file__).resolve().with_name("identity_denylist.local.txt")  # git-ignored, per machine
DEFAULT_PATTERNS = LOCAL_PATTERNS
# generic credential patterns only; nothing here names a person or an institution
BUILTIN_PATTERNS = (
    r"BEGIN .*PRIVATE KE[Y]",
    r"hf_[A-Za-z0-9]{20,}",
    r"[A-Za-z]:[\\/]Users[\\/]",
    r"rime[.]pem",
)
REDACTED = "[REDACTED]"


def load_patterns(path: Path) -> list[re.Pattern]:
    pats = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            pats.append(re.compile(line, re.IGNORECASE))
    if not pats:
        raise SystemExit(f"no patterns in {path}")
    return pats


def builtin_patterns() -> list[re.Pattern]:
    return [re.compile(p, re.IGNORECASE) for p in BUILTIN_PATTERNS]


def pattern_file(explicit: Path | None) -> Path | None:
    """--patterns, else $TTS_IDENTITY_PATTERNS, else the git-ignored local list if it exists, else None."""
    if explicit is not None:
        return explicit
    env = os.environ.get("TTS_IDENTITY_PATTERNS")
    if env:
        return Path(env)
    return LOCAL_PATTERNS if LOCAL_PATTERNS.exists() else None


def is_binary(data: bytes) -> bool:
    return b"\0" in data[:8192]


def scan_bytes(label: str, data: bytes, pats: list[re.Pattern], hits: list, skipped: list) -> None:
    for i, p in enumerate(pats, 1):
        if p.search(label):
            hits.append((label, 0, i, "name"))
    if label.lower().endswith(".zip"):
        try:
            scan_zip_bytes(label, data, pats, hits, skipped)
            return
        except zipfile.BadZipFile:
            pass
    if is_binary(data):
        skipped.append(label)
        return
    text = data.decode("utf-8", errors="replace")
    for n, line in enumerate(text.splitlines(), 1):
        for i, p in enumerate(pats, 1):
            if p.search(line):
                hits.append((label, n, i, "text"))


def scan_zip_bytes(label: str, data: bytes, pats, hits, skipped) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = f"{label}!{info.filename}"
            if Path(info.filename).name == DEFAULT_NAME_HOLDER[0]:
                continue
            scan_bytes(name, z.read(info), pats, hits, skipped)


DEFAULT_NAME_HOLDER = [DEFAULT_PATTERNS.name]


def scan_path(target: Path, pats: list[re.Pattern], git_tracked: bool = False) -> tuple[list, list, int]:
    hits: list = []
    skipped: list = []
    n_files = 0
    if target.is_file():
        files = [(target.name, target)]
    elif git_tracked:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=target, capture_output=True, check=True).stdout
        files = [(f, target / f) for f in out.decode("utf-8").split("\0") if f]
    else:
        files = [(p.relative_to(target).as_posix(), p) for p in sorted(target.rglob("*")) if p.is_file()]
    for label, p in files:
        if Path(label).name == DEFAULT_NAME_HOLDER[0]:
            continue
        n_files += 1
        scan_bytes(label, p.read_bytes(), pats, hits, skipped)
    return hits, skipped, n_files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--patterns", type=Path, default=None,
                    help="team pattern file (default: $TTS_IDENTITY_PATTERNS, else tools/identity_denylist.local.txt)")
    ap.add_argument("--git_tracked", action="store_true", help="PATH is a git checkout: scan its tracked files only")
    a = ap.parse_args(argv)
    pfile = pattern_file(a.patterns)
    pats = builtin_patterns()
    if pfile is None:
        print("WARNING: no team pattern file (--patterns, $TTS_IDENTITY_PATTERNS or tools/identity_denylist.local.txt); "
              "scanning with the built-in credential patterns only", file=sys.stderr)
    else:
        DEFAULT_NAME_HOLDER[0] = pfile.name
        pats += load_patterns(pfile)
    hits, skipped, n = scan_path(a.path, pats, a.git_tracked)
    print(f"Identity scan of {a.path.resolve().name}: {n} files, {len(pats)} patterns "
          f"({len(BUILTIN_PATTERNS)} built in), {len(skipped)} binary files skipped")
    for label, line, i, kind in hits:
        where = f"{label}:{line}" if line else f"{label} (file name)"
        print(f"  HIT  {where}  pattern #{i}  match {REDACTED}")
    if skipped:
        shown = ", ".join(skipped[:8]) + (f", ... (+{len(skipped) - 8})" if len(skipped) > 8 else "")
        print(f"  skipped binaries (metadata not inspected): {shown}")
    print("RESULT: " + ("PASS" if not hits else f"FAIL ({len(hits)} hits)"))
    return 0 if not hits else 1


if __name__ == "__main__":
    sys.exit(main())
