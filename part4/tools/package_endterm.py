"""Build and check the end-term submission pieces.

    # build code.zip (from a frozen commit) and outputs.zip (+ SHA-256) in a scratch work dir
    python tools/package_endterm.py build --commit <frozen_commit> --outputs_dir outputs/part4 --work_dir scratch/pack

    # outputs.zip (+ SHA-256) only, when code.zip is made separately (e.g. `git archive` of a team repository)
    python tools/package_endterm.py build --no_code_zip --outputs_dir outputs --work_dir scratch/pack

    # check that a folder holds exactly the allowed submission files
    python tools/package_endterm.py check --final_dir scratch/pack/final

`build` writes  <work_dir>/final/code.zip, <work_dir>/final/outputs.zip and <work_dir>/outputs_hash.txt (the SHA-256
of outputs.zip; it is submitted separately and is NOT part of the final ZIP), then runs the same checks as `check`.
You copy report.pdf, evaluation.zip, data_manifest.csv, demo.mp4 and summary.md into <work_dir>/final yourself: this
tool never creates them, it only checks that they are present. With `--final_zip <name>.zip` and passing checks it
also writes the deterministic final ZIP next to the final folder.

Allowed top-level files of the final folder: report.pdf, code.zip, outputs.zip, evaluation.zip, data_manifest.csv,
demo.mp4, summary.md. Missing ones are reported, extra ones are refused (exit code 1 for either).

code.zip = `git archive <commit>` minus: .venv*, and at the repository root data/, outputs/, logs/, scratch/; PART_FOUR_DATASET/ (development data; use
--keep_dev_data to keep it), caches, large result dumps, model checkpoints (.pt .pth .ckpt .safetensors), files over
--max_file_mb (default 25), and private keys / env files. Every excluded path is listed in the build output.
Zips are deterministic: sorted entries, fixed timestamps (1980-01-01), fixed permissions, so the hash is reproducible.
outputs.zip leaves out logs/ folders (at any depth) and *.run_info.json written by the stages (they hold wall-clock
times); the combined run_info.json files written by scoring/run_part4.py and scoring/run_part4_baseline.py have none and
are kept. Use --include_volatile to keep everything. A *.zip or outputs_hash.txt inside --outputs_dir (an earlier
outputs.zip, say) is refused: it would end up inside the new outputs.zip. In a team repository (a code.zip with a
part1/ folder) `check` also requires Track 1's top-level pipeline_manifest.csv, baseline_pipeline_manifest.csv and
part3_baseline_prompt.txt. A team code.zip is best made with `git archive --format=zip <commit>`, which keeps every
tracked file: the checkpoint rule above would drop tracked model files. For Part 4 alone, scoring/make_part4_outputs.py runs the system and
the baselines and writes outputs.zip and outputs_hash.txt in one command.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = ("report.pdf", "code.zip", "outputs.zip", "evaluation.zip", "data_manifest.csv", "demo.mp4", "summary.md")
CODE_REQUIRED = ("README.md", "requirements.txt")
TEAM_REQUIRED = ("pipeline_manifest.csv", "baseline_pipeline_manifest.csv", "part3_baseline_prompt.txt")  # Track 1 code.zip
REFUSED_IN_OUTPUTS = ("*.zip", "outputs_hash.txt")      # a packed outputs.zip or its hash must not be packed again
FIXED_TIME = (1980, 1, 1, 0, 0, 0)

EXCLUDE_TOP_DIRS = {"data", "outputs", "logs", "scratch"}  # only at the repository root
EXCLUDE_DIRS = {".venv", ".venv_indicf5", "venv", "__pycache__", ".pytest_cache", ".git", ".ipynb_checkpoints",
                "node_modules", ".mypy_cache"}  # anywhere
EXCLUDE_DEV = {"PART_FOUR_DATASET"}
EXCLUDE_GLOBS = ["*.pyc", "*.pyo", "*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.pem", "*.key", "id_rsa*", "id_ed25519*",
                 ".env", ".env.*", "*.p12", "*.pfx", ".DS_Store", "Thumbs.db", "*.swp"]
VOLATILE_DIRS = {"logs"}
VOLATILE_GLOBS = ["*.run_info.json"]


def sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def excluded_reason(rel_path: str, size: int, max_bytes: int, keep_dev: bool = False) -> str | None:
    """Why a path is left out of code.zip, or None to keep it."""
    parts = PurePosixPath(rel_path).parts
    if len(parts) > 1 and parts[0] in EXCLUDE_TOP_DIRS:
        return f"directory {parts[0]}/"
    for d in parts[:-1]:
        if d in EXCLUDE_DIRS or d.startswith(".venv"):
            return f"directory {d}/"
        if d in EXCLUDE_DEV and not keep_dev:
            return f"development data {d}/"
    name = parts[-1]
    if any(fnmatch.fnmatch(name, g) for g in EXCLUDE_GLOBS):
        return "private key / cache / checkpoint pattern"
    if size > max_bytes:
        return f"larger than {max_bytes // (1 << 20)} MB"
    return None


def _write_zip(entries: list[tuple[str, bytes]], dest: Path) -> None:
    """Deterministic zip: sorted names, fixed timestamp and permissions."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(entries):
            zi = zipfile.ZipInfo(name, FIXED_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zi.create_system = 3
            z.writestr(zi, data, compresslevel=6)


def build_code_zip(commit: str, dest: Path, repo: Path = ROOT, max_file_mb: float = 25, keep_dev: bool = False
                   ) -> tuple[list[str], list[tuple[str, str]]]:
    """Write code.zip from `git archive <commit>`. Returns (kept names, [(excluded name, reason)])."""
    ok = subprocess.run(["git", "rev-parse", "--verify", f"{commit}^{{commit}}"], cwd=repo, capture_output=True, text=True)
    if ok.returncode != 0:
        raise SystemExit(f"commit {commit!r} not found in {repo.name}")
    tar_bytes = subprocess.run(["git", "archive", "--format=tar", ok.stdout.strip()], cwd=repo, capture_output=True,
                               check=True).stdout
    kept: list[tuple[str, bytes]] = []
    skipped: list[tuple[str, str]] = []
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            why = excluded_reason(m.name, m.size, int(max_file_mb * (1 << 20)), keep_dev)
            if why:
                skipped.append((m.name, why))
                continue
            kept.append((m.name, tf.extractfile(m).read()))
    _write_zip(kept, dest)
    return [n for n, _ in sorted(kept)], sorted(skipped)


def build_outputs_zip(outputs_dir: Path, dest: Path, include_volatile: bool = False, prefix: str = "") -> list[str]:
    """Deterministic outputs.zip of a folder. logs/ folders (at any depth) and *.run_info.json are left out unless
    include_volatile; `prefix` (e.g. "part4") is put in front of every entry name."""
    files = sorted(p for p in outputs_dir.rglob("*") if p.is_file())
    nested = [p.relative_to(outputs_dir).as_posix() for p in files
              if any(fnmatch.fnmatch(p.name, g) for g in REFUSED_IN_OUTPUTS)]
    if nested:
        raise SystemExit(f"{outputs_dir} holds {', '.join(nested[:5])}: a zip or an outputs hash would end up inside "
                         "outputs.zip; move it out of the outputs folder")
    entries: list[tuple[str, bytes]] = []
    for p in files:
        rel = p.relative_to(outputs_dir).as_posix()
        if not include_volatile:
            if (any(part in VOLATILE_DIRS for part in PurePosixPath(rel).parts[:-1])
                    or any(fnmatch.fnmatch(p.name, g) for g in VOLATILE_GLOBS)):
                continue
        entries.append((f"{prefix.strip('/')}/{rel}" if prefix else rel, p.read_bytes()))
    if not entries:
        raise SystemExit(f"{outputs_dir} has no files to pack")
    _write_zip(entries, dest)
    return [n for n, _ in sorted(entries)]


def check_code_zip(path: Path) -> list[str]:
    """Problems with a code.zip (empty list = fine)."""
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
    except (zipfile.BadZipFile, FileNotFoundError) as e:
        return [f"code.zip unreadable: {e}"]
    need = list(CODE_REQUIRED) + (list(TEAM_REQUIRED) if any(n.startswith("part1/") for n in names) else [])
    return [f"code.zip lacks {r} at its top level" for r in need if r not in names]


def check_final_dir(final_dir: Path, hash_file: Path | None = None) -> dict:
    """Return {'missing': [...], 'extras': [...], 'problems': [...]} for a final submission folder."""
    present = sorted(p.name for p in final_dir.iterdir()) if final_dir.is_dir() else []
    missing = [n for n in ALLOWED if n not in present]
    extras = [n for n in present if n not in ALLOWED]
    problems: list[str] = []
    if "code.zip" in present:
        problems += check_code_zip(final_dir / "code.zip")
    if "evaluation.zip" in present:
        try:
            with zipfile.ZipFile(final_dir / "evaluation.zip") as z:
                if not z.namelist():
                    problems.append("evaluation.zip is empty")
        except zipfile.BadZipFile:
            problems.append("evaluation.zip is not a valid zip")
    if "outputs.zip" in present and hash_file is not None:
        if not hash_file.exists():
            problems.append(f"{hash_file.name} not found")
        else:
            want = hash_file.read_text(encoding="utf-8").split()[0:1]
            have = sha256_bytes(final_dir / "outputs.zip")
            if want != [have]:
                problems.append("outputs.zip SHA-256 does not match outputs_hash.txt")
    for n in ("report.pdf", "demo.mp4", "summary.md", "data_manifest.csv"):
        if n in present and (final_dir / n).stat().st_size == 0:
            problems.append(f"{n} is empty")
    return {"missing": missing, "extras": extras, "problems": problems}


def report_check(res: dict) -> bool:
    for n in res["missing"]:
        print(f"  MISSING  {n}")
    for n in res["extras"]:
        print(f"  EXTRA    {n}  (refused: not an allowed top-level file)")
    for p in res["problems"]:
        print(f"  PROBLEM  {p}")
    ok = not (res["missing"] or res["extras"] or res["problems"])
    print("FINAL FOLDER: " + ("OK" if ok else "NOT READY"))
    return ok


def build_final_zip(final_dir: Path, dest: Path) -> None:
    entries = [(n, (final_dir / n).read_bytes()) for n in ALLOWED]
    _write_zip(entries, dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build code.zip, outputs.zip and outputs_hash.txt in a scratch work dir")
    b.add_argument("--commit", default=None, help="frozen commit (hash, tag or HEAD); needed unless --no_code_zip")
    b.add_argument("--no_code_zip", action="store_true",
                   help="build outputs.zip and outputs_hash.txt only (code.zip is made separately, e.g. git archive)")
    b.add_argument("--outputs_dir", type=Path, required=True)
    b.add_argument("--work_dir", type=Path, required=True)
    b.add_argument("--repo", type=Path, default=ROOT)
    b.add_argument("--max_file_mb", type=float, default=25)
    b.add_argument("--keep_dev_data", action="store_true")
    b.add_argument("--include_volatile", action="store_true")
    b.add_argument("--final_zip", default=None, help="name of the final ZIP to write next to final/ when all checks pass")
    c = sub.add_parser("check", help="check a final folder")
    c.add_argument("--final_dir", type=Path, required=True)
    c.add_argument("--hash_file", type=Path, default=None, help="default: outputs_hash.txt next to the final folder")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        hf = a.hash_file or a.final_dir.parent / "outputs_hash.txt"
        return 0 if report_check(check_final_dir(a.final_dir, hf if hf.exists() else None)) else 1

    if not a.no_code_zip and not a.commit:
        ap.error("build needs --commit (or --no_code_zip to build outputs.zip only)")
    work = a.work_dir.resolve()
    final = work / "final"
    final.mkdir(parents=True, exist_ok=True)
    if not a.no_code_zip:
        kept, skipped = build_code_zip(a.commit, final / "code.zip", a.repo.resolve(), a.max_file_mb, a.keep_dev_data)
        print(f"code.zip: {len(kept)} files from commit {a.commit}; {len(skipped)} excluded")
        groups: dict[tuple[str, str], int] = {}
        for name, why in skipped:
            top = name.split("/")[0] if "/" in name else name
            groups[(top, why)] = groups.get((top, why), 0) + 1
        for (top, why), n in sorted(groups.items()):
            print(f"  excluded {n:4d} x {top}  ({why})")
    packed = build_outputs_zip(a.outputs_dir.resolve(), final / "outputs.zip", a.include_volatile)
    digest = sha256_bytes(final / "outputs.zip")
    (work / "outputs_hash.txt").write_text(digest + "\n", encoding="utf-8")
    print(f"outputs.zip: {len(packed)} files; SHA-256 {digest}  (written to outputs_hash.txt in the work dir)")
    if a.no_code_zip:
        print("code.zip not built (--no_code_zip): put the code.zip of the frozen commit into the final folder, then run "
              "`check`")
        return 0
    ok = report_check(check_final_dir(final, work / "outputs_hash.txt"))
    if a.final_zip:
        if ok:
            build_final_zip(final, work / a.final_zip)
            print(f"final ZIP written: {a.final_zip}")
        else:
            print("final ZIP not written: the final folder is not ready")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
