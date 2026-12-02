"""One command for everything Part 4 puts in outputs.zip: the frozen system and the baselines on the released manifest,
then (with --zip) the deterministic outputs.zip and outputs_hash.txt.

    python -m scoring.make_part4_outputs --input_manifest released/manifest.csv --seed <released seed> \\
        --output_dir outputs/part4 --zip outputs/outputs.zip [--pron_python <Python 3.11 env>] [--no_lock] \\
        [--code_commit <frozen commit>]

Layout of --output_dir (inside the zip the same tree sits under part4/):
  system/     scoring/run_part4.py: part4_scores.csv (the submission CSV: clip_id,criterion,score,predicted_word),
              the per-criterion CSVs, the explanation and detail side files, run_info.json
  baseline/   scoring/run_part4_baseline.py: part4_baseline_scores.csv (same columns), the per-criterion CSVs,
              pronunciation_details.csv, run_info.json

Both runs use the same manifest, seed and interpreters, one output per input and no choice between generations.
--code_commit (default $P4_CODE_COMMIT) is passed to both runners and recorded in both run_info.json files; without it
they record the HEAD that git finds, or null outside a git repository (code.zip). On release day, pass the frozen commit
named at the top of the team freeze.txt.
Each score CSV is validated with scoring/check_part4_output.py; any failure stops the command (exit 1) and no zip is
written. Stage logs (logs/) and the stages' own *.run_info.json hold wall-clock times: they stay on disk but are not
zipped, so the same outputs give the same zip, byte for byte.

With --zip: writes the zip and outputs_hash.txt (its SHA-256, one line) next to it. When other parts' outputs go into the
same outputs.zip, leave out --zip and pack the whole outputs folder with tools/package_endterm.py build instead.
An existing system/ or baseline/ folder is refused (so old files cannot end up in the zip) unless --overwrite.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path

from scoring import check_part4_output, run_part4, run_part4_baseline

ROOT = Path(__file__).resolve().parents[1]


def _packager():
    spec = importlib.util.spec_from_file_location("package_endterm", ROOT / "tools" / "package_endterm.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_zip(output_dir: Path, zip_path: Path) -> str:
    """outputs.zip of output_dir under part4/, and outputs_hash.txt next to it. Returns the SHA-256."""
    packed = _packager().build_outputs_zip(output_dir, zip_path, prefix="part4")
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    (zip_path.parent / "outputs_hash.txt").write_text(digest + "\n", encoding="utf-8")
    print(f"[make_part4_outputs] {zip_path.name}: {len(packed)} files; SHA-256 {digest} (also in outputs_hash.txt)")
    return digest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True, help="the organizers' released seed (recorded in both run_info files)")
    ap.add_argument("--zip", type=Path, default=None, help="write this outputs.zip (and outputs_hash.txt next to it)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the naturalness and speaker stages")
    ap.add_argument("--pron_python", default=None, help="interpreter for the pronunciation stages (default: --python)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no_lock", action="store_true", help="do not wrap the model jobs in the heavy lock")
    ap.add_argument("--overwrite", action="store_true", help="delete existing system/ and baseline/ folders first")
    ap.add_argument("--code_commit", default=None,
                    help=f"commit to record in both run_info.json files (default: ${run_part4.CODE_COMMIT_ENV}, else what "
                         "git finds); on release day, the frozen commit named at the top of the team freeze.txt")
    a = ap.parse_args(argv)

    out = a.output_dir.resolve()
    sys_dir, base_dir = out / "system", out / "baseline"
    for d in (sys_dir, base_dir):
        if d.exists() and any(d.iterdir()):
            if not a.overwrite:
                print(f"[make_part4_outputs] {d} already has files; use --overwrite or another --output_dir", file=sys.stderr)
                return 1
            shutil.rmtree(d)
    extra = [x for x in (out.iterdir() if out.exists() else []) if x.name not in ("system", "baseline")]
    if a.zip and extra:
        print(f"[make_part4_outputs] {out} holds other files ({', '.join(sorted(x.name for x in extra))}); they would go "
              "into the zip. Use an empty --output_dir.", file=sys.stderr)
        return 1

    common = ["--input_manifest", str(a.input_manifest), "--seed", str(a.seed), "--python", a.python,
              "--device", a.device] + (["--pron_python", a.pron_python] if a.pron_python else []) + \
             (["--no_lock"] if a.no_lock else []) + (["--code_commit", a.code_commit] if a.code_commit else [])
    print("[make_part4_outputs] 1/2 system (scoring/run_part4.py)", flush=True)
    if run_part4.main(common + ["--output_dir", str(sys_dir)]) != 0:
        print("[make_part4_outputs] FAILED: the system run or its check failed; no zip written", file=sys.stderr)
        return 1
    print("[make_part4_outputs] 2/2 baselines (scoring/run_part4_baseline.py)", flush=True)
    if run_part4_baseline.main(common + ["--output_dir", str(base_dir)]) != 0:
        print("[make_part4_outputs] FAILED: the baseline run or its check failed; no zip written", file=sys.stderr)
        return 1

    # both CSVs once more, together, right before packing
    for csv_path in (sys_dir / "part4_scores.csv", base_dir / run_part4_baseline.OUTPUT_CSV):
        if check_part4_output.main(["--manifest", str(a.input_manifest), "--scores", str(csv_path)]) != 0:
            print(f"[make_part4_outputs] FAILED: {csv_path.name} does not pass the output check", file=sys.stderr)
            return 1
    if a.zip:
        write_zip(out, a.zip.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
