"""One command for the Part 4 outputs: runs the three scorers on one manifest and writes the combined CSV.

    python -m scoring.run_part4 --input_manifest path/to/manifest.csv --output_dir outputs/part4 --seed 12345

Stages (each model job is wrapped in the machine-wide heavy lock when tools/heavy_lock.py is available;
--no_lock skips the lock):
  1. naturalness         python -m naturalness.score --model e31_raw   (headline; --naturalness_model e52 is the supplementary scorer)
  2. speaker similarity  python -m speaker_similarity.score --method campp_ecapa
  3. pronunciation       python -m pronunciation.score   (frozen routing: Hindi IndicConformer, Tamil P6)

Outputs in --output_dir:
  part4_scores.csv                  clip_id,criterion,score,predicted_word (manifest order; criteria in the fixed
                                    order naturalness, pronunciation, speaker_similarity; predicted_word only on
                                    pronunciation rows, exactly as pronunciation.score writes it)
  naturalness.csv, speaker_similarity.csv, pronunciation.csv       per-criterion CSVs (the CLIs' own output)
  speaker_similarity_explanations.csv, pronunciation_explanations.csv, pronunciation_details.csv   side files
  run_info.json                     (no wall-clock times, so it is reproducible) code commit, versions, model revisions, seed, command, SHA-256 of the input
                                    manifest and of part4_scores.csv, and every fallback row. The code commit is --code_commit
                                    (or $P4_CODE_COMMIT) when given, else the HEAD that git finds for this folder, else null
  logs/*.log                        stdout+stderr of each stage

A scorer that exits non-zero, or that writes a CSV that does not cover the manifest, stops the run with exit
code 1 (nothing is combined). Rows the scorers themselves score with their documented neutral fallback are kept and
listed under "fallback_rows" in run_info.json, with per criterion and language counts ("neutral_fallback_counts"). If
EVERY scorable clip of a criterion and language (at least 5) got the neutral score, a model did not load or run: the run
stops with exit code 1 and nothing is combined (--allow_all_neutral overrides). Deterministic given the manifest: the scorers are fixed-weight and
take no random draws; the seed is recorded and exported as TTS_SEED for the child processes, and as PYTHONHASHSEED
reduced modulo 2**32 (CPython accepts only 0..4294967295 there; any released seed therefore works).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ("naturalness", "pronunciation", "speaker_similarity")
COMBINED_COLS = ["clip_id", "criterion", "score", "predicted_word"]
PACKAGES = ("numpy", "scipy", "scikit-learn", "pandas", "soundfile", "librosa", "onnxruntime", "torch",
            "transformers", "av")
FALLBACK_PAT = re.compile(r"\[fallback\]|\[e52->e31_raw\]|fallback neutral score|DEGRADING|neutral fallbacks|not in --aux_cache")
# log lines that name a clip given the NEUTRAL score (naturalness.score, speaker_similarity.score); pronunciation lists its
# neutral clips in its own run_info.json ("fallbacks")
NEUTRAL_LINE = {"naturalness": re.compile(r"\[fallback\] (\S+?): "),
                "speaker_similarity": re.compile(r"\[speaker_similarity\] (\S+?): fallback neutral score")}
MIN_CLIPS_DEAD = 5   # a criterion/language with at least this many scorable clips, ALL neutral, stops the run
CODE_COMMIT_ENV = "P4_CODE_COMMIT"   # the code commit to record in run_info.json when --code_commit is not given


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [(r.get("clip_id") or "").strip() for r in rows]
    if not rows:
        raise SystemExit(f"manifest {path} has no rows")
    if "" in ids or len(set(ids)) != len(ids):
        raise SystemExit("manifest clip_id values must be non-empty and unique")
    return rows


def rel(path: Path) -> str:
    """Path as written into run_info: relative to the repository root or the cwd when possible."""
    p = Path(path).resolve()
    for base in (ROOT, Path.cwd()):
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            continue
    return p.name


def python_hash_seed(seed: int) -> str:
    """PYTHONHASHSEED for the child processes: CPython accepts only 0..4294967295, so the seed is reduced modulo 2**32
    (unchanged for any seed in that range). The scorers take no random draws; run_info.json keeps the seed itself."""
    return str(seed % (1 << 32))


def git_info(code_commit: str | None = None, root: Path = ROOT) -> dict:
    """The "code" entry of run_info.json.

    A commit given with --code_commit (or, without the flag, in $P4_CODE_COMMIT) is recorded as it is: on release day it
    names the frozen commit, which a run from code.zip (no .git) cannot find by itself. Otherwise git is asked about
    `root` with `git -C`, which also works when this folder sits inside a larger repository (part4/ of the team
    repository): the commit is then that repository's HEAD, and tracked_files_modified covers this folder only. The
    commit is null only when git fails (git missing, or the folder is in no git repository)."""
    for given, how in ((code_commit, "--code_commit"), (os.environ.get(CODE_COMMIT_ENV), f"${CODE_COMMIT_ENV}")):
        if given and given.strip():
            return {"commit": given.strip(), "note": f"given with {how}, not read from git"}

    def g(*a):
        try:
            return subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception:
            return None
    commit = g("rev-parse", "HEAD")
    if not commit:
        return {"commit": None,
                "note": f"git found no commit here, and no --code_commit or ${CODE_COMMIT_ENV} was given"}
    status = g("status", "--porcelain", "--untracked-files=no", "--", ".")
    return {"commit": commit, "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "folder_in_repository": g("rev-parse", "--show-prefix") or "./",
            "tracked_files_modified": bool(status)}


def package_versions() -> dict:
    from importlib import metadata
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except Exception:
            out[p] = None
    return out


def build_cmd(label: str, module: str, args: list[str], python: str, lock: str | None) -> list[str]:
    cmd = [python, "-m", module, *args]
    if lock:
        cmd = [python, lock, label, "--"] + cmd
    return cmd


def run_stage(label: str, cmd: list[str], log_path: Path, env: dict) -> tuple[int, list[str]]:
    """Run one stage, stream and log its output, return (exit code, fallback lines seen)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fb: list[str] = []
    print(f"[run_part4] {label}: {' '.join(Path(c).name if os.path.isabs(c) else c for c in cmd)}", flush=True)
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        assert p.stdout is not None
        for line in p.stdout:
            log.write(line)
            sys.stdout.write(f"  [{label}] {line}")
            if FALLBACK_PAT.search(line):
                fb.append(line.strip())
        p.wait()
    return p.returncode, fb


def neutral_clips(fallback_lines: dict[str, list[str]], pron_fallbacks: list[dict]) -> dict[str, set[str]]:
    """{criterion: clip IDs that got the neutral fallback score}."""
    out = {c: set() for c in CRITERIA}
    for c, pat in NEUTRAL_LINE.items():
        for line in fallback_lines.get(c, []):
            m = pat.search(line)
            if m:
                out[c].add(m.group(1))
    out["pronunciation"] = {str(f.get("clip_id", "")).strip() for f in pron_fallbacks}
    return out


def neutral_counts(rows: list[dict], neutral: dict[str, set[str]]) -> tuple[dict, list[str]]:
    """Per criterion and language: (neutral clips, scorable clips); and the criterion/language pairs where EVERY
    scorable clip (at least MIN_CLIPS_DEAD) got the neutral score. That is a model or installation that failed, not bad
    audio, and its rows would still pass the format check. Scorable: every clip for naturalness, clips with a
    reference_audio_path for speaker similarity, clips with a text for pronunciation."""
    counts: dict[str, dict[str, list[int]]] = {}
    for crit in CRITERIA:
        for r in rows:
            if crit == "speaker_similarity" and not (r.get("reference_audio_path") or "").strip():
                continue
            if crit == "pronunciation" and not (r.get("text") or "").strip():
                continue
            c = counts.setdefault(crit, {}).setdefault((r.get("language") or "").strip().lower() or "?", [0, 0])
            c[1] += 1
            c[0] += r["clip_id"].strip() in neutral[crit]
    dead = [f"{crit}/{lang}: all {n} scorable clips got the neutral fallback score"
            for crit, by in counts.items() for lang, (k, n) in sorted(by.items()) if n >= MIN_CLIPS_DEAD and k == n]
    return {crit: {lang: {"neutral": k, "scorable": n} for lang, (k, n) in by.items()} for crit, by in counts.items()}, dead


def read_scores(path: Path, criterion: str, manifest_ids: list[str]) -> dict[str, dict]:
    if not path.exists():
        raise SystemExit(f"[run_part4] {criterion}: {rel(path)} was not written")
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    got = [r["clip_id"] for r in rows]
    if got != manifest_ids:
        raise SystemExit(f"[run_part4] {criterion}: output rows do not match the manifest "
                         f"({len(got)} rows vs {len(manifest_ids)}, or a different order)")
    for r in rows:
        if r.get("criterion") != criterion:
            raise SystemExit(f"[run_part4] {criterion}: unexpected criterion {r.get('criterion')!r} for {r['clip_id']}")
        try:
            v = float(r["score"])
        except (TypeError, ValueError):
            v = float("nan")
        if not math.isfinite(v):
            raise SystemExit(f"[run_part4] {criterion}: non-finite score for {r['clip_id']}")
    return {r["clip_id"]: r for r in rows}


def combine(manifest_ids: list[str], per: dict[str, dict[str, dict]], out: Path) -> None:
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COMBINED_COLS)
        for cid in manifest_ids:
            for crit in CRITERIA:
                r = per[crit][cid]
                pw = (r.get("predicted_word") or "") if crit == "pronunciation" else ""
                w.writerow([cid, crit, r["score"], pw])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="organizer seed; recorded and exported, the scorers use no random draws")
    ap.add_argument("--no_lock", action="store_true", help="do not wrap the model jobs in the heavy lock")
    ap.add_argument("--heavy_lock_script", default=os.environ.get("TTS_HEAVY_LOCK") or str(ROOT / "tools" / "heavy_lock.py"),
                    help="path of heavy_lock.py (default: tools/heavy_lock.py of this checkout, or $TTS_HEAVY_LOCK)")
    ap.add_argument("--python", default=sys.executable, help="interpreter for the naturalness and speaker stages")
    ap.add_argument("--pron_python", default=None, help="interpreter for the pronunciation stage (default: --python)")
    ap.add_argument("--aux_cache", type=Path, default=None, help="optional naturalness --aux_cache npz")
    ap.add_argument("--naturalness_model", default="e31_raw")
    ap.add_argument("--speaker_method", default="campp_ecapa")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip_validate", action="store_true", help="do not run check_part4_output at the end")
    ap.add_argument("--allow_all_neutral", action="store_true",
                    help="do not stop when every scorable clip of a criterion and language got the neutral fallback")
    ap.add_argument("--code_commit", default=None,
                    help=f"commit to record in run_info.json (default: ${CODE_COMMIT_ENV}, else what git finds); "
                         "on release day, the frozen commit named at the top of the team freeze.txt")
    a = ap.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    t0 = time.time()
    manifest = a.input_manifest.resolve()
    out_dir = a.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(manifest)
    ids = [r["clip_id"].strip() for r in rows]

    lock = None
    if not a.no_lock:
        if Path(a.heavy_lock_script).exists():
            lock = str(Path(a.heavy_lock_script))
        else:
            print("[run_part4] WARNING: heavy lock script not found; running without the lock", file=sys.stderr)

    env = dict(os.environ, PYTHONHASHSEED=python_hash_seed(a.seed), TTS_SEED=str(a.seed), PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8")
    pyp = a.pron_python or a.python
    paths = {c: out_dir / f"{c}.csv" for c in CRITERIA}
    stages = [
        ("naturalness", "naturalness.score", a.python,
         ["--input_manifest", str(manifest), "--output_scores", str(paths["naturalness"]),
          "--model", a.naturalness_model] + (["--aux_cache", str(a.aux_cache)] if a.aux_cache else [])),
        ("speaker_similarity", "speaker_similarity.score", a.python,
         ["--input_manifest", str(manifest), "--output_scores", str(paths["speaker_similarity"]),
          "--method", a.speaker_method, "--device", a.device]),
        ("pronunciation", "pronunciation.score", pyp,
         ["--input_manifest", str(manifest), "--output_scores", str(paths["pronunciation"]),
          "--details", str(out_dir / "pronunciation_details.csv"),
          "--explanations", str(out_dir / "pronunciation_explanations.csv"), "--device", a.device]),
    ]
    fallback_lines: dict[str, list[str]] = {}
    stage_status = {}
    for label, module, py, args in stages:
        code, fb = run_stage(label, build_cmd(label, module, args, py, lock), out_dir / "logs" / f"{label}.log", env)
        fallback_lines[label] = fb
        stage_status[label] = code
        if code != 0:
            print(f"[run_part4] FAILED: {label} exited with code {code}; see {rel(out_dir / 'logs' / (label + '.log'))}",
                  file=sys.stderr)
            return 1

    per = {c: read_scores(paths[c], c, ids) for c in CRITERIA}
    fallback_rows = {"naturalness_log_lines": fallback_lines["naturalness"],
                     "speaker_similarity_log_lines": fallback_lines["speaker_similarity"], "pronunciation": []}
    pron_info = {}
    pi = paths["pronunciation"].with_suffix(".run_info.json")
    if pi.exists():
        pron_info = json.loads(pi.read_text(encoding="utf-8"))
        fallback_rows["pronunciation"] = pron_info.get("fallbacks", [])
    counts, dead = neutral_counts(rows, neutral_clips(fallback_lines, fallback_rows["pronunciation"]))
    if dead and not a.allow_all_neutral:
        for d in dead:
            print(f"[run_part4] FAILED: {d} (a model that did not load or run; see the stage logs)", file=sys.stderr)
        print("[run_part4] nothing combined; fix the installation (tools/prefetch_models.py --check) and rerun, or pass "
              "--allow_all_neutral if every clip really is unscorable", file=sys.stderr)
        return 1
    combined = out_dir / "part4_scores.csv"
    combine(ids, per, combined)

    model_files = {}
    for name, p in {"naturalness_e52_weights": ROOT / "models" / "naturalness_e52.npz",
                    "naturalness_e31_raw_weights": ROOT / "models" / "naturalness_e31_raw.npz",
                    "speaker_params": ROOT / "speaker_similarity" / "params.json",
                    "pronunciation_freeze": ROOT / "pronunciation" / "freeze.txt"}.items():
        model_files[name] = {"path": rel(p), "sha256": sha256_file(p)} if p.exists() else None

    info = {
        "system": "Part 4 combined run",
        "code": git_info(a.code_commit),
        "versions": package_versions(),
        "model_revisions": {"pronunciation": pron_info.get("models"), "files": model_files,
                            "naturalness_model": a.naturalness_model, "speaker_method": a.speaker_method},
        "seed": a.seed,
        "command": [rel(Path(sys.argv[0]))] + [rel(Path(x)) if os.path.isabs(x) else x
                                               for x in (argv if argv is not None else sys.argv[1:])],
        "lock": "none" if lock is None else "heavy_lock",
        "rows": len(ids),
        "criteria": list(CRITERIA),
        "stage_exit_codes": stage_status,
        "input_manifest_sha256": sha256_file(manifest),
        "output_csv": "part4_scores.csv",
        "output_csv_sha256": sha256_file(combined),
        "fallback_rows": fallback_rows,
        "neutral_fallback_counts": counts,
    }
    (out_dir / "logs" / "timing.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1)}) + chr(10))
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    nfb = len(fallback_rows["pronunciation"])
    print(f"[run_part4] wrote {len(ids) * len(CRITERIA)} rows -> {rel(combined)} "
          f"(sha256 {info['output_csv_sha256'][:16]}...; {nfb} pronunciation fallbacks)")
    for label in ("naturalness", "speaker_similarity"):
        if fallback_lines[label]:
            print(f"[run_part4] NOTE: {label} logged {len(fallback_lines[label])} fallback line(s); see run_info.json")
    if not a.skip_validate:
        from scoring import check_part4_output
        return check_part4_output.main(["--manifest", str(manifest), "--scores", str(combined)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
