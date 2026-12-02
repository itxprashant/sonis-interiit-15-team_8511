"""One command for the Part 4 baseline outputs: the declared public evaluators on one manifest, written in the same
output contract as the system (one row per clip and criterion: clip_id,criterion,score,predicted_word).

    python -m scoring.run_part4_baseline --input_manifest path/to/manifest.csv --output_dir outputs/part4/baseline --seed 12345

Baselines (one existing public evaluator per criterion, as the PS asks; agreed with the judges):
  1. naturalness         UTMOS22 strong (SpeechMOS port, vendored in third_party/speechmos), score clipped to [1, 5],
                         on the waveform as loaded (none of the system's trimming, guards or discontinuity penalty)
                         python -m naturalness.score --model utmos
                         UTMOS22 replaced the first declared baseline, IndicMOS, with the judges' approval.
  2. speaker similarity  microsoft/wavlm-base-plus-sv, cosine of the x-vectors of clip and reference
                         python -m speaker_similarity.score --method wavlm_sv
  3. pronunciation       AI4Bharat IndicConformer-600m CTC GOP (mean over the PS-contrast sounds); predicted_word is
                         the target or contrast word with the higher CTC likelihood, `unclear` on a tie
                         python -m baselines.pron_indicconformer_gop

Outputs in --output_dir:
  part4_baseline_scores.csv     clip_id,criterion,score,predicted_word (manifest order; criteria in the fixed order
                                naturalness, pronunciation, speaker_similarity; predicted_word only on pronunciation rows)
  naturalness.csv, speaker_similarity.csv, pronunciation.csv       per-criterion CSVs (the CLIs' own output)
  pronunciation_details.csv     side file of the pronunciation baseline
  run_info.json                 (no wall-clock times) code commit (--code_commit or $P4_CODE_COMMIT when given, else
                                what git finds, else null), versions, the baselines' pinned checkpoints, the SHA-256 of
                                the UTMOS22 checkpoint actually loaded, seed, command, SHA-256 of the input manifest and
                                of part4_baseline_scores.csv
  logs/*.log                    stdout+stderr of each stage

The same rules as scoring/run_part4.py: a stage that exits non-zero, a CSV that does not cover the manifest, or a
criterion and language whose every scorable clip got the neutral fallback, stops the run with exit code 1; the output is validated with scoring/check_part4_output.py at the end. The UTMOS22
checkpoint is downloaded by torch.hub on first use (into $TORCH_HOME/hub/checkpoints) and must match UTMOS22_SHA256.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from scoring.run_part4 import (CODE_COMMIT_ENV, CRITERIA, ROOT, build_cmd, combine, git_info, neutral_clips,
                               neutral_counts, package_versions, python_hash_seed, read_manifest, read_scores, rel,
                               run_stage, sha256_file)

# The baselines' pinned checkpoints (tests/test_part4_baseline.py checks that they equal the modules' own constants).
UTMOS22_URL = "https://github.com/tarepan/SpeechMOS/releases/download/v1.0.0/utmos22_strong_step7459_v1.pt"
UTMOS22_SHA256 = "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"  # release asset, 411,179,119 bytes
WAVLM_SV = ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e")
INDICCONFORMER = ("ai4bharat/indic-conformer-600m-multilingual", "2a77d305038dfc502fd9464e7d028b90381976cb")
IC_TOKENIZER_COMMIT = "1d4c3cf3842760e6a03c7f8bac5de30a2740a956"
OUTPUT_CSV = "part4_baseline_scores.csv"


def torch_hub_dir() -> Path:
    """torch.hub.get_dir() without importing torch: $TORCH_HOME/hub, else $XDG_CACHE_HOME/torch/hub, else ~/.cache."""
    home = os.environ.get("TORCH_HOME")
    if not home:
        home = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "torch")
    return Path(home) / "hub"


def utmos_checkpoint() -> Path:
    return torch_hub_dir() / "checkpoints" / Path(UTMOS22_URL).name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0, help="organizer seed; recorded and exported, the baselines use no random draws")
    ap.add_argument("--no_lock", action="store_true", help="do not wrap the model jobs in the heavy lock")
    ap.add_argument("--heavy_lock_script", default=os.environ.get("TTS_HEAVY_LOCK") or str(ROOT / "tools" / "heavy_lock.py"))
    ap.add_argument("--python", default=sys.executable, help="interpreter for the naturalness and speaker stages")
    ap.add_argument("--pron_python", default=None, help="interpreter for the pronunciation stage (default: --python)")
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
            print("[run_part4_baseline] WARNING: heavy lock script not found; running without the lock", file=sys.stderr)

    env = dict(os.environ, PYTHONHASHSEED=python_hash_seed(a.seed), TTS_SEED=str(a.seed), PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8")
    pyp = a.pron_python or a.python
    paths = {c: out_dir / f"{c}.csv" for c in CRITERIA}
    stages = [
        ("naturalness", "naturalness.score", a.python,
         ["--input_manifest", str(manifest), "--output_scores", str(paths["naturalness"]), "--model", "utmos"]),
        ("speaker_similarity", "speaker_similarity.score", a.python,
         ["--input_manifest", str(manifest), "--output_scores", str(paths["speaker_similarity"]),
          "--method", "wavlm_sv", "--device", a.device, "--no_explain"]),
        ("pronunciation", "baselines.pron_indicconformer_gop", pyp,
         ["--input_manifest", str(manifest), "--output_scores", str(paths["pronunciation"]),
          "--details", str(out_dir / "pronunciation_details.csv")]),
    ]
    fallback_lines: dict[str, list[str]] = {}
    stage_status = {}
    for label, module, py, args in stages:
        code, fb = run_stage(label, build_cmd(label, module, args, py, lock), out_dir / "logs" / f"{label}.log", env)
        fallback_lines[label] = fb
        stage_status[label] = code
        if code != 0:
            print(f"[run_part4_baseline] FAILED: {label} exited with code {code}; "
                  f"see {rel(out_dir / 'logs' / (label + '.log'))}", file=sys.stderr)
            return 1
        if label == "naturalness":
            ckpt = utmos_checkpoint()
            got = sha256_file(ckpt) if ckpt.exists() else None
            if got != UTMOS22_SHA256:
                print(f"[run_part4_baseline] FAILED: UTMOS22 checkpoint {ckpt.name} has SHA-256 {got}, "
                      f"expected {UTMOS22_SHA256} (set TORCH_HOME to the torch cache the naturalness stage used)",
                      file=sys.stderr)
                return 1

    per = {c: read_scores(paths[c], c, ids) for c in CRITERIA}
    pron_info = {}
    pi = paths["pronunciation"].with_suffix(".run_info.json")
    if pi.exists():
        pron_info = json.loads(pi.read_text(encoding="utf-8"))
    counts, dead = neutral_counts(rows, neutral_clips(fallback_lines, pron_info.get("fallbacks", [])))
    if dead and not a.allow_all_neutral:
        for d in dead:
            print(f"[run_part4_baseline] FAILED: {d} (a model that did not load or run; see the stage logs)",
                  file=sys.stderr)
        print("[run_part4_baseline] nothing combined; fix the installation and rerun, or pass --allow_all_neutral",
              file=sys.stderr)
        return 1
    combined = out_dir / OUTPUT_CSV
    combine(ids, per, combined)
    info = {
        "system": "Part 4 baselines (one public evaluator per criterion)",
        "code": git_info(a.code_commit),
        "versions": package_versions(),
        "baselines": {
            "naturalness": {"model": "UTMOS22 strong (SpeechMOS port, third_party/speechmos)", "checkpoint_url": UTMOS22_URL,
                            "checkpoint_sha256": UTMOS22_SHA256, "command": "naturalness.score --model utmos"},
            "speaker_similarity": {"model": WAVLM_SV[0], "revision": WAVLM_SV[1],
                                   "command": "speaker_similarity.score --method wavlm_sv"},
            "pronunciation": {"model": INDICCONFORMER[0], "revision": INDICCONFORMER[1],
                              "tokenizers": f"AI4Bharat/IndicVoices@{IC_TOKENIZER_COMMIT}",
                              "command": "baselines.pron_indicconformer_gop", "run_info": pron_info.get("models")},
        },
        "seed": a.seed,
        "command": [rel(Path(sys.argv[0]))] + [rel(Path(x)) if os.path.isabs(x) else x
                                               for x in (argv if argv is not None else sys.argv[1:])],
        "lock": "none" if lock is None else "heavy_lock",
        "rows": len(ids),
        "criteria": list(CRITERIA),
        "stage_exit_codes": stage_status,
        "input_manifest_sha256": sha256_file(manifest),
        "output_csv": OUTPUT_CSV,
        "output_csv_sha256": sha256_file(combined),
        "fallback_log_lines": fallback_lines,
        "neutral_fallback_counts": counts,
    }
    (out_dir / "logs" / "timing.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1)}) + "\n")
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[run_part4_baseline] wrote {len(ids) * len(CRITERIA)} rows -> {rel(combined)} "
          f"(sha256 {info['output_csv_sha256'][:16]}...)")
    if not a.skip_validate:
        from scoring import check_part4_output
        return check_part4_output.main(["--manifest", str(manifest), "--scores", str(combined)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
