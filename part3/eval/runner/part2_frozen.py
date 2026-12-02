"""Part 2's frozen inference, as the end-term outputs call it: `part2/scripts/run_inference.sh --batch items.csv --system final`.

    rc, seconds = run(batch_csv, out_dir)          # Part 2's own script, its own environments (P2_PYTHON, ...), its own checks

The submitted Part 2 (`part2/` next to `part3/` in code.zip, or P2_REPO) takes a CSV with one row per clip: `enrollment` (the
speaker's clip; Part 2 transcribes it, picks the donors, converts and builds the anchor itself), `enroll_lang` (hi / ta / en), `text`
(synthesised exactly as given), `lang` (hi / ta), `key` and `out`. The key sets the generation seed: Part 2's
`include.text.seed_for(key)` = int(sha1("<P2_SEED>|<key>")[:8], 16), P2_SEED 42 unless set, + the chunk index. Part 3 gives both
systems the same key for a reply (`reply_key`: the released seed, the pair and the pooled ID), so a reply's two clips share one seed.
A WAV that exists is kept by Part 2 (`pipeline.run` makes only the missing outputs). Paths in the CSV are relative (the enrollment to
the CSV's folder, `out` to --out-dir), so no machine path is written into the outputs.
Part 2's environment variables are passed through unchanged (part2/README.md "Environments": P2_PYTHON, P2_DENOISE_PYTHON,
P2_SEEDVC_PYTHON, P2_MODELS_DIR, P2_LARGE_DIR, P2_SEEDVC_CODE, P2_WORK_DIR, P2_SEED).
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import subprocess
import time
from pathlib import Path

COLUMNS = ("enrollment", "enroll_lang", "text", "lang", "key", "out")
ENROLL_LANGS = ("hi", "ta", "en")             # Part 2's C.ENROLL_LANGS
SYSTEM = "final"                              # Part 2's final system (the other one is its voice-gain baseline)
SCRIPT = Path("scripts") / "run_inference.sh"


def repo() -> Path:
    """Part 2's folder: P2_REPO, else `part2/` next to this repository (the code.zip layout: part2/ and part3/ side by side)"""
    p = os.environ.get("P2_REPO")
    if p:
        return Path(p).resolve()
    return (Path(__file__).resolve().parents[3] / "part2").resolve()


def check_repo(root: Path | None = None) -> Path:
    root = root or repo()
    if not (root / SCRIPT).is_file():
        raise SystemExit(f"Part 2's inference script not found: {root / SCRIPT} (set P2_REPO to the submitted part2/ folder)")
    return root


def p2_seed(key: str) -> int:
    """Part 2's `seed_for(key)` (part2/include/text.py): the seed of a clip whose batch key is `key`"""
    base = int(os.environ.get("P2_SEED") or 42)
    return int(hashlib.sha1(f"{base}|{key}".encode()).hexdigest()[:8], 16)


def reply_key(seed: int, pair: str, pooled_id: str) -> str:
    """The batch key of one reply, the same for both systems: the released seed, the pair and the pooled ID (a reply is a pair's
    pooled ID: two pairs may reuse an ID)"""
    return f"part3|{seed}|{pair}|{pooled_id}"


def batch_text(rows: list[dict]) -> str:
    """The CSV Part 2 reads (columns COLUMNS, one row per clip)"""
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        if r["enroll_lang"] not in ENROLL_LANGS:
            raise ValueError(f"{r['key']}: enroll_lang {r['enroll_lang']!r} is not one of {ENROLL_LANGS}")
        w.writerow({c: r[c] for c in COLUMNS})
    return buf.getvalue()


def run(batch_csv: Path, out_dir: Path, system: str = SYSTEM, log: Path | None = None) -> tuple[int, float]:
    """Part 2's script on a batch -> (return code, seconds). Its output goes to the console and to ``log``."""
    root = check_repo()
    cmd = ["bash", str(root / SCRIPT), "--batch", str(Path(batch_csv).resolve()), "--out-dir", str(Path(out_dir).resolve()),
           "--system", system]
    env = dict(os.environ)
    # the CUDA 12.6 runtime the job loads for vLLM is not Part 2's (its torch wheels carry their own CUDA): keep it off Part 2's path
    env["LD_LIBRARY_PATH"] = ":".join(x for x in env.get("LD_LIBRARY_PATH", "").split(":") if x and "12.6" not in x)
    t0 = time.monotonic()
    with open(log or os.devnull, "a", encoding="utf-8") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            print(f"  [part2] {line}", end="", flush=True)
            fh.write(line)
        rc = p.wait()
    return rc, time.monotonic() - t0


def describe(root: Path | None = None) -> dict:
    """What the outputs record of Part 2: the script, the system, the seed base and the folder's commit (no machine path)"""
    root = root or repo()
    commit = ""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=30, check=False).stdout.strip()
    except Exception:  # noqa: BLE001 - not a checkout (code.zip): no commit
        pass
    return {"script": str(SCRIPT), "system": SYSTEM, "p2_seed_base": int(os.environ.get("P2_SEED") or 42),
            "seed_rule": "seed_for(key) = int(sha1(f'{P2_SEED}|{key}')[:8], 16), + the chunk index; key = part3|<seed>|<pair>|<pooled id>",
            "part2_commit": commit, "found": (root / SCRIPT).is_file()}
