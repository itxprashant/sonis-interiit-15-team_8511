"""Write UTMOSv2 scores into an --aux_cache npz so `naturalness.score --model e52` can use the exact UTMOSv2 values.

Run with the interpreter that has `utmosv2` installed (a separate environment from the scorer's; see
docs/END_TERM_RUNBOOK.md), then pass the file to the scorer:

    <utmosv2 python> tools/make_utmosv2_cache.py --input_manifest inputs/manifest.csv --output outputs/aux_cache.npz
    python -m naturalness.score --model e52 --input_manifest inputs/manifest.csv \
        --output_scores outputs/naturalness.csv --aux_cache outputs/aux_cache.npz

Same procedure as the in-process path of naturalness/score.py: mono 16 kHz (cut at 30 s, padded to 1 s), PCM_16 temp file,
5 folds (0 to 4) of the fusion_stage3 model, seed 0, num_repetitions 1, CPU, mean of the five predictions, key
`utmos2/<clip_id>`. Keys already in --output (for example `aes_pc/`, `aes_pq/`) are kept.
Weights: the package downloads with `wget`; if it is missing, fetch fold{0..4}_s42_best_model.pth from
https://huggingface.co/sarulab-speech/UTMOSv2/resolve/main/ into ~/.cache/utmosv2/models/fusion_stage3/.
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR, MAX_S = 16_000, 30.0


def load16k(path: Path) -> np.ndarray:
    a, sr = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        a = resample_poly(a, SR // g, int(sr) // g).astype(np.float32)
    return a[: int(MAX_S * SR)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    import torch
    import utmosv2
    torch.set_num_threads(args.threads)

    rows = list(csv.DictReader(args.input_manifest.open(encoding="utf-8-sig", newline="")))
    base = args.input_manifest.parent
    out = dict(np.load(args.output)) if args.output.exists() else {}
    todo = []
    for r in rows:
        key = f"utmos2/{r['clip_id']}"
        p = Path(r["audio_path"])
        if not p.is_absolute() and not p.exists():
            p = base / p
        if key in out:
            continue
        if not p.exists():
            print(f"skip {r['clip_id']}: missing file {p}", file=sys.stderr)
            continue
        todo.append((r["clip_id"], p))
    names: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as td:
        for cid, p in todo:
            try:
                w = load16k(p)
            except Exception as e:
                print(f"skip {cid}: {e}", file=sys.stderr)
                continue
            if len(w) < SR:
                w = np.pad(w, (0, SR - len(w)))
            fn = f"{len(names):05d}.wav"
            sf.write(str(Path(td) / fn), w, SR, subtype="PCM_16")
            names[fn] = cid
        scores: dict[str, list[float]] = {}
        for fold in range(5) if names else ():
            torch.manual_seed(0)
            m = utmosv2.create_model(pretrained=True, fold=fold, device="cpu")
            preds = m.predict(input_dir=td, num_repetitions=1, device="cpu", batch_size=16, num_workers=0, verbose=False)
            for d in preds:
                scores.setdefault(names[Path(d["file_path"]).name], []).append(float(d["predicted_mos"]))
            print(f"fold {fold} done", file=sys.stderr, flush=True)
    for cid, v in scores.items():
        out[f"utmos2/{cid}"] = np.float64(np.mean(v))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **out)
    print(f"wrote {len(scores)} new utmos2 scores ({len(out)} keys) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
