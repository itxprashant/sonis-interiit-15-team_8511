"""Blend two final_v7 checkpoints of the same variant and schema: theta = base + alpha * (other - base).

    python -m tagger.experiments.final_v7.blend --base runs/B_s4/ckpt_30000.pt --other runs/C2bw_s4/ckpt_8000.pt --alpha 0.5 --out runs/blend_C2bw_a050

Use it only between a model and one fine-tuned FROM it (a warm start: same initial weights), where the straight line between the
two stays in one basin. Writes <out>/ckpt_blend.pt plus meta.json and the tokenizer copied from --other's folder, so tagger/v7.py
and the bench load it as any checkpoint.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True); ap.add_argument("--other", type=Path, required=True)
    ap.add_argument("--alpha", type=float, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    b, o = torch.load(a.base, map_location="cpu"), torch.load(a.other, map_location="cpu")
    if set(b) != set(o): raise SystemExit("the two checkpoints have different layers")
    out = {k: (b[k] + a.alpha * (o[k] - b[k])) if b[k].is_floating_point() else o[k] for k in b}
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out / "ckpt_blend.pt")
    src = a.other.parent
    for f in src.iterdir():
        if f.name.endswith(".json") or f.name.startswith("tokenizer") or f.name in ("vocab.txt", "special_tokens_map.json"):
            if f.name not in ("dev.jsonl", "loss.jsonl"): shutil.copy(f, a.out / f.name)
    meta = json.load(open(a.out / "meta.json", encoding="utf-8")) if (a.out / "meta.json").exists() else {}
    meta["blend"] = dict(base=str(a.base), other=str(a.other), alpha=a.alpha)
    json.dump(meta, open(a.out / "meta.json", "w", encoding="utf-8"), indent=1, sort_keys=True)
    print(f"blend alpha {a.alpha}: {a.out / 'ckpt_blend.pt'}")


if __name__ == "__main__":
    main()
