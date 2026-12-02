"""A LoRA tagger run's checkpoint -> an adapter checkpoint for the shared frozen base (2 Dec 2026).

    python -m tagger.export_adapter runs/LL8f_lr5e-5/ckpt_16000.pt models/taggers/lora_large [--base models/encoders/muril-large-cased]

A LoRA run that also trained its LayerNorms / biases (``--lora-train-norms``) saves its whole state, the frozen encoder matrices
included. The adapter keeps only what training changed: the LoRA matrices, the heads, and (norms runs) the LayerNorms, biases and
position / token-type embeddings. ``tagger.load`` / ``V7Tagger`` open it on a view of the shared base (``shared/encoder_base.py``),
the folder named by ``--base`` (default: the run's own encoder in meta.json). Writes ``ckpt_adapter.pt``, ``meta.json`` (with
``encoder`` = the base and ``adapter_of`` = the source checkpoint) and the tokenizer files; prints sizes.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

NORM_KEYS = ("LayerNorm", "position_embeddings", "token_type_embeddings")


def trained(key: str, norms: bool) -> bool:
    if not key.startswith("enc."): return True                  # heads, CRF
    if "lora_" in key: return True
    return norms and (any(t in key for t in NORM_KEYS) or key.endswith(".bias"))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--base", default="")
    a = ap.parse_args(argv)
    meta = json.loads((a.ckpt.parent / "meta.json").read_text(encoding="utf-8"))
    args = meta.get("args") or {}
    if not args.get("lora"): raise SystemExit(f"{a.ckpt}: not a LoRA run (meta args lora = {args.get('lora')})")
    norms = bool(args.get("lora_train_norms"))
    state = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    keep = {k: v for k, v in state.items() if trained(k, norms)}
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(keep, a.out / "ckpt_adapter.pt")
    meta = dict(meta, encoder=a.base or meta.get("encoder"), adapter_of=str(a.ckpt))
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    for f in a.ckpt.parent.iterdir():
        if f.name.startswith(("tokenizer", "special_tokens", "vocab")): shutil.copy(f, a.out / f.name)
    mb = lambda d: sum(v.numel() * v.element_size() for v in d.values()) / 2 ** 20
    print(f"{a.ckpt} -> {a.out / 'ckpt_adapter.pt'}: {len(keep)} of {len(state)} tensors, {mb(keep):.1f} of {mb(state):.1f} MB "
          f"(norms {norms}); base {meta['encoder']}")


if __name__ == "__main__":
    main()
