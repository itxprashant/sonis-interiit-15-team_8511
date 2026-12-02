"""The shipped copy of the short-form reader L12 (``weights/sense_lora`` on MuRIL-base, ``weights/sense_lora_large`` on MuRIL-large)
from its trained folder.

Training wrote the training machine's MuRIL folder into each part's ``adapter_config.json`` (``base_model_name_or_path``) and
``heads.pt`` (``lora.base``), and peft's model card (``README.md``) names it too. The shipped copy names the public checkpoint there
instead (``--public``: ``google/muril-base-cased`` by default, ``google/muril-large-cased`` for L12 on MuRIL-large) and leaves the
model cards out (repository documents: never shipped, hashed or counted). Every other byte is the trained folder's. The runtime reads
neither field: ``frontend/planner/sense_pair.py`` loads the base from ``manifest.json`` (``base``) and the adapters' weights and ranks.

``--base PATH``: the trained folder's ``base`` is a link to the shared encoder (L12 on MuRIL-large): the copy does not take the
base's files, and its ``manifest.json`` ``base`` becomes PATH, relative to the copy (``../muril-large-cased``: the shipped encoder
the tagger adapter also sits on, so ``shared/encoder_base.py`` loads it once). Without ``--base`` the trained ``base/`` folder is
copied as it is (L12 on MuRIL-base).

``--verify`` loads every part's heads from both folders and compares each tensor and value except that one string, compares the
adapter configs except that field, and checks that no file of the copy names a machine path.

    python -m eval.release.ship_sense_lora SRC DST [--public ID] [--base PATH] [--verify]      # SRC: the trained folder ($SENSE_LORA); DST: new or empty
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PUBLIC = "google/muril-base-cased"
DOCS = ("README.md",)
MACHINE = (b"/home/", b"/flash/", b"/scratch/")


def _same(a, b, path="") -> list[str]:
    import torch
    if isinstance(a, torch.Tensor):
        return [] if isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu()) else [path]
    if isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            return [path]
        return [d for k in a for d in _same(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return [path]
        return [d for k, (x, y) in enumerate(zip(a, b)) for d in _same(x, y, f"{path}/{k}")]
    return [] if a == b else [path]


def ship(src: Path, dst: Path, verify: bool = False, public: str = PUBLIC, base: str | None = None) -> int:
    import torch
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    if dst.exists() and any(dst.iterdir()):
        print(f"error: {dst} is not empty", file=sys.stderr)
        return 2
    skip_base = base is not None
    ignore = lambda d, names: [n for n in names if n in DOCS or (skip_base and Path(d) == src and n == man["base"])]
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=ignore)
    if skip_base:
        (dst / "manifest.json").write_text(json.dumps(dict(man, base=base), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for p in man["parts"]:
        d = dst / p["dir"]
        cfg_path = d / "adapter_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if "base_model_name_or_path" in cfg:
                cfg["base_model_name_or_path"] = public
                cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        heads = d / "heads.pt"
        st = torch.load(heads, map_location="cpu", weights_only=True)
        if isinstance(st.get("lora"), dict) and "base" in st["lora"]:
            st["lora"]["base"] = public
            torch.save(st, heads)
        if verify:
            a = torch.load(src / p["dir"] / "heads.pt", map_location="cpu", weights_only=True)
            b = torch.load(heads, map_location="cpu", weights_only=True)
            diff = [x for x in _same(a, b) if x != "/lora/base"]
            if diff:
                print(f"error: {p['dir']}/heads.pt differs at {diff}", file=sys.stderr)
                return 1
            ca = json.loads((src / p["dir"] / "adapter_config.json").read_text(encoding="utf-8"))
            cb = json.loads(cfg_path.read_text(encoding="utf-8"))
            if {k: v for k, v in ca.items() if k != "base_model_name_or_path"} != {k: v for k, v in cb.items() if k != "base_model_name_or_path"}:
                print(f"error: {p['dir']}/adapter_config.json differs beyond the base path", file=sys.stderr)
                return 1
    if skip_base and not (dst / base / "config.json").is_file():
        print(f"note: {dst / base} has no config.json yet: place the shared encoder there before use", file=sys.stderr)
    left = [str(f.relative_to(dst)) for f in dst.rglob("*") if f.is_file() and not f.is_symlink()
            and f.stat().st_size < (64 << 20) and any(m in f.read_bytes() for m in MACHINE)]
    if left:
        print(f"error: a machine path is left in {left}", file=sys.stderr)
        return 1
    print(f"shipped {len(man['parts'])} parts to {dst}" + (f" (base {base})" if skip_base else "") + (" (verified)" if verify else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--public", default=PUBLIC, help="the base's public id written into the adapters' configs and heads")
    ap.add_argument("--base", help="the copy's manifest base, relative to it (the shared encoder); the trained base is not copied")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args(argv)
    return ship(a.src, a.dst, a.verify, a.public, a.base)


if __name__ == "__main__":
    raise SystemExit(main())
