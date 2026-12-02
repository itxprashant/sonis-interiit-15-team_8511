"""python -m dataset_generation.data.harvest fetch|assemble|split|audit|mix|pack|all|recreate"""

from __future__ import annotations

import argparse
import json

from dataset_generation.data.harvest.assemble import assemble
from dataset_generation.data.harvest.audit import write_audit
from dataset_generation.data.harvest.const import HARVEST_SEED, MANIFEST_PATH
from dataset_generation.data.harvest.download import fetch_all
from dataset_generation.data.harvest.split import split_pool


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dataset_generation.data.harvest")
    p.add_argument(
        "cmd",
        nargs="?",
        default="all",
        choices=("fetch", "assemble", "split", "audit", "mix", "pack", "all", "recreate"),
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip", default="", help="comma-separated source names to skip")
    p.add_argument("--mix", action="store_true", help="NLLB island-mix Tamil into ta-en (pack/mix)")
    p.add_argument("--with-model", action="store_true", help="snapshot NLLB into the pack tarball")
    p.add_argument("--no-tarball", action="store_true")
    p.add_argument("--mix-n", type=int, default=None, help="Tamil mix row cap (default MIX_N)")
    args = p.parse_args(argv)
    skip = frozenset(s.strip() for s in args.skip.split(",") if s.strip())
    if args.cmd == "split":
        split_pool()
        return 0
    if args.cmd == "audit":
        write_audit()
        return 0
    if args.cmd == "mix":
        from dataset_generation.data.harvest.mix_ta import mix as run_mix

        run_mix(**({} if args.mix_n is None else {"n": args.mix_n}))
        return 0
    if args.cmd == "pack":
        from dataset_generation.data.harvest.pack import pack as write_pack

        write_pack(
            force=args.force,
            mix=args.mix,
            with_model=args.with_model,
            tarball=not args.no_tarball,
            mix_n=args.mix_n,
        )
        return 0
    if args.cmd in {"fetch", "all", "recreate"}:
        recs = fetch_all(force=args.force, skip=skip)
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {"harvest_seed": HARVEST_SEED, "artifacts": recs}
        MANIFEST_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        failed = [r for r in recs if not r.get("ok")]
        print(f"fetch {len(recs) - len(failed)}/{len(recs)} ok, seed={HARVEST_SEED}")
        if args.cmd == "fetch":
            return 0 if not failed else 1
    assemble()
    if args.cmd in {"all", "recreate"}:
        split_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
