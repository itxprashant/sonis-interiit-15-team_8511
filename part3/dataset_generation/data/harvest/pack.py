"""Fetch KEEP sources, sample seed 4, write a compact tarball for a slow box."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

from dataset_generation.data.harvest.assemble import assemble
from dataset_generation.data.harvest.const import (
    BY_SLICE,
    CANDIDATES_PATH,
    DATA,
    HARVEST_SEED,
    KEEP_SOURCES,
    LID_PATH,
    MANIFEST_PATH,
    MIX_MODEL,
    PACK_TAR,
    PARSED,
    POOL_PATH,
    RAW,
    SOURCE_ORDER,
    STATS_PATH,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from dataset_generation.data.harvest.download import fetch_all, sha256_file
from dataset_generation.data.harvest.sources import PARSERS
from dataset_generation.data.harvest.split import split_pool

_COMPACT = (
    POOL_PATH,
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    LID_PATH,
    CANDIDATES_PATH,
    STATS_PATH,
    MANIFEST_PATH,
)


def _parse_keep() -> None:
    PARSED.mkdir(parents=True, exist_ok=True)
    from dataset_generation.data.harvest.assemble import _tag, _write_jsonl

    for src in SOURCE_ORDER:
        if src not in KEEP_SOURCES or src == "ta_mix":
            continue
        fn = PARSERS.get(src)
        if fn is None:
            continue
        try:
            rows = fn()
        except Exception as exc:  # noqa: BLE001 - a failing item is recorded, the run goes on
            print(f"parsed {src}: FAIL {exc}")
            rows = []
        rows = [_tag(r) if "slice" not in r else r for r in rows]
        _write_jsonl(PARSED / f"{src}.jsonl", rows)
        print(f"parsed {src}: {len(rows)}")


def _snapshot_model(dest: Path, model_id: str = MIX_MODEL) -> Path | None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface_hub missing; skip model snapshot")
        return None
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model_id, local_dir=str(dest))
    print(f"model {model_id} → {dest}")
    return dest


def pack(
    *,
    force: bool = False,
    mix: bool = False,
    with_model: bool = False,
    tarball: bool = True,
    mix_n: int | None = None,
) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    recs = fetch_all(force=force, only=KEEP_SOURCES)
    MANIFEST_PATH.write_text(
        json.dumps({"harvest_seed": HARVEST_SEED, "artifacts": recs}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    failed = [r for r in recs if not r.get("ok")]
    print(f"fetch {len(recs) - len(failed)}/{len(recs)} ok, seed={HARVEST_SEED}")
    _parse_keep()
    if mix:
        from dataset_generation.data.harvest.mix_ta import mix as run_mix

        local = RAW / "nllb" if (RAW / "nllb").is_dir() else None
        kwargs = {"local_dir": local}
        if mix_n is not None:
            kwargs["n"] = mix_n
        run_mix(**kwargs)
    assemble(from_parsed=True, reparse=())
    split_pool()
    if with_model:
        _snapshot_model(RAW / "nllb")
    if not tarball:
        return PACK_TAR
    PACK_TAR.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(PACK_TAR, "w:gz") as tf:
        for path in _COMPACT:
            if path.is_file():
                tf.add(path, arcname=f"tagging_pool/{path.name}")
        if BY_SLICE.is_dir():
            tf.add(BY_SLICE, arcname="tagging_pool/by_slice")
        if PARSED.is_dir():
            for fp in sorted(PARSED.glob("*.jsonl")):
                if fp.stat().st_size:
                    tf.add(fp, arcname=f"tagging_pool/parsed/{fp.name}")
        if with_model and (RAW / "nllb").is_dir():
            tf.add(RAW / "nllb", arcname="tagging_pool/raw/nllb")
        readme = (
            f"rime tagging carriers\n"
            f"harvest_seed={HARVEST_SEED}\n"
            f"unpack: tar xzf rime-tn-carriers.tar.gz -C dataset_generation/data\n"
            f"then dataset_generation/data/tagging_pool/{{pool,train,val,test}}.jsonl are ready. Raw dumps are not in this tar.\n"
        )
        info = tarfile.TarInfo(name="tagging_pool/PACK.txt")
        payload = readme.encode("utf-8")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    digest = sha256_file(PACK_TAR)
    print(f"pack {PACK_TAR} ({PACK_TAR.stat().st_size} bytes sha256={digest[:12]})")
    return PACK_TAR
