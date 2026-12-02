"""100-row CSVs per slice × script × source. Seed 4. Not gold."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from dataset_generation.data.harvest.assemble import load_parsed
from dataset_generation.data.harvest.const import (
    AUDIT_PATH,
    PARSED,
    POOL_PATH,
    SOURCE_ORDER,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from shared.rng import rng_for, seeded_take

N = 100
FIELDS = (
    "id",
    "text",
    "slice",
    "script",
    "source",
    "licence",
    "matrix_lang",
    "n_words",
    "primary_nsw_bucket",
    "coarse_classes",
    "in_pool",
    "split",
)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.is_file() or path.stat().st_size == 0:
        return rows
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def csv_name(slice_name: str, script: str, source: str) -> str:
    return f"{slice_name}_{script}_{source}.csv"


def write_audit(*, parsed: dict[str, list[dict]] | None = None) -> list[Path]:
    parsed = parsed if parsed is not None else load_parsed()
    if not any(parsed.values()):
        raise FileNotFoundError(f"no parsed jsonl under {PARSED}")
    pool_ids = {r["id"] for r in _read_jsonl(POOL_PATH)}
    split_of: dict[str, str] = {}
    for name, path in (("train", TRAIN_PATH), ("val", VAL_PATH), ("test", TEST_PATH)):
        for r in _read_jsonl(path):
            split_of[r["id"]] = name
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for src in SOURCE_ORDER:
        for r in parsed.get(src, []):
            sl = r.get("slice") or "unknown"
            sc = r.get("script") or "unknown"
            groups[(sl, sc, r.get("source") or src)].append(r)
    AUDIT_PATH.mkdir(parents=True, exist_ok=True)
    for old in AUDIT_PATH.glob("*.csv"):
        old.unlink()
    written: list[Path] = []
    index_rows: list[dict] = []
    for sl, sc, src in sorted(groups):
        rows = groups[(sl, sc, src)]
        sample = seeded_take(rows, N, rng_for("audit", sl, sc, src))
        path = AUDIT_PATH / csv_name(sl, sc, src)
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in sample:
                w.writerow(
                    {
                        "id": r.get("id", ""),
                        "text": r.get("text", ""),
                        "slice": sl,
                        "script": sc,
                        "source": src,
                        "licence": r.get("licence", ""),
                        "matrix_lang": r.get("matrix_lang", ""),
                        "n_words": r.get("n_words", ""),
                        "primary_nsw_bucket": r.get("primary_nsw_bucket", ""),
                        "coarse_classes": " ".join(r.get("coarse_classes") or []),
                        "in_pool": "1" if r.get("id") in pool_ids else "0",
                        "split": split_of.get(r.get("id") or "", ""),
                    }
                )
        written.append(path)
        index_rows.append(
            {
                "csv": path.name,
                "language": sl,
                "script": sc,
                "dataset": src,
                "n_parsed_cell": len(rows),
                "n_sampled": len(sample),
                "n_in_pool_cell": sum(1 for r in rows if r.get("id") in pool_ids),
            }
        )
        print(f"{path.name}\t{len(sample)}/{len(rows)}")
    idx = AUDIT_PATH / "_index.csv"
    with idx.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "csv",
                "language",
                "script",
                "dataset",
                "n_parsed_cell",
                "n_sampled",
                "n_in_pool_cell",
            ],
        )
        w.writeheader()
        w.writerows(index_rows)
    print(f"audit {len(written)} csv → {AUDIT_PATH}")
    return written
