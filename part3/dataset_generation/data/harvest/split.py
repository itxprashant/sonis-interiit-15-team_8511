"""Stratified 85/5/10 split of the tagged pool. Seed 4. Not the scorer val."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.harvest.assemble import language_report
from dataset_generation.data.harvest.const import (
    BY_SLICE,
    POOL_PATH,
    SPLIT_CELL_MIN,
    STATS_PATH,
    TEST_FRAC,
    TEST_PATH,
    TRAIN_PATH,
    VAL_FRAC,
    VAL_PATH,
)
from shared.rng import rng_for, seeded_shuffle

ROW_FIELDS = (
    "id",
    "text",
    "source",
    "licence",
    "slice",
    "script",
    "matrix_lang",
    "nsw_buckets",
    "primary_nsw_bucket",
    "coarse_classes",
    "has_inject",
    "n_words",
    "langs",
    "text_sha256",
    "split",
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            obj = {k: r.get(k) for k in ROW_FIELDS}
            f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratum_key(row: dict) -> tuple[str, str, str]:
    return (row["slice"], row["script"], row["primary_nsw_bucket"])


def cell_quota(n: int) -> tuple[int, int]:
    if n < SPLIT_CELL_MIN:
        return 0, 0
    n_test = round(n * TEST_FRAC)
    n_val = round(n * VAL_FRAC)
    n_test = max(n_test, 1)
    n_val = max(n_val, 1)
    if n_val + n_test >= n:
        n_test = min(n_test, max(1, n // 3))
        n_val = min(n_val, max(1, n - n_test - 1))
        if n_val + n_test >= n:
            return 0, 0
    return n_val, n_test


def _assign_cell(rows: list[dict]) -> None:
    n_val, n_test = cell_quota(len(rows))
    if n_val == 0 and n_test == 0:
        for r in rows:
            r["split"] = "train"
        return
    sl, sc, bucket = stratum_key(rows[0])
    ordered = seeded_shuffle(rows, rng_for("split", sl, sc, bucket))
    inject = [r for r in ordered if r.get("has_inject")]
    natural = [r for r in ordered if not r.get("has_inject")]
    holdout = n_val + n_test
    max_inject = holdout // 2
    inject_hold = inject[:max_inject]
    natural_hold = natural[: holdout - len(inject_hold)]
    if len(natural_hold) + len(inject_hold) < holdout:
        inject_hold = inject[: holdout - len(natural_hold)]
    hold = seeded_shuffle(
        natural_hold + inject_hold, rng_for("split", sl, sc, bucket, "hold")
    )
    test_rows = hold[:n_test]
    val_rows = hold[n_test : n_test + n_val]
    hold_ids = {r["id"] for r in test_rows} | {r["id"] for r in val_rows}
    for r in test_rows:
        r["split"] = "test"
    for r in val_rows:
        r["split"] = "val"
    for r in ordered:
        if r["id"] not in hold_ids:
            r["split"] = "train"


def split_rows(rows: list[dict]) -> dict[str, list[dict]]:
    cells: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    copies = [dict(r) for r in rows]
    for r in copies:
        cells[stratum_key(r)].append(r)
    for key in sorted(cells):
        _assign_cell(cells[key])
    out = {"train": [], "val": [], "test": []}
    for r in copies:
        out[r["split"]].append(r)
    for split, part in out.items():
        out[split] = sorted(part, key=lambda r: r["id"])
    return out


def split_pool(*, pool_path: Path = POOL_PATH) -> dict:
    rows = read_jsonl(pool_path)
    parts = split_rows(rows)
    write_jsonl(TRAIN_PATH, parts["train"])
    write_jsonl(VAL_PATH, parts["val"])
    write_jsonl(TEST_PATH, parts["test"])
    BY_SLICE.mkdir(parents=True, exist_ok=True)
    for old in BY_SLICE.glob("*.jsonl"):
        old.unlink()
    by_slice: dict[str, list[dict]] = defaultdict(list)
    for group in parts.values():
        for r in group:
            by_slice[r["slice"]].append(r)
    for sl in sorted(by_slice):
        write_jsonl(BY_SLICE / f"{sl}.jsonl", sorted(by_slice[sl], key=lambda r: r["id"]))
    stats = {}
    if STATS_PATH.is_file():
        stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    stats["splits"] = {
        name: {
            "n": len(group),
            "frac": round(len(group) / max(len(rows), 1), 4),
            "by_slice": dict(Counter(r["slice"] for r in group)),
            "inject": sum(1 for r in group if r.get("has_inject")),
            **language_report(group),
        }
        for name, group in parts.items()
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, group in parts.items():
        print(f"{name} {len(group)}")
    return parts
