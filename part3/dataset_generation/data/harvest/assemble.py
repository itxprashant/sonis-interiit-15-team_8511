"""Seeded sample, inject, clip. Does not emit train/val/test."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from dataset_generation.data.harvest.coarse import coarse_tag
from dataset_generation.data.harvest.const import (
    CANDIDATES_PATH,
    CELL_FLOOR,
    DATA,
    HARVEST_SEED,
    KEEP_CELLS,
    KEEP_SOURCES,
    LID_PATH,
    LID_TAKE,
    LID_TARGET,
    NSW_PRIORITY,
    PARSED,
    POOL_PATH,
    POOL_TARGET,
    SLICE_SCRIPT_QUOTA,
    SOURCE_ORDER,
    STATS_PATH,
)
from dataset_generation.data.harvest.inject import inject_into
from dataset_generation.data.harvest.sources import PARSERS, parse_all
from dataset_generation.data.harvest.text import langs_for, text_hash, unicode_ok
from shared.rng import rng_for, seeded_take


def _tag(row: dict) -> dict:
    tagged = coarse_tag(
        row["text"],
        matrix_hint=row["matrix_lang"],
        name_source=bool(row.get("name_source")),
    )
    out = dict(row)
    out.update(tagged)
    out["langs"] = list(langs_for(out["slice"]))
    return out


def _blocked_hashes() -> set[str]:
    """text hashes of the retired scorer val set: its rows stay out of the pool, so a rebuilt pool is unchanged"""
    return set((Path(__file__).parent / "blocked_hashes.txt").read_text(encoding="utf-8").split())


def _dedup(rows: list[dict], blocked: set[str]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    by_src = {s: [r for r in rows if r["source"] == s] for s in SOURCE_ORDER}
    rest = [r for r in rows if r["source"] not in by_src]
    ordered = []
    for s in SOURCE_ORDER:
        ordered.extend(sorted(by_src.get(s, []), key=lambda r: r["id"]))
    ordered.extend(sorted(rest, key=lambda r: r["id"]))
    for r in ordered:
        h = text_hash(r["text"])
        if h in seen or h in blocked:
            continue
        seen.add(h)
        r = dict(r)
        r["text_sha256"] = h
        out.append(r)
    return out


def allocate_weighted(
    n: int, avail: dict[str, int], weights: dict[str, int]
) -> dict[str, int]:
    """Split n across keys. Equal weights → equal shares; higher weight → more. Cap at avail."""
    keys = [k for k in sorted(avail) if avail[k] > 0 and weights.get(k, 0) > 0]
    out = {k: 0 for k in keys}
    leftover = n
    while leftover > 0:
        active = [k for k in keys if out[k] < avail[k]]
        if not active:
            break
        wsum = sum(weights[k] for k in active)
        ideal = {k: leftover * weights[k] / wsum for k in active}
        take = {k: min(int(ideal[k]), avail[k] - out[k]) for k in active}
        frac_rem = leftover - sum(int(ideal[k]) for k in active)
        for k in sorted(active, key=lambda x: (ideal[x] - int(ideal[x]), x), reverse=True):
            if frac_rem <= 0:
                break
            if take[k] >= avail[k] - out[k]:
                continue
            take[k] += 1
            frac_rem -= 1
        step = sum(take.values())
        if step <= 0:
            k = max(active, key=lambda x: (weights[x], x))
            out[k] += 1
            leftover -= 1
            continue
        for k, v in take.items():
            out[k] += v
        leftover -= step
    return out


def _quota_key(row: dict) -> tuple[str, str]:
    sl, sc = row["slice"], row["script"]
    if sl == "bho":
        return ("bho", "*")
    return (sl, sc)


def _cell_weight(slice_name: str, script: str, source: str) -> int:
    exact = {(sl, sc, src): w for sl, sc, src, w in KEEP_CELLS}
    if (slice_name, script, source) in exact:
        return exact[(slice_name, script, source)]
    return exact.get((slice_name, "*", source), 0)


def _keep_row(row: dict) -> bool:
    if row.get("source") not in KEEP_SOURCES:
        return False
    if not unicode_ok(row.get("text") or ""):
        return False
    return _cell_weight(row["slice"], row["script"], row["source"]) > 0


def _nsw_take(rows: list[dict], k: int, sl: str, sc: str, src: str) -> list[dict]:
    if k <= 0:
        return []
    by_nsw: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_nsw[r["primary_nsw_bucket"]].append(r)
    take: list[dict] = []
    leftover: list[dict] = []
    for bucket in NSW_PRIORITY:
        part = by_nsw.get(bucket, [])
        floor = min(CELL_FLOOR, len(part), k - len(take)) if part else 0
        got = seeded_take(part, floor, rng_for("keep", sl, sc, src, bucket, "floor"))
        take.extend(got)
        got_ids = {r["id"] for r in got}
        leftover.extend(r for r in part if r["id"] not in got_ids)
    need = k - len(take)
    if need > 0:
        take.extend(seeded_take(leftover, need, rng_for("keep", sl, sc, src, "fill")))
    return take


def _fill_keep(rows: list[dict]) -> list[dict]:
    buckets: dict[tuple[str, str], dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        buckets[_quota_key(r)][r["source"]].append(r)
    chosen: list[dict] = []
    chosen_ids: set[str] = set()
    for sl, sc, n in SLICE_SCRIPT_QUOTA:
        src_rows = buckets.get((sl, sc), {})
        avail = {src: len(rs) for src, rs in src_rows.items()}
        weights = {src: _cell_weight(sl, sc, src) for src in avail}
        alloc = allocate_weighted(n, avail, weights)
        for src in sorted(alloc):
            got = _nsw_take(src_rows[src], alloc[src], sl, sc, src)
            for r in got:
                if r["id"] not in chosen_ids:
                    chosen.append(r)
                    chosen_ids.add(r["id"])
    return chosen


def _clip(rows: list[dict]) -> list[dict]:
    if len(rows) <= POOL_TARGET:
        return sorted(rows, key=lambda r: r["id"])
    mix = [r for r in rows if r["primary_nsw_bucket"] == "mix-only"]
    rest = [r for r in rows if r["primary_nsw_bucket"] != "mix-only"]
    kept = list(rest)
    overflow = len(kept) + len(mix) - POOL_TARGET
    cell_count = Counter((r["slice"], r["script"], r["primary_nsw_bucket"]) for r in rows)

    def drop_from(cands: list[dict], need: int, tag: str) -> set[str]:
        droppable = []
        counts = Counter(cell_count)
        for r in seeded_take(cands, len(cands), rng_for("clip", tag)):
            key = (r["slice"], r["script"], r["primary_nsw_bucket"])
            if counts[key] > CELL_FLOOR:
                droppable.append(r)
                counts[key] -= 1
            if len(droppable) >= need:
                break
        return {r["id"] for r in droppable[:need]}

    drop_ids = drop_from(mix, max(overflow, 0), "mix") if overflow > 0 else set()
    kept = [r for r in rest + mix if r["id"] not in drop_ids]
    still = len(kept) - POOL_TARGET
    if still > 0:
        drop_ids |= drop_from([r for r in kept if r["primary_nsw_bucket"] != "mix-only"], still, "core")
        kept = [r for r in kept if r["id"] not in drop_ids]
    return sorted(kept[:POOL_TARGET], key=lambda r: r["id"])


def _lid(remainder: list[dict], pool_ids: set[str]) -> list[dict]:
    leftover = [
        r
        for r in remainder
        if r["id"] not in pool_ids and r.get("source") in KEEP_SOURCES
    ]
    taken: list[dict] = []
    taken_ids: set[str] = set()
    for src, k in LID_TAKE.items():
        part = [r for r in leftover if r["source"] == src and r["id"] not in taken_ids]
        got = seeded_take(part, k, rng_for("lid", src))
        taken.extend(got)
        taken_ids.update(r["id"] for r in got)
    if len(taken) < LID_TARGET:
        rest = [r for r in leftover if r["id"] not in taken_ids]
        taken.extend(seeded_take(rest, LID_TARGET - len(taken), rng_for("lid", "fill")))
    return sorted(taken[:LID_TARGET], key=lambda r: r["id"])


def load_parsed() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for src in SOURCE_ORDER:
        path = PARSED / f"{src}.jsonl"
        rows: list[dict] = []
        if path.is_file() and path.stat().st_size:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        out[src] = rows
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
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
    )
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            obj = {k: r.get(k) for k in fields}
            f.write(json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n")


def language_report(rows: list[dict]) -> dict:
    n = max(len(rows), 1)
    slice_c = Counter(r["slice"] for r in rows)
    matrix_c = Counter(r["matrix_lang"] for r in rows)
    cover = Counter()
    for r in rows:
        for lang in r.get("langs") or langs_for(r["slice"]):
            cover[lang] += 1
    pct = lambda c: {k: round(100.0 * v / n, 2) for k, v in sorted(c.items())}
    return {
        "n": len(rows),
        "slice_n": dict(sorted(slice_c.items())),
        "slice_pct": pct(slice_c),
        "matrix_n": dict(sorted(matrix_c.items())),
        "matrix_pct": pct(matrix_c),
        "coverage_n": dict(sorted(cover.items())),
        "coverage_pct": pct(cover),
    }


def assemble(
    *,
    parsed: dict[str, list[dict]] | None = None,
    from_parsed: bool = True,
    reparse: tuple[str, ...] = ("civicdex",),
) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    PARSED.mkdir(parents=True, exist_ok=True)
    if parsed is None and from_parsed:
        parsed = load_parsed()
        if not any(parsed.values()):
            parsed = parse_all()
            reparse = tuple(SOURCE_ORDER)
    elif parsed is None:
        parsed = parse_all()
        reparse = tuple(SOURCE_ORDER)
    blocked = _blocked_hashes()
    all_rows: list[dict] = []
    reparse_set = frozenset(reparse)
    for src in SOURCE_ORDER:
        rows = parsed.get(src, [])
        if src in reparse_set:
            fn = PARSERS.get(src)
            rows = fn() if fn else []
            rows = [_tag(r) for r in rows]
            _write_jsonl(PARSED / f"{src}.jsonl", rows)
        elif rows and "slice" not in rows[0]:
            rows = [_tag(r) for r in rows]
            _write_jsonl(PARSED / f"{src}.jsonl", rows)
        all_rows.extend(rows)
    all_rows = _dedup(all_rows, blocked)
    kept = [r for r in all_rows if _keep_row(r)]
    _write_jsonl(CANDIDATES_PATH, kept)
    filled = _fill_keep(kept)
    filled = inject_into(filled)
    pool = _clip(filled)
    lid = _lid(all_rows, {r["id"] for r in pool})
    _write_jsonl(POOL_PATH, pool)
    _write_jsonl(LID_PATH, lid)
    slice_n = Counter()
    for sl, _, n in SLICE_SCRIPT_QUOTA:
        slice_n[sl] += n
    quota_total = max(sum(slice_n.values()), 1)
    stats = {
        "harvest_seed": HARVEST_SEED,
        "pool": language_report(pool),
        "lid": language_report(lid),
        "by_source_pool": dict(Counter(r["source"] for r in pool)),
        "by_source_lid": dict(Counter(r["source"] for r in lid)),
        "inject": sum(1 for r in pool if r.get("has_inject")),
        "cells": {
            f"{s}|{c}|{b}": n
            for (s, c, b), n in sorted(
                Counter((r["slice"], r["script"], r["primary_nsw_bucket"]) for r in pool).items()
            )
        },
        "by_cell_source": {
            f"{s}|{c}|{src}": n
            for (s, c, src), n in sorted(
                Counter((r["slice"], r["script"], r["source"]) for r in pool).items()
            )
        },
        "target_slice_pct": {
            k: round(100.0 * v / quota_total, 2) for k, v in sorted(slice_n.items())
        },
        "missing_sources": {
            "indiccmix": "gated Hugging Face (401)",
            "vaani_bho": "gated Hugging Face; bho quota filled from BHLTR",
            "codemixed_bho": "Zenodo embargoed until 2027-01-01; quota moved to BHLTR",
            "l3cube": "audit drop",
            "hiner": "audit drop",
            "en_latin": "in KEEP_CELLS (massive+cucom) for native English latin",
            "blue_machines": "HF 401",
            "sentimix": "not fetched",
            "dravidian_codemix": "subset of tanglish; latin skipped",
            "ta_mix": "NLLB island mix; python -m dataset_generation.data.harvest mix",
        },
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(stats["pool"], indent=2))
    print(json.dumps(stats["by_source_pool"], indent=2))
    print(f"pool {len(pool)} → {POOL_PATH}")
    print(f"lid  {len(lid)} → {LID_PATH}")
    return stats
