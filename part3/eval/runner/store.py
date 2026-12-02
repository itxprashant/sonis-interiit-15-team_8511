"""Reading and writing run files in config.OUT. JSON for one-object files, JSONL for per-reply traces."""
from __future__ import annotations

import json
import time

from shared import jsonl

from .config import OUT


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(obj, name):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(OUT / name)                                   # atomic: a killed job never leaves half a file


def jload(name, default=None):
    p = OUT / name
    if not p.exists():
        if default is not None: return default
        raise SystemExit(f"missing {p}: run the stage that writes it first")
    return json.loads(p.read_text(encoding="utf-8"))


def write_trace(system, rows, meta):
    """trace_<system>.jsonl (one dict per reply, always with "output") + meta_<system>.json (latency, errors, settings)"""
    OUT.mkdir(parents=True, exist_ok=True)
    jsonl.write(OUT / f"trace_{system}.jsonl", rows, default=str)
    jdump(dict(system=system, n=len(rows), **meta), f"meta_{system}.json")
    log(f"{system}: {len(rows)} rows, {meta.get('errors', 0)} errors, {meta.get('ms_per_reply', 0):.1f} ms/reply")


def read_trace(system):
    p = OUT / f"trace_{system}.jsonl"
    return {r["id"]: r for r in jsonl.read(p)} if p.exists() else {}

