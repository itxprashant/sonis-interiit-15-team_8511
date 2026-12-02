"""Before / after latency of the frontend, interleaved per reply (README.md).

    python -m eval.experiments.frontend_speed.measure --tree before=DIR --tree after=DIR --out OUT [--extra FILE ...] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from shared.paths import EVAL_DATA
from shared.rng import rng_for

LOCAL_SETS = ("clean", "devr", "handwritten", "hard", "bhojpuri")
WORKER = Path(__file__).with_name("worker.py")


def replies(extra: list[str] = ()) -> list[dict]:
    """every reply of the local sets and the ``extra`` JSONL files (``text`` or ``tokens``), one row each: id, pair, text, source
    (an id seen before in the same source gets ``#2``, ``#3``, ...: the mined set repeats ids)"""
    rows, seen = [], Counter()
    files = [(s, EVAL_DATA / s / "final.jsonl") for s in LOCAL_SETS] + [(Path(f).stem, Path(f)) for f in extra]
    for source, path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            text = r.get("text") or " ".join(r.get("tokens") or [])
            if text.strip() and r.get("pair") in ("hi-en", "ta-en"):
                rid = f"{source}:{r['id']}"
                seen[rid] += 1
                rows.append({"id": rid if seen[rid] == 1 else f"{rid}#{seen[rid]}", "pair": r["pair"], "text": text, "source": source})
    return rows


class Worker:
    def __init__(self, name: str, tree: str, log_dir: Path):
        env = dict(os.environ, PYTHONPATH=tree)
        self.name, self.tree = name, tree
        self.log = open(log_dir / f"worker_{name}.log", "w", encoding="utf-8")  # noqa: SIM115 - the handle is kept open for the worker's life
        self.p = subprocess.Popen([sys.executable, "-P", "-u", str(WORKER)], cwd=tree, env=env, text=True, encoding="utf-8",
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)

    def ask(self, req: dict) -> dict:
        self.p.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit(f"worker {self.name} died: see worker_{self.name}.log")
        return json.loads(line)

    def close(self):
        try:
            self.p.stdin.write(json.dumps({"op": "quit"}) + "\n"); self.p.stdin.flush()
            self.p.wait(timeout=120)
        except (OSError, subprocess.TimeoutExpired):                # a dead pipe or a hung worker
            self.p.kill()
        self.log.close()


def _dump(obj, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", action="append", required=True, help="NAME=DIR, twice (before, after)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--limit", type=int, default=0, help="measure only the first N replies of the order (smoke)")
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--batch", type=int, default=0, help="then fe.batch over the measured set in chunks of N (0: skip)")
    ap.add_argument("--reuse-single", action="store_true", help="keep OUT/rows.jsonl (a run whose batch step failed): no single calls")
    a = ap.parse_args(argv)
    trees = dict(t.split("=", 1) for t in a.tree)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = replies(a.extra)
    rng_for("frontend_speed", "order").shuffle(rows)
    warm, rows = rows[-a.warmup:] if a.warmup else [], rows[: len(rows) - a.warmup]
    if a.limit:
        rows = rows[: a.limit]
    print(f"{len(rows)} replies measured, {len(warm)} warm-up; trees {trees}", flush=True)
    t0 = time.time()
    workers = {n: Worker(n, d, out) for n, d in trees.items()}
    names = list(workers)
    for w in workers.values():                           # load both (in parallel: each worker loads on its first request)
        w.p.stdin.write(json.dumps({"op": "meta"}) + "\n"); w.p.stdin.flush()
    meta = {"trees": {}, "n": len(rows), "warmup": len(warm), "extra": a.extra, "limit": a.limit}
    for n, w in workers.items():
        m = json.loads(w.p.stdout.readline() or "{}")
        sha = Path(trees[n], ".synced_sha")
        meta["trees"][n] = {"dir": trees[n], "sha": sha.read_text().strip() if sha.exists() else None,
                            "load_seconds": m.get("load_seconds"), "frontend_file": m.get("frontend_file"), "error": m.get("error")}
        if m.get("error"):
            raise SystemExit(f"worker {n} failed to build: {m['error']}")
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    for r in warm:
        for n in names:
            workers[n].ask({"op": "one", "raw": r["text"], "pair": r["pair"]})
    print(f"warm-up done {time.time() - t0:.0f}s", flush=True)
    if a.reuse_single:
        kept = [json.loads(line)["id"] for line in (out / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if kept != [r["id"] for r in rows]:
            raise SystemExit(f"--reuse-single: {out / 'rows.jsonl'} is not this run's set and order ({len(kept)} rows, {len(rows)} here)")
        print(f"single calls kept from {out / 'rows.jsonl'}", flush=True)
    else:
        _single(workers, names, rows, out, t0)
    meta["reuse_single"] = a.reuse_single
    _dump(meta, out / "meta.json")                      # again at the end; written now so a failed batch step keeps it
    if a.batch:
        single = {json.loads(line)["id"]: json.loads(line) for line in (out / "rows.jsonl").read_text(encoding="utf-8").splitlines()}
        failed = [r["id"] for r in rows if any(single[r["id"]][n].get("error") for n in names)]
        skip = set(failed)                              # a reply that raises takes its whole batch down (its single calls are rows)
        brows = [r for r in rows if r["id"] not in skip]
        res = {"skipped_single_errors": failed}
        for n in names:
            outs, ms = [], 0.0
            for s in range(0, len(brows), a.batch):
                chunk = brows[s: s + a.batch]
                got = workers[n].ask({"op": "batch", "raws": [r["text"] for r in chunk], "pairs": [r["pair"] for r in chunk]})
                if got.get("error"):
                    raise SystemExit(f"batch on {n} failed: {got['error']}")
                outs += got["outs"]; ms += got["ms"]
            diff = [r["id"] for r, o in zip(brows, outs) if o != single[r["id"]][n]["out"]]
            res[n] = {"seconds": ms / 1000, "ms_per_reply": ms / max(len(brows), 1), "batch": a.batch, "replies": len(brows),
                      "differ_from_single": len(diff), "differ_ids": diff[:50], "outs": dict(zip([r["id"] for r in brows], outs))}
            print(f"batch {n}: {ms / 1000:.1f}s, {len(diff)} differ from single calls ({len(failed)} replies left out: they raise)", flush=True)
        res["batch_outputs_equal"] = sum(res[names[0]]["outs"][i] != res[names[1]]["outs"][i] for i in res[names[0]]["outs"]) == 0
        _dump(res, out / "batch.json")
    for n, w in workers.items():
        meta["trees"][n]["fe_meta"] = w.ask({"op": "meta"}).get("meta")
        w.close()
    try:
        import torch
        meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        meta["torch"] = torch.__version__
    except ImportError:
        meta["gpu"] = None
    meta["seconds"] = round(time.time() - t0, 1)
    _dump(meta, out / "meta.json")
    print(f"done in {meta['seconds']}s -> {out}", flush=True)


def _single(workers, names, rows, out: Path, t0: float):
    """each reply to both trees, one after the other, the first tree alternating per reply -> OUT/rows.jsonl"""
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for k, r in enumerate(rows):
            row = {"id": r["id"], "pair": r["pair"], "source": r["source"], "chars": len(r["text"]), "words": len(r["text"].split()),
                   "first": names[k % 2]}
            for n in (names if k % 2 == 0 else names[::-1]):
                got = workers[n].ask({"op": "one", "raw": r["text"], "pair": r["pair"]})
                row[n] = {"ms": got.get("ms"), "stages": got.get("stages"), "out": got.get("out"), "error": got.get("error")}
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            if k % 200 == 0:
                f.flush()
                print(f"{k}/{len(rows)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
