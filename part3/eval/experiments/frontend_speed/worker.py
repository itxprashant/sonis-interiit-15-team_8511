"""One tree's frontend behind a pipe (README.md): ``measure.py`` starts it as ``python -P worker.py`` with ``PYTHONPATH=<tree>``, so
``frontend`` and ``tagger`` are that tree's. Requests and replies are JSON lines; the protocol uses the process's original stdout and
everything else printed (libraries, warnings) goes to stderr.

    {"op": "one", "raw": ..., "pair": ...}         -> {"out", "ms", "stages"}
    {"op": "batch", "raws": [...], "pairs": [...]} -> {"outs", "ms"}
    {"op": "meta"}                                 -> {"meta", "tree", "frontend_file"}
    {"op": "quit"}

Only names both trees have are used: ``build_frontend`` and the seams' public methods (timed by wrappers, ``stages``). ``FAKE=1``:
no models (the rules-only tagger, no transliteration, no sense, no fallback), for the CPU test."""
from __future__ import annotations

import json
import os
import sys
import time

_proto = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)                                             # stray prints go to stderr, never into the protocol
sys.stdout = sys.stderr

FAKE = os.environ.get("FAKE") == "1"


def _sync():
    if not FAKE:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()


STAGES: dict[str, float] = {}
_OPEN: dict[str, bool] = {}


def _timed(obj, name: str, key: str):
    """wrap ``obj.name`` (an instance attribute) so each call adds its wall ms to STAGES[key]; nested calls of a timed seam count once"""
    fn = getattr(obj, name, None)
    if fn is None or not callable(fn):
        return

    def wrapper(*a, **k):
        if _OPEN.get(key):                                  # inside another timed call of the same stage (for_reply -> for_batch)
            return fn(*a, **k)
        _OPEN[key] = True
        _sync()
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            _sync()
            STAGES[key] = STAGES.get(key, 0.0) + (time.perf_counter() - t0) * 1000
            _OPEN[key] = False
    setattr(obj, name, wrapper)


def build():
    if FAKE:
        from frontend.renderer.pipeline import SpanFrontend
        from tagger.rule_tagger import RuleTagger
        return SpanFrontend(RuleTagger(), xlit=None, reader=None)
    import torch
    torch.set_num_threads(int(os.environ.get("WORKER_THREADS", "8")))
    from frontend.renderer.pipeline import build_frontend
    env = os.environ
    return build_frontend(env["TAGGER_DIR"], env.get("XLIT_DIR") or None, mlm=env.get("MLM") or None, encoder=env.get("ENCODER") or None)


def instrument(fe):
    if fe.tagger is not None:
        _timed(fe.tagger, "decode", "tag")
    if getattr(fe, "xlit", None) is not None:
        _timed(fe.xlit, "for_reply", "xlit")
        _timed(fe.xlit, "for_batch", "xlit")
    if getattr(fe, "sense", None) is not None:
        _timed(fe.sense, "pick", "sense")
        _timed(fe.sense, "pick_batch", "sense")
    if getattr(fe, "reader", None) is not None:
        _timed(fe.reader, "decide", "fallback")
        _timed(fe.reader, "read", "fallback")


def main():
    t0 = time.perf_counter()
    fe = build()
    load_s = time.perf_counter() - t0
    instrument(fe)
    import frontend
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        if op == "quit":
            break
        try:
            res = handle(fe, op, req)
        except Exception:  # noqa: BLE001 - one bad reply is a row with an error, not a dead worker
            import traceback
            res = {"error": traceback.format_exc(limit=8)}
        if op == "meta":
            res.update(tree=os.environ.get("PYTHONPATH", ""), frontend_file=frontend.__file__, load_seconds=round(load_s, 2))
        _proto.write(json.dumps(res, ensure_ascii=False, sort_keys=True) + "\n")
        _proto.flush()


def handle(fe, op: str, req: dict) -> dict:
    if op == "one":
        STAGES.clear()
        _sync()
        t0 = time.perf_counter()
        out = fe(req["raw"], req.get("pair"))
        _sync()
        return {"out": out, "ms": (time.perf_counter() - t0) * 1000, "stages": {k: round(v, 3) for k, v in STAGES.items()}}
    if op == "batch":
        _sync()
        t0 = time.perf_counter()
        outs = fe.batch(req["raws"], req["pairs"])
        _sync()
        return {"outs": outs, "ms": (time.perf_counter() - t0) * 1000}
    if op == "meta":
        return {"meta": fe.meta()}
    return {"error": f"unknown op {op}"}


if __name__ == "__main__":
    main()
