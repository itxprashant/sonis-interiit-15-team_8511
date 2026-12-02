"""Leave-one-out over the planner's deciders: the bench `spans` frontend with a subset of frontend.planner.plan.DECIDERS,
written as trace_abl-<name>@<level>.jsonl in OUT_DIR (score with eval.scoring.devr_meaning or `bench score`).

    OUT_DIR=<run> SET=devr SPLIT=hold python -m frontend.experiments.plan_spans.ablate e2e
"""
from __future__ import annotations

import collections
import importlib
import json
import sys

from eval.runner.config import OUT
from eval.runner.frontends import SpanRenderer

P = importlib.import_module("frontend.planner.plan")    # the module (the package exports a function of the same name)

ALL = {n: getattr(P, f) for n, f in {"D7": "_duration", "D9": "_slash", "D12": "_race_k" if hasattr(P, "_race_k") else "_number_suffix", "D13": "_short_form"}.items()
       if hasattr(P, f)}                         # D9 and the full D12 are gone since the trim (README "Trim")
CONFIGS = {"none": (), **{f"no{k}": tuple(v for n, v in ALL.items() if n != k) for k in ALL}}


def main(level):
    for name, deciders in CONFIGS.items():
        P.DECIDERS = deciders
        fe = SpanRenderer(); fe.name = f"abl-{name}"
        fe.run(level)
    P.DECIDERS = tuple(ALL.values())
    n = collections.Counter()                     # decisions the full planner makes, by decider
    with open(OUT / f"trace_spans@{level}.jsonl", encoding="utf-8") as _fh:
        for r in map(json.loads, _fh):
            for d in (r.get("plan") or {}).get("decisions", []): n[d["decision"]] += 1
    print("decisions (full planner):", dict(n))


if __name__ == "__main__":
    main(sys.argv[1])
