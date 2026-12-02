"""dev-R tune forms a candidate reads wrongly alone (the context around the form; tune only, never hold).

    python -m frontend.experiments.short_sense_pair.errors ARM [RUN ...]          # a phase-2 arm's runs
    python -m frontend.experiments.short_sense_pair.errors CANDIDATE              # a phase-3 candidate (report3 names: cfg/head[/ens][+...][~prior])
"""
from __future__ import annotations

import sys

from . import evalsets
from .report import pick
from .report2 import ROOT, _scores


def main():
    arm, ks = sys.argv[1], sys.argv[2:] or ["1", "2", "3"]
    its = [it for it in evalsets.devr() if it["split"] == "tune"]
    if "/" in arm:
        from . import report3
        cfgs = report3._configs()
        runs = {n: _scores(s, "devr") for n, s in report3._cand(arm, report3._candidates(cfgs), cfgs).items()}
    else:
        runs = {k: _scores(ROOT / f"{arm}_r{k}", "devr") for k in ks}
    for it in its:
        ps = {k: pick(runs[k][it["id"]]) for k in runs if it["id"] in runs[k]}
        bad = [k for k, p in ps.items() if p[0] != it["sense"]]
        if not bad:
            continue
        w, i = it["words"], it["i"]
        ctx = " ".join(w[max(0, i - 6): i]) + " [[" + w[i] + "]] " + " ".join(w[i + 1: i + 7])
        got = ",".join(f"{ps[k][0]}({ps[k][1]:.1f})" for k in bad)
        print(f"{len(bad)}/{len(ps)} {it['sense']:9s} got {got} | {ctx}")


if __name__ == "__main__":
    main()
