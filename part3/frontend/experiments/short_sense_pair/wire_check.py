"""The wired B or L12 (``frontend/planner/sense_pair.py``) against the study (README "Added 1 Dec ~14:25", "Wiring L12"): no
model, it reads the runtime's dump (``chooser.py runtime``) and the scores the system's runs wrote, on dev-R tune and the eval
validation forms.

    python -m frontend.experiments.short_sense_pair.wire_check <runtime.jsonl> [--system b|l12] [--out <json>]

Per set: the forms both scored; the largest difference of a meaning's mixed log-probability; the forms whose top meaning
differs; the forms whose rules' meaning (off the pipeline's trace, ``rules_sense``) differs from the study's cache
(``rules_reading``); and the count right of B ``first_rf`` as the study read it (its scores, its rules, the manifest's margin)
and as the runtime read it (its pick, else the rules' meaning). With ``<runtime>.parts.jsonl`` (written by the same stage):
each part's scores on the eval validation forms in the study's batches of 16 against that run's stored scores; with
``<runtime>.groups.jsonl`` (L12) the same for the grouped forward (one per group of parts that read the same tokens).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from shared.paths import OUTPUTS

from .report2 import _scores

P3 = OUTPUTS / "short_sense_pair_p3"
PARTS = [(P3 / f"p3_ctxEMArHG_w_r{k}", "proto") for k in (1, 2, 3)] + [(P3 / f"p3_pairM_w_r{k}", "cls") for k in (1, 2, 3)]
RULES = {"devr": OUTPUTS / "short_sense_pair" / "devr_rules.jsonl", "evalv": P3 / "evalv_rules.jsonl"}
MARGIN = 0.6343882660071056                     # the manifest's (README "Added 1 Dec ~14:15")


def system(name: str) -> tuple[list[tuple[Path, str]], float]:
    """(parts in the manifest's order, margin): B, or L12 (phase 5b12's twelve adapters, its ``mean`` row's margin)"""
    if name == "b":
        return PARTS, MARGIN
    from .report5 import adapters
    return adapters("5b12"), json.loads((P3 / "l65b12.json").read_text(encoding="utf-8"))["rows"]["L6/mean"]["margin"]


def _first_rf(mixed: dict[str, float], r: str | None, margin: float) -> str | None:
    ranked = sorted(mixed.items(), key=lambda kv: -kv[1])
    top, m = ranked[0][0], ranked[0][1] - ranked[1][1]
    return top if r is None or m >= margin else r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runtime")
    ap.add_argument("--system", default="b", choices=("b", "l12"))
    ap.add_argument("--out")
    a = ap.parse_args()
    parts, margin = system(a.system)
    rows = [json.loads(l) for l in Path(a.runtime).open(encoding="utf-8")]
    rep = {}
    for name in ("devr", "evalv"):
        mine = {r["id"]: r for r in rows if r["set"] == name}
        study = _scores(dict(parts=parts), name)
        rules = {r["id"]: r["rules"] for r in map(json.loads, RULES[name].open(encoding="utf-8"))}
        both = [i for i in mine if mine[i].get("mixed") and i in study]
        diff = max((abs(mine[i]["mixed"][s] - study[i][s]) for i in both for s in study[i]), default=None)
        top = lambda e: max(e, key=e.get)
        ans_study = {i: _first_rf(study[i], rules.get(i), margin) for i in both}
        ans_run = {i: mine[i]["pick"] or mine[i]["rules"] for i in both}
        rep[name] = dict(
            forms=len(mine), no_target=[i for i, r in mine.items() if not r["target"]],
            scored=len(both), not_in_study=[i for i in mine if mine[i].get("mixed") and i not in study],
            max_abs_diff=round(diff, 4) if diff is not None else None,
            top_differs=[i for i in both if top(mine[i]["mixed"]) != top(study[i])],
            rules_differ=[dict(id=i, trace=mine[i]["rules"], study=rules.get(i)) for i in both if mine[i]["rules"] != rules.get(i)],
            right_study=sum(ans_study[i] == mine[i]["gold"] for i in both),
            right_runtime=sum(ans_run[i] == mine[i]["gold"] for i in both),
            answer_differs=[i for i in both if ans_study[i] != ans_run[i]],
            right_rules=sum(rules.get(i) == mine[i]["gold"] for i in both))
    for suffix, key in ((".parts.jsonl", "evalv_batched_parts"), (".groups.jsonl", "evalv_batched_groups")):
        pp = Path(a.runtime).with_suffix(suffix)          # the eval validation forms in the study's batches, per part
        if not pp.exists():
            continue
        mine: dict[int, dict] = {}
        for r in map(json.loads, pp.open(encoding="utf-8")):
            mine.setdefault(r["part"], {})[r["id"]] = r["scores"]
        rep[key] = {}
        for k, (run, head) in enumerate(parts):
            st = _scores(run, "evalv", head)
            ids = [i for i in mine.get(k, {}) if i in st]
            rep[key][f"{run.name}:{head}"] = dict(
                forms=len(ids), max_abs_diff=round(max(abs(mine[k][i][s] - st[i][s]) for i in ids for s in st[i]), 5),
                top_differs=[i for i in ids if max(mine[k][i], key=mine[k][i].get) != max(st[i], key=st[i].get)])
    s = json.dumps(rep, indent=1, sort_keys=True, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(s, encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()
