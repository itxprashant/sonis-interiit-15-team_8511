"""Phase 4a and 4b (README "Phase 4", declared 1 Dec ~15:15; 4b's settings ~15:40): fewer scorers, read from their stored
scores, against B.

    python -m frontend.experiments.short_sense_pair.report4 subsets     # -> outputs/short_sense_pair_p3/results4_subsets.md
    python -m frontend.experiments.short_sense_pair.report4 4b          # -> outputs/short_sense_pair_p3/results4_4b.md
    python -m frontend.experiments.short_sense_pair.report4 margin      # -> outputs/short_sense_pair_p3/results4_margin.md

``margin`` (idea 3, README "Added 1 Dec ~15:55", exploratory): every 4a candidate and each 4b recipe with scores at one
margin fixed without data, ln 2, against the bars of B as shipped; and a margin curve that chooses nothing.

4b: ``soup`` (run dir ``p4_soup``), ``kd`` and ``kdX`` (``p4_kd_r<k>``, ``p4_kdX_r<k>``), each a single span model; a run's
dev-R and dev-S scores come from its training (``finetune.py``), eval validation from ``chooser.py score``; the soup's
three from ``chooser.py score``. A recipe that has no run dirs yet is left out.

Candidates: ``S1P1`` (one span run + one pair run, 9 pairings), ``S1`` (one span run), ``S3`` (the three span runs), ``P3``
(the three pair runs), and B. Each under ``first_rf``, its margin set on dev-R tune by report2's rule. Bars (from B's numbers
in the same read): dev-S macro >= B - 0.5, dev-R hold right >= B, eval validation wrong <= B, dev-R tune right >= B - 1; a
recipe with several runs passes when every run passes. No model is loaded.
"""
from __future__ import annotations

import argparse
import json
import math

from . import evalsets
from .report import devr_rules, pick
from .report2 import _combo, _devr, _devs, _scores
from .report3 import ROOT3

SPAN = [(ROOT3 / f"p3_ctxEMArHG_w_r{k}", "proto") for k in (1, 2, 3)]
PAIR = [(ROOT3 / f"p3_pairM_w_r{k}", "cls") for k in (1, 2, 3)]
SHIP_S1P1 = "S1P1/s1p1"                      # declared before any number: the pairing that would ship
ORDER_4B = ("soup", "kd", "kdX")             # declared ~15:40: if several pass, the first (simplest) is proposed; r1 ships


def candidates() -> dict[str, dict[str, dict]]:
    """recipe -> {run name: spec}"""
    out = {"B": {"B": dict(parts=SPAN + PAIR)}}
    out["S1P1"] = {f"S1P1/s{a + 1}p{b + 1}": dict(parts=[SPAN[a], PAIR[b]]) for a in range(3) for b in range(3)}
    out["S1"] = {f"S1/s{a + 1}": dict(parts=[SPAN[a]]) for a in range(3)}
    out["S3"] = {"S3": dict(parts=SPAN)}
    out["P3"] = {"P3": dict(parts=PAIR)}
    return out


def _evalv(runs: dict[str, dict], margins: dict[str, float]) -> dict[str, dict]:
    items = evalsets.evalv()
    rr = [devr_rules(items, ROOT3, "evalv_rules.jsonl")[it["id"]] for it in items]
    out = {}
    for n, spec in runs.items():
        sc = _scores(spec, "evalv")
        assert all(it["id"] in sc for it in items), f"{n}: eval validation scores missing"
        ans = _combo("first_rf", [pick(sc[it["id"]]) for it in items], rr, margins[n])
        out[n] = dict(wrong=sum(a != it["sense"] for a, it in zip(ans, items)), n=len(items),
                      misses=[dict(id=it["id"], gold=it["sense"], said=a) for a, it in zip(ans, items) if a != it["sense"]])
    return out


def candidates_4b() -> dict[str, dict[str, dict]]:
    out = {"B": {"B": dict(parts=SPAN + PAIR)}, "soup": {"soup": dict(parts=[(ROOT3 / "p4_soup", "proto")])}}
    for rec in ("kd", "kdX"):
        out[rec] = {f"{rec}/r{k}": dict(parts=[(ROOT3 / f"p4_{rec}_r{k}", "proto")]) for k in (1, 2, 3)}
    have = {rec: rs for rec, rs in out.items()
            if all((d / f"scores_{h}_{n}.jsonl").is_file() for r in rs.values() for d, h in r["parts"] for n in ("devr", "devs", "evalv"))}
    for rec in out.keys() - have.keys():
        print(f"{rec}: scores missing, left out")
    return have


def subsets():
    _read(candidates(), "# short_sense_pair phase 4a: subsets of B's parts (first_rf; stored scores)", "subsets",
          [f"Declared pairing to ship if S1P1 passes: {SHIP_S1P1}"], {SHIP_S1P1})


def four_b():
    cands = candidates_4b()
    _read(cands, "# short_sense_pair phase 4b: one span model (soup, kd, kdX; first_rf; stored scores)", "4b",
          [f"Declared order if several recipes pass: {', '.join(ORDER_4B)}; the run that would ship is r1 (the soup has one)."],
          {"soup", "kd/r1", "kdX/r1"})


FIXED = math.log(2)                          # idea 3, declared ~15:55: the top meaning at least twice the runner-up's probability
CURVE = (0.0, 0.25, 0.5, FIXED, 1.0, 1.5, 2.0)


def margin():
    cands = candidates()
    cands.update({rec: rs for rec, rs in candidates_4b().items() if rec != "B"})
    cands["B@ln2"] = {"B@ln2": dict(parts=SPAN + PAIR)}
    runs = {n: s for rs in cands.values() for n, s in rs.items()}
    _read(cands, f"# short_sense_pair idea 3: first_rf at a margin fixed in advance (ln 2 = {FIXED:.3f}); bars from B as shipped",
          "margin", ["Exploratory: every set was read before; a pass is a lead for a fresh test, not a pick."], set(), fixed=FIXED)
    curve = {}
    for m in CURVE:
        ms = {n: dict(first=m, first_rf=m) for n in runs}
        tune, hold = _devr("tune", runs, ms), _devr("hold", runs, ms)
        devs, ev = _devs(runs, ms), _evalv(runs, {n: m for n in runs})
        for n in runs:
            curve[n, m] = (tune[n]["combos"]["first_rf"]["acc"][2], devs[n]["combos"]["first_rf"]["macro"],
                           hold[n]["combos"]["first_rf"]["acc"][2], ev[n]["wrong"])
    L = ["", "## Margin curve (first_rf; dev-R tune / dev-S / dev-R hold / evalv wrong); chooses nothing", "",
         "| run | " + " | ".join(f"{m:.3g}" for m in CURVE) + " |", "|---|" + "---|" * len(CURVE)]
    for n in runs:
        if n == "B@ln2":
            continue
        L.append(f"| {n} | " + " | ".join("{} / {:.2f} / {} / {}".format(*curve[n, m]) for m in CURVE) + " |")
    md = ROOT3 / "results4_margin.md"
    md.write_text(md.read_text(encoding="utf-8") + "\n".join(L) + "\n", encoding="utf-8")
    js = ROOT3 / "margin4.json"
    rep = json.loads(js.read_text(encoding="utf-8"))
    rep["curve"] = {f"{n}@{m:.3f}": dict(zip(("tune", "devs", "hold", "evalv_wrong"), v)) for (n, m), v in curve.items()}
    js.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(L))


def _read(cands: dict[str, dict[str, dict]], title: str, stem: str, notes: list[str], ship: set[str], fixed: float | None = None,
          phase: str = "4"):
    """``fixed``: every run but B read at this margin (B keeps its tuned margin: the bars); files ``results<phase>_<stem>.md``,
    ``<stem><phase>.json``"""
    runs = {n: s for rs in cands.values() for n, s in rs.items()}
    tune = _devr("tune", runs)
    margins = {n: {c: e["combos"][c]["margin"] for c in ("alone", "first", "first_rf", "rules_first")} for n, e in tune.items()}
    if fixed is not None:
        for n in margins:
            if n != "B":
                margins[n]["first"] = margins[n]["first_rf"] = fixed
        tune = _devr("tune", runs, margins)
    devs = _devs(runs, margins)
    hold = _devr("hold", runs, margins)
    ev = _evalv(runs, {n: m["first_rf"] for n, m in margins.items()})
    row = {}
    for n in runs:
        row[n] = dict(parts=len(runs[n]["parts"]), margin=margins[n]["first_rf"],
                      tune=tune[n]["combos"]["first_rf"]["acc"][2], tune_n=tune[n]["n"],
                      devs=devs[n]["combos"]["first_rf"]["macro"], hold=hold[n]["combos"]["first_rf"]["acc"][2],
                      hold_n=hold[n]["n"], evalv_wrong=ev[n]["wrong"], evalv_misses=ev[n]["misses"],
                      tune_alone=tune[n]["combos"]["alone"]["acc"][2], devs_alone=devs[n]["combos"]["alone"]["macro"],
                      hold_alone=hold[n]["combos"]["alone"]["acc"][2])
    b = row["B"]
    for r in row.values():
        r["bars"] = dict(devs=r["devs"] >= b["devs"] - 0.5, hold=r["hold"] >= b["hold"], evalv=r["evalv_wrong"] <= b["evalv_wrong"],
                         tune=r["tune"] >= b["tune"] - 1)
        r["pass"] = all(r["bars"].values())
    verdict = {rec: all(row[n]["pass"] for n in rs) for rec, rs in cands.items() if rec != "B"}
    L = [title, "",
         f"Bars from B: dev-S >= {b['devs'] - 0.5:.2f}, dev-R hold >= {b['hold']}, eval validation wrong <= {b['evalv_wrong']}, "
         f"dev-R tune >= {b['tune'] - 1}. dev-S and hold were read before (README phase 4): a comparison with B, not held out.", "",
         "| run | parts | margin | dev-R tune | dev-S | dev-R hold | evalv wrong | alone: tune / dev-S / hold | bars |",
         "|---|---|---|---|---|---|---|---|---|"]
    for n, r in row.items():
        miss = [k for k, ok in r["bars"].items() if not ok]
        L.append(f"| {n} | {r['parts']} | {r['margin']:.3g} | {r['tune']}/{r['tune_n']} | {r['devs']:.2f} | {r['hold']}/{r['hold_n']} | "
                 f"{r['evalv_wrong']} | {r['tune_alone']} / {r['devs_alone']:.2f} / {r['hold_alone']} | "
                 f"{'pass' if r['pass'] else 'fail: ' + ', '.join(miss)} |")
    L += ["", "Recipes (every run must pass): " + json.dumps(verdict), ""]
    L += notes + ([", ".join(f"{n}: {'pass' if row[n]['pass'] else 'fail'}" for n in sorted(ship) if n in row) + "."]
                  if ship & row.keys() else [])
    rep = dict(rows=row, verdict=verdict, ship=sorted(ship))
    (ROOT3 / f"{stem}{phase}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (ROOT3 / f"results{phase}_{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("subsets", "4b", "margin"))
    a = ap.parse_args()
    {"subsets": subsets, "4b": four_b, "margin": margin}[a.stage]()


if __name__ == "__main__":
    main()
