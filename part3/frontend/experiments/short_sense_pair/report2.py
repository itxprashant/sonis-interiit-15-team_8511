"""Phase 2 tables (README.md, "Phase 2"): per arm and run, pair_ft (cos head) alone / first / first_rf / rules_first.

    python -m frontend.experiments.short_sense_pair.report2 choose            # val + dev-R tune only -> choice.json (arm picked)
    python -m frontend.experiments.short_sense_pair.report2 devs              # + dev-S for every arm (needs choice.json)
    python -m frontend.experiments.short_sense_pair.report2 hold              # + dev-R hold, the chosen arm only (read once)

Run dirs: ``<root>/<arm>_r<k>/scores_cos_{val,devr,devs}.jsonl`` + meta.json (the cluster run dirs copied back, weights left
there); phase 1's two runs are read from ``outputs/short_sense_pair{,_rerun}/ft`` as H run 0a / 0b (reported, not in the
bars). Reference on dev-S: rules first with l2r (short_sense_rerank's stored rows). dev-R rules: ``devr_rules.jsonl`` of
phase 1 (computed once).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from shared.paths import OUTPUTS

from . import evalsets
from .report import _acc, _boot, _fam_macro, _rows, devr_rules, pick

ROOT = OUTPUTS / "short_sense_pair_p2"
P1 = {"H_r0a": OUTPUTS / "short_sense_pair" / "ft", "H_r0b": OUTPUTS / "short_sense_pair_rerun" / "ft"}
ARMS = ("H", "G", "HG", "HG_ema")
COMBOS = ("alone", "first", "first_rf", "rules_first")
TUNE_SLACK, HOLD_SLACK, DEVS_GAIN = 3, 1, 2.0


def _logp(e: dict[str, float]) -> dict[str, float]:
    z = max(e.values())
    lse = z + math.log(sum(math.exp(v - z) for v in e.values()))
    return {s: v - lse for s, v in e.items()}


def _scores(run, name: str, head: str = "cos") -> dict[str, dict[str, float]]:
    """{item id: {sense: score}}; ``run`` a run dir, a tuple of run dirs (phase 2's ensemble: mean score per candidate), or
    phase 3's ``dict(parts=[(dir, head), ...])`` (several parts: the mean log-probability over the form's meanings)"""
    if isinstance(run, dict):
        each = [_scores(d, name, h) for d, h in run["parts"]]
        if len(each) == 1:
            res = each[0]
        else:
            ids = set.intersection(*(set(e) for e in each))
            lp = [{i: _logp(e[i]) for i in ids} for e in each]
            res = {i: {s: sum(e[i][s] for e in lp) / len(lp) for s in lp[0][i]} for i in sorted(ids)}
        if run.get("bias"):                      # phase 3's prior correction: bias(item id) -> {sense: nats}
            res = {i: {s: v + run["bias"](i).get(s, 0.0) for s, v in e.items()} for i, e in res.items()}
        return res
    if isinstance(run, tuple):
        each = [_scores(r, name, head) for r in run]
        ids = set.intersection(*(set(e) for e in each))
        return {i: {s: sum(e[i][s] for e in each) / len(each) for s in each[0][i]} for i in sorted(ids)}
    out: dict[str, dict[str, float]] = {}
    for r in _rows(run / f"scores_{head}_{name}.jsonl"):
        e = out.setdefault(r["id"], {})
        e[r["sense"]] = max(e.get(r["sense"], -math.inf), float(r["score"]))
    return out


def _runs() -> dict[str, dict[str, Path]]:
    runs: dict[str, dict[str, Path]] = {arm: {} for arm in ARMS}
    for d in sorted(ROOT.glob("*_r[0-9]*")):
        arm, k = d.name.rsplit("_r", 1)
        if arm in runs and (d / "scores_cos_devr.jsonl").exists():
            runs[arm][k] = d
    return runs


def _combo(name, picks, rules, m):
    if name == "alone":
        return [p[0] for p in picks]
    if name == "rules_first":
        return [r if r is not None else p[0] for p, r in zip(picks, rules)]
    if name == "first":
        return [p[0] if p[1] >= m else r for p, r in zip(picks, rules)]
    return [p[0] if p[1] >= m or r is None else r for p, r in zip(picks, rules)]          # first_rf


def _margin(name, its, picks, rules, base):
    """the smallest grid margin whose dev-R tune count right is >= the rules' (phase 1's rule)"""
    ms = sorted({p[1] for p in picks if math.isfinite(p[1])})
    grid = [0.0] + [float(np.quantile(ms, q)) for q in np.linspace(0.05, 1, 20)] + [math.inf] if ms else [math.inf]
    for m in grid:
        if _acc(its, _combo(name, picks, rules, m))[2] >= base:
            return m
    return math.inf


def _devr(split: str, runs: dict[str, Path], margins: dict | None = None) -> dict:
    items = [it for it in evalsets.devr() if it["split"] == split]
    rules_r = devr_rules(items, OUTPUTS / "short_sense_pair")
    out = {}
    for name, run in runs.items():
        sc = _scores(run, "devr")
        its = [it for it in items if it["id"] in sc]
        rr = [rules_r[it["id"]] for it in its]
        picks = [pick(sc[it["id"]]) for it in its]
        base = _acc(its, rr)[2]
        e = dict(n=len(its), rules=_acc(its, rr), combos={})
        for c in COMBOS:
            m = (margins or {}).get(name, {}).get(c) if margins else (_margin(c, its, picks, rr, base) if c.startswith("first") else None)
            ans = _combo(c, picks, rr, m)
            e["combos"][c] = dict(acc=_acc(its, ans), margin=m,
                                  decided=None if m is None else sum(p[1] >= m for p in picks),
                                  changed=[dict(id=it["id"], gold=it["sense"], rules=r, system=x)
                                           for it, r, x in zip(its, rr, ans) if x != r])
        per_gold = collections.defaultdict(lambda: [0, 0])
        for it, p in zip(its, picks):
            per_gold[f"{it['key']}:{it['sense']}"][0] += p[0] == it["sense"]
            per_gold[f"{it['key']}:{it['sense']}"][1] += 1
        e["per_gold_alone"] = dict(sorted(per_gold.items()))
        out[name] = e
    return out


def _devs(runs: dict[str, Path], margins: dict) -> dict:
    items = {it["id"]: it for it in evalsets.devs() if it["split"] == "gold" and it["l2r"]}
    out = {}
    ref_ids = sorted(items)
    gi = [items[i] for i in ref_ids]
    rules = [it["rules"] for it in gi]
    l2r_rf = [r if r is not None else pick(it["l2r"])[0] for it, r in zip(gi, rules)]
    out["_ref"] = dict(n=len(gi), rules=_fam_macro(gi, rules)[1], l2r_rules_first=_fam_macro(gi, l2r_rf)[1],
                       l2r_alone=_fam_macro(gi, [pick(it["l2r"])[0] for it in gi])[1])
    for name, run in runs.items():
        sc = _scores(run, "devs")
        missing = [i for i in ref_ids if i not in sc]
        picks = [pick(sc[i]) if i in sc else (None, -math.inf) for i in ref_ids]
        e = dict(missing=len(missing), combos={})
        for c in COMBOS:
            m = margins.get(name, {}).get(c)
            ans = _combo(c, picks, rules, m)
            fam, mac = _fam_macro(gi, ans)
            b = _boot(gi, ans, l2r_rf)
            e["combos"][c] = dict(macro=mac, fam=fam, boot_vs_ref=b, gain=mac - out["_ref"]["l2r_rules_first"],
                                  decided=None if m is None else sum(p[1] >= m for p in picks),
                                  overrode_rules=sum(r is not None and x != r for x, r in zip(ans, rules)))
        out[name] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("choose", "devs", "hold"))
    a = ap.parse_args()
    runs = _runs()
    flat = {f"{arm}_r{k}": d for arm, ks in runs.items() for k, d in ks.items()}
    flat.update({f"{arm}_ens": tuple(ks[k] for k in ("1", "2", "3")) for arm, ks in runs.items() if all(k in ks for k in "123")})
    flat.update({n: d for n, d in P1.items() if (d / "scores_cos_devr.jsonl").exists()})
    rep: dict = dict(runs={n: str(d) for n, d in flat.items()})
    rep["val"] = {n: json.loads((d / "meta.json").read_text())["best_val"]["cos"]
                  for n, d in flat.items() if not isinstance(d, tuple) and (d / "meta.json").exists()}
    rep["val"].update({n: float(np.mean([rep["val"][f"{n[:-4]}_r{k}"] for k in "123"])) for n in flat if n.endswith("_ens")})
    rep["tune"] = _devr("tune", flat)
    margins = {n: {c: e["combos"][c]["margin"] for c in COMBOS} for n, e in rep["tune"].items()}
    arm_tune = {arm: [rep["tune"][f"{arm}_r{k}"]["combos"]["alone"]["acc"][2] for k in sorted(ks) if k.isdigit() and k != "0"]
                for arm, ks in runs.items()}
    arm_val = {arm: [rep["val"][f"{arm}_r{k}"] for k in sorted(ks) if k.isdigit() and k != "0"] for arm, ks in runs.items()}
    for arm in ARMS:
        if f"{arm}_ens" in rep["tune"]:
            arm_tune[f"{arm}_ens"] = [rep["tune"][f"{arm}_ens"]["combos"]["alone"]["acc"][2]]
            arm_val[f"{arm}_ens"] = [rep["val"][f"{arm}_ens"]]
    ranked = sorted((arm for arm in arm_tune if (len(arm_tune[arm]) == 3 or arm.endswith("_ens")) and arm_tune[arm]),
                    key=lambda arm: (-np.mean(arm_tune[arm]), -np.mean(arm_val[arm])))
    choice_path = ROOT / "choice.json"
    complete = all(len(arm_tune[arm]) == 3 for arm in ARMS)
    if a.stage == "choose":
        ch = dict(chosen=ranked[0] if ranked and complete else None, ranked=ranked, tune_alone_right=arm_tune, val=arm_val,
                  complete={arm: len(arm_tune[arm]) for arm in ARMS})
        if complete:                     # written once every arm has its 3 runs; before that the table is a progress view
            choice_path.write_text(json.dumps(ch, indent=1), encoding="utf-8")
    else:
        ch = json.loads(choice_path.read_text())
    rep["choice"] = ch
    if a.stage in ("devs", "hold"):
        rep["devs"] = _devs(flat, margins)
    if a.stage == "hold":
        arm = ch["chosen"]
        names = [arm] if arm.endswith("_ens") else [f"{arm}_r{k}" for k in sorted(runs[arm])]
        rep["hold"] = _devr("hold", {n: flat[n] for n in names}, margins)
    rep["bars"] = _bars(rep, ch["chosen"])
    tag = a.stage if a.stage != "choose" or complete else "progress"
    (ROOT / f"report2_{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    _md(rep, tag)


def _bars(rep, arm) -> dict:
    """per combination: does every run of the chosen arm (or the ensemble) meet the declared bars (None = not read yet)"""
    if not arm:
        return {}
    names = [arm] if arm.endswith("_ens") else [n for n in rep["tune"] if n.startswith(arm + "_r") and n[len(arm) + 2:].isdigit()
                                                 and n[len(arm) + 2:] != "0"]
    out = {}
    for c in ("alone", "first", "first_rf"):
        rows = []
        for n in names:
            t = rep["tune"][n]
            r = dict(run=n)
            if c == "alone":
                r["tune"] = t["combos"][c]["acc"][2] >= t["rules"][2] - TUNE_SLACK
            if "devs" in rep:
                d = rep["devs"][n]["combos"][c]
                r["devs"] = d["gain"] >= DEVS_GAIN and d["boot_vs_ref"][0] > 0
            if "hold" in rep:
                h = rep["hold"][n]
                r["hold"] = h["combos"][c]["acc"][2] >= h["rules"][2] - (HOLD_SLACK if c == "alone" else 0)
            rows.append(r)
        vals = [v for r in rows for kk, v in r.items() if kk != "run"]
        out[c] = dict(runs=rows, passes=all(vals) if "hold" in rep else (False if not all(vals) else None))
    return out


def _md(rep, tag):
    L = [f"# short_sense_pair phase 2 ({tag})", ""]
    ch = rep["choice"]
    L += [f"Arm chosen on dev-R tune (pair_ft alone, mean count right over runs 1-3; tie: val): **{ch['chosen']}**; "
          f"ranked {ch['ranked']}; counts {ch['tune_alone_right']}; val {ch['val']}", ""]
    L += ["## dev-R tune (count right of the forms; rules in brackets)", "",
          "| run | val | forms | rules | alone | first (margin, decided) | first_rf (margin, decided) | rules_first |", "|---|---|---|---|---|---|---|---|"]
    for n, e in rep["tune"].items():
        c = e["combos"]
        v = rep["val"].get(n)
        L.append(f"| {n} | {v if v is None else round(v, 1)} | {e['n']} | {e['rules'][2]} | {c['alone']['acc'][2]} | "
                 f"{c['first']['acc'][2]} ({c['first']['margin']:.3g}, {c['first']['decided']}) | "
                 f"{c['first_rf']['acc'][2]} ({c['first_rf']['margin']:.3g}, {c['first_rf']['decided']}) | {c['rules_first']['acc'][2]} |")
    if "devs" in rep:
        R = rep["devs"]["_ref"]
        L += ["", f"## dev-S gold ({R['n']} forms; macro over families): rules {R['rules']:.1f}, l2r alone {R['l2r_alone']:.1f}, "
              f"**reference rules first + l2r {R['l2r_rules_first']:.1f}**", "",
              "| run | alone | first | first_rf | rules_first | first: decided / rules overridden |", "|---|---|---|---|---|---|"]
        for n, e in rep["devs"].items():
            if n == "_ref":
                continue
            c = e["combos"]
            cell = lambda x: "{:.1f} ({:+.1f} [{:+.1f}, {:+.1f}])".format(x["macro"], x["gain"], *x["boot_vs_ref"])
            L.append(f"| {n} | {cell(c['alone'])} | {cell(c['first'])} | {cell(c['first_rf'])} | {cell(c['rules_first'])} | "
                     f"{c['first']['decided']} / {c['first']['overrode_rules']} |")
        arm = ch["chosen"]
        first = arm if arm in rep["devs"] else f"{arm}_r1"
        fams = list(rep["devs"][first]["combos"]["alone"]["fam"]) if first in rep["devs"] else []
        if fams:
            L += ["", f"### dev-S per family, arm {arm}", "", "| run / combination | " + " | ".join(f[2:] for f in fams) + " |",
                  "|---|" + "---|" * len(fams)]
            for n, e in rep["devs"].items():
                if n != arm and not n.startswith(arm + "_r"):
                    continue
                for c in COMBOS:
                    L.append(f"| {n} {c} | " + " | ".join(f"{e['combos'][c]['fam'][f]:.1f}" for f in fams) + " |")
    if "hold" in rep:
        L += ["", "## dev-R hold (read once, chosen arm)", ""]
        for n, e in rep["hold"].items():
            c = e["combos"]
            L.append(f"- {n}: {e['n']} forms, rules {e['rules'][2]}; " + "; ".join(
                f"{k} {c[k]['acc'][2]}" for k in COMBOS))
            for k in ("alone", "first", "first_rf"):
                for x in c[k]["changed"]:
                    if x["system"] != x["rules"]:
                        L.append(f"  - {k} {x['id']}: gold {x['gold']}, rules {x['rules']}, system {x['system']}")
    L += ["", "## dev-R tune, alone, per gold meaning (right / forms)", ""]
    names = list(rep["tune"])
    golds = sorted({g for e in rep["tune"].values() for g in e["per_gold_alone"]})
    L += ["| meaning | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for g in golds:
        L.append(f"| {g} | " + " | ".join("{}/{}".format(*rep["tune"][n]["per_gold_alone"].get(g, [0, 0])) for n in names) + " |")
    L += ["", f"## Bars (chosen arm {ch['chosen']}; every run must pass)", "", "```", json.dumps(rep["bars"], indent=1), "```"]
    (ROOT / f"results2_{tag}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
