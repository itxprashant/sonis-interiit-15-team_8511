"""Phase 3 tables (README.md, "Phase 3"): every config x head over runs 1-3, chosen on val + dev-R tune only.

    python -m frontend.experiments.short_sense_pair.report3 sweep [MIXED...]      # val + dev-R tune -> results3_sweep.md
    python -m frontend.experiments.short_sense_pair.report3 final NAME [NAME...]  # the pick (first NAME) + reported ones:
                                                                                  # dev-S and dev-R hold, read once; bars
    python -m frontend.experiments.short_sense_pair.report3 repro NAME [NAME...]  # the reproduction check (README "Added
                                                                                  # 1 Dec ~06:35"): the rerun mix first
    python -m frontend.experiments.short_sense_pair.report3 explore NAME [NAME...] # exploratory read after the pick (README
                                                                                  # "Added 1 Dec ~11:05"): no choice
    python -m frontend.experiments.short_sense_pair.report3 evalv NAME [NAME...]   # the eval validation read (README "Added
                                                                                  # 1 Dec ~11:45"): NAME first_rf vs the shipped default

A candidate is ``<config>/<head>`` (each run alone; the bars apply to every run) or ``<config>/<head>/ens`` (the mean
log-probability over the form's meanings of runs 1-3; the bars apply to it). Mixed ensembles: ``a/h1+b/h2`` (every run of
both). Run dirs: ``outputs/short_sense_pair_p3/p3_<config>_r<k>/`` (the cluster's ``runs/p3_*``, weights left there) and phase 2's ``outputs/short_sense_pair_p2/<arm>_r<k>/``
(as ``p2:<arm>``; its heads cos and cls).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from shared.paths import OUTPUTS

from . import evalsets
from .report import devr_rules, pick
from .report2 import COMBOS, DEVS_GAIN, HOLD_SLACK, ROOT, TUNE_SLACK, _combo, _devr, _devs, _scores

ROOT3 = OUTPUTS / "short_sense_pair_p3"
TIE = 2                                  # forms: candidates this close on the mean dev-R tune count are ranked by val
PRIOR = "~prior"                         # README "Added 1 Dec ~04:20": one bias per meaning fit on dev-R tune
FOLDS, L2 = 5, 0.01
REFERENCE = ("llm31B",)                  # README "Added 1 Dec ~04:45": listed, never ranked or picked (alone or in a mix)
REPRO = "_w"                             # README "Added 1 Dec ~06:35": the pick's runs again with weights; never ranked


def _fold(i: str) -> int:
    return int(hashlib.sha256(i.encode()).hexdigest(), 16) % FOLDS


def _fit_prior(sc: dict, items: list[dict], iters: int = 500, lr: float = 1.0) -> dict[str, float]:
    """biases b (nats) minimizing the mean NLL of the gold meaning under softmax(score + b) + L2 x |b|^2"""
    rows = [(list(sc[it["id"]]), list(sc[it["id"]].values()), it["sense"]) for it in items
            if it["id"] in sc and it["sense"] in sc[it["id"]]]
    senses = sorted({s for r in rows for s in r[0]})
    idx = {s: k for k, s in enumerate(senses)}
    n, w = len(rows), max(len(r[0]) for r in rows)
    K, S, M = np.zeros((n, w), int), np.zeros((n, w)), np.zeros((n, w), bool)
    for r, (ss, vs, _) in enumerate(rows):
        K[r, :len(ss)], S[r, :len(ss)], M[r, :len(ss)] = [idx[s] for s in ss], vs, True
    G = np.array([idx[g] for _, _, g in rows])
    b = np.zeros(len(senses))
    for _ in range(iters):
        z = np.where(M, S + b[K], -1e9)
        z -= z.max(1, keepdims=True)
        p = np.exp(z) * M
        p /= p.sum(1, keepdims=True)
        g = (np.bincount(K[M], p[M], len(senses)) - np.bincount(G, minlength=len(senses))) / n + 2 * L2 * b
        b -= lr * g
    return {s: float(b[k]) for s, k in idx.items()}


def _with_prior(spec: dict, tune_items: list[dict]) -> dict:
    """the spec with biases: on dev-R tune cross-fit (each fold's biases fit on the others), elsewhere fit on all of tune"""
    sc = _scores(spec, "devr")
    full = _fit_prior(sc, tune_items)
    folds = {f: _fit_prior(sc, [it for it in tune_items if _fold(it["id"]) != f]) for f in range(FOLDS)}
    ids = {it["id"] for it in tune_items}
    return dict(spec, bias=lambda i: folds[_fold(i)] if i in ids else full, prior=full)


def _tune_items() -> list[dict]:
    return [it for it in evalsets.devr() if it["split"] == "tune"]


def _cand(name: str, cands: dict, cfgs) -> dict[str, dict]:
    """runs of a candidate name: config/head[/ens], a mixed ensemble a/h+b/h, either with ~prior"""
    if name.endswith(PRIOR):
        base = _cand(name[: -len(PRIOR)], cands, cfgs)
        items = _tune_items()
        return {n + PRIOR: _with_prior(s, items) for n, s in base.items()}
    return cands[name] if name in cands else _mixed(name, cfgs)


def _configs() -> dict[str, dict[str, Path]]:
    out: dict[str, dict[str, Path]] = {}
    for root, prefix, pat in ((ROOT, "p2:", "*_r[0-9]*"), (ROOT3, "", "p3_*_r[0-9]*")):
        for d in sorted(root.glob(pat)):
            cfg, k = d.name.removeprefix("p3_").rsplit("_r", 1)
            if k.isdigit() and k != "0" and (d / "meta.json").exists() and any(d.glob("scores_*_devr.jsonl")):
                out.setdefault(prefix + cfg, {})[k] = d
    return out


def _meta(d: Path) -> dict:
    return json.loads((d / "meta.json").read_text())


def _heads(d: Path) -> list[str]:
    return _meta(d).get("heads", ["cos", "cls"])


def _candidates(cfgs) -> dict[str, dict[str, dict]]:
    """name -> {run name: spec}; spec = dict(parts=[(run dir, head), ...]) for report2's _scores"""
    out: dict[str, dict[str, dict]] = {}
    for cfg, runs in cfgs.items():
        for head in _heads(next(iter(runs.values()))):
            ok = {k: d for k, d in runs.items() if (d / f"scores_{head}_devr.jsonl").exists()}
            out[f"{cfg}/{head}"] = {f"{cfg}/{head}/r{k}": dict(parts=[(d, head)]) for k, d in sorted(ok.items())}
            if all(k in ok for k in "123"):
                out[f"{cfg}/{head}/ens"] = {f"{cfg}/{head}/ens": dict(parts=[(ok[k], head) for k in "123"])}
    return out


def _mixed(name: str, cfgs) -> dict[str, dict]:
    """``a/h1+b/h2``: one ensemble of every run of both (the runs' log-probabilities averaged)"""
    parts = []
    for part in name.split("+"):
        cfg, head = part.rsplit("/", 1)
        parts += [(cfgs[cfg][k], head) for k in sorted(cfgs[cfg])]
    return {name: dict(parts=parts)}


def _val(spec) -> float | None:
    """macro over the meanings on the contraction val rows only (README "Added 1 Dec ~04:50": a Gemma-data config's own
    val holds the Gemma val rows too), the parts' log-probabilities averaged as in dev-R, without the prior"""
    if not all((d / f"scores_{h}_val.jsonl").exists() for d, h in spec["parts"]):
        return None
    sc = _scores(dict(parts=spec["parts"]), "val")
    gold = {}
    for d, h in spec["parts"]:
        for line in (d / f"scores_{h}_val.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            gold.setdefault(r["id"], r["gold"])
    by: dict[str, list[bool]] = {}
    for i, e in sc.items():
        if not i.startswith("gen:"):
            by.setdefault(gold[i], []).append(max(e, key=e.get) == gold[i])
    return 100 * float(np.mean([np.mean(x) for x in by.values()])) if by else None


def sweep(mixed: list[str]):
    cfgs = {c: r for c, r in _configs().items() if not c.endswith(REPRO)}
    cands = _candidates(cfgs)
    cands.update({m: _cand(m, cands, cfgs) for m in mixed})
    cands.update({n + PRIOR: _cand(n + PRIOR, cands, cfgs) for n in list(cands) if not n.endswith(PRIOR)})
    rows, tune = [], {}
    for name, runs in cands.items():
        t = _devr("tune", {n: s for n, s in runs.items()})
        tune.update(t)
        counts = [t[n]["combos"]["alone"]["acc"][2] for n in runs]
        vals = [_val(s) for s in runs.values()]
        rows.append(dict(name=name, runs=len(runs), alone=counts, mean=float(np.mean(counts)),
                         val=float(np.mean([v for v in vals if v is not None])) if any(v is not None for v in vals) else None,
                         first=[t[n]["combos"]["first"]["acc"][2] for n in runs],
                         first_rf=[t[n]["combos"]["first_rf"]["acc"][2] for n in runs],
                         rules_first=[t[n]["combos"]["rules_first"]["acc"][2] for n in runs],
                         rules=t[next(iter(runs))]["rules"][2], forms=t[next(iter(runs))]["n"]))
    det = {f"{c}/{h}" for c, rs in cfgs.items() for d in rs.values() if _meta(d).get("deterministic") for h in _heads(d)}
    base = lambda n: n.removesuffix(PRIOR)        # a ~prior twin is complete when its candidate is
    full = [r for r in rows if (r["runs"] >= 3 or base(r["name"]).endswith("/ens") or "+" in r["name"] or base(r["name"]) in det)
            and not any(x in r["name"] for x in REFERENCE)]
    best = max((r["mean"] for r in full), default=0)
    # in the tie band by val (a ~prior twin has its candidate's val), then the count, then the name; outside it by the count
    ranked = sorted(full, key=lambda r: (-(r["mean"] >= best - TIE), -round(r["val"] or 0, 6) if r["mean"] >= best - TIE else 0,
                                         -r["mean"], r["name"]))
    L = ["# short_sense_pair phase 3 sweep (val + dev-R tune only)", "",
         f"dev-R tune: {rows[0]['forms'] if rows else 0} forms, rules right {rows[0]['rules'] if rows else '-'}. Ranked: the mean count "
         f"right alone; candidates within {TIE} forms of the best are ranked by val macro.", "",
         "| # | candidate | runs | val | alone (runs) | mean | first | first_rf | rules_first |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(ranked + [r for r in rows if r not in full], 1):
        L.append(f"| {k if r in full else '-'} | {r['name']} | {r['runs']} | {r['val'] if r['val'] is None else round(r['val'], 1)} | "
                 f"{r['alone']} | {r['mean']:.1f} | {r['first']} | {r['first_rf']} | {r['rules_first']} |")
    top = [r["name"] for r in ranked[:6]]
    golds = sorted({g for n, e in tune.items() for g in e["per_gold_alone"]})
    L += ["", "## dev-R tune alone, per gold meaning (top 6; runs summed)", "", "| meaning | " + " | ".join(top) + " |",
          "|---|" + "---|" * len(top)]
    for g in golds:
        cells = []
        for name in top:
            ns = list(cands[name])
            c = sum(tune[n]["per_gold_alone"].get(g, [0, 0])[0] for n in ns)
            m = sum(tune[n]["per_gold_alone"].get(g, [0, 0])[1] for n in ns)
            cells.append(f"{c}/{m}")
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    ROOT3.mkdir(parents=True, exist_ok=True)
    (ROOT3 / "sweep.json").write_text(json.dumps(dict(rows=rows, ranked=[r["name"] for r in ranked]), indent=1), encoding="utf-8")
    (ROOT3 / "results3_sweep.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def final(names: list[str]):
    """dev-S + dev-R hold for the pick (names[0]) and the reported candidates; the pick is written before anything is read"""
    cfgs = _configs()
    cands = _candidates(cfgs)
    cands.update({m: _cand(m, cands, cfgs) for m in names})
    path = ROOT3 / "choice3.json"
    if path.exists():
        prev = json.loads(path.read_text())
        assert prev["chosen"] == names[0], f"the pick was already written: {prev['chosen']}"
    else:
        path.write_text(json.dumps(dict(chosen=names[0], reported=names[1:]), indent=1), encoding="utf-8")
    L, rep = _read(names, cands, f"# short_sense_pair phase 3 final: pick **{names[0]}**", "dev-R hold read once.")
    (ROOT3 / "final3.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (ROOT3 / "results3_final.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def repro(names: list[str]):
    """the reproduction check: names[0] = the rerun mix (its bars are the verdict), the rest reported beside it; dev-S and
    dev-R hold read a second time, as a check only (nothing is chosen here)"""
    assert names and REPRO in names[0], "the first name is the rerun mix (configs ending in _w)"
    cfgs = _configs()
    cands = _candidates(cfgs)
    cands.update({m: _cand(m, cands, cfgs) for m in names})
    L, rep = _read(names, cands, f"# short_sense_pair phase 3 reproduction: **{names[0]}**",
                   "dev-S and dev-R hold read a second time (a check, not a choice).")
    (ROOT3 / "repro3.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (ROOT3 / "results3_repro.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def explore(names: list[str]):
    """an exploratory read after the pick (README "Added 1 Dec ~11:05"): dev-S and dev-R hold read again for names; nothing
    is chosen (the verdict line is names[0]'s bars, reported)"""
    cfgs = _configs()
    cands = _candidates(cfgs)
    cands.update({m: _cand(m, cands, cfgs) for m in names})
    L, rep = _read(names, cands, f"# short_sense_pair phase 3 exploratory read (not a choice): **{names[0]}** first",
                   "dev-S and dev-R hold read again after the pick and the reproduction (exploratory, not held out).")
    (ROOT3 / "explore3.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (ROOT3 / "results3_explore.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


L2R_TAU = 2.0                            # the shipped default's margin (frontend/planner/sense_mlm.py TAU)


def evalv(names: list[str]):
    """the eval validation read (README "Added 1 Dec ~11:45"): names[0] is the proposal (its first_rf against the shipped
    default is the criterion), the rest reported; margins and the prior are dev-R tune's, nothing is fit on these forms"""
    cfgs = _configs()
    cands = _candidates(cfgs)
    cands.update({m: _cand(m, cands, cfgs) for m in names})
    runs = {n: s for name in names for n, s in cands[name].items()}
    tune = _devr("tune", runs)
    margins = {n: {c: e["combos"][c]["margin"] for c in COMBOS} for n, e in tune.items()}
    items = evalsets.evalv()
    assert not {it["id"] for it in items} & {it["id"] for it in _tune_items()}, "an eval id is a dev-R tune id (the prior's folds)"
    rules_r = devr_rules(items, ROOT3, "evalv_rules.jsonl")
    l2r = _scores(dict(parts=[(ROOT3 / "l2r_ref", "l2r")]), "evalv")
    assert all(it["id"] in l2r for it in items), "l2r scores missing"
    rr = [rules_r[it["id"]] for it in items]
    shipped = [r if r is not None else (pick(l2r[it["id"]])[0] if pick(l2r[it["id"]])[1] >= L2R_TAU else None)
               for it, r in zip(items, rr)]
    gold = [it["sense"] for it in items]
    fams = sorted({f"{it['key']}:{it['sense']}" for it in items})
    wrong = lambda ans: sum(a != g for a, g in zip(ans, gold))
    per = lambda ans: {k: [sum(a == it["sense"] for a, it in zip(ans, items) if f"{it['key']}:{it['sense']}" == k),
                           sum(f"{it['key']}:{it['sense']}" == k for it in items)] for k in fams}
    ref = dict(rules=rr, shipped=shipped, l2r_alone=[pick(l2r[it["id"]])[0] for it in items])
    rows = {n: dict(answers=a, wrong=wrong(a), per=per(a)) for n, a in ref.items()}
    for n, spec in runs.items():
        sc = _scores(spec, "evalv")
        assert all(it["id"] in sc for it in items), f"{n}: scores missing"
        picks = [pick(sc[it["id"]]) for it in items]
        for c in COMBOS:
            a = _combo(c, picks, rr, margins[n][c])
            rows[f"{n} {c}"] = dict(answers=a, wrong=wrong(a), per=per(a), margin=margins[n][c],
                                    decided=None if margins[n][c] is None else sum(p[1] >= margins[n][c] for p in picks))
    crit_runs = [f"{n} first_rf" for n in cands[names[0]]]
    verdict = all(rows[r]["wrong"] <= rows["shipped"]["wrong"] for r in crit_runs)
    L = [f"# short_sense_pair eval validation read: proposal **{names[0]}** first_rf", "",
         f"{len(items)} forms of the eval validation split (the test split is not read). Margins and the prior from dev-R tune. "
         f"Shipped default = rules first + l2r where the rules leave the form as written and its margin >= {L2R_TAU:g} nats.", "",
         "| system | wrong | right | margin | decided | " + " | ".join(fams) + " |", "|---|---|---|---|---|" + "---|" * len(fams)]
    for n, r in rows.items():
        m = r.get("margin")
        L.append(f"| {n} | {r['wrong']} | {len(items) - r['wrong']} | {'' if m is None else f'{m:.3g}'} | {r.get('decided', '')} | "
                 + " | ".join("{}/{}".format(*r["per"][k]) for k in fams) + " |")
    L += ["", f"Criterion (A first_rf wrong <= shipped wrong {rows['shipped']['wrong']}): **{'PASS' if verdict else 'FAIL'}** "
          f"({', '.join(r + ' ' + str(rows[r]['wrong']) for r in crit_runs)})", "",
          "## Forms where a system differs from the gold or from the shipped default", ""]
    for k, it in enumerate(items):
        diff = {n: r["answers"][k] for n, r in rows.items() if r["answers"][k] != shipped[k] or r["answers"][k] != it["sense"]}
        if diff:
            w = it["words"]
            ctx = " ".join(w[max(0, it["i"] - 6): it["i"]] + [f"**{w[it['i']]}**"] + w[it["i"] + 1: it["i"] + 7])
            L.append(f"- {it['id']} ({it['pair']}) gold {it['sense']}, rules {rr[k]}, shipped {shipped[k]}: …{ctx}…")
            groups: dict[str, list[str]] = {}
            for n, a in diff.items():
                groups.setdefault(str(a), []).append(n)
            for a, ns in groups.items():
                L.append(f"  - {a}: {', '.join(ns)}")
    rep = dict(proposal=names[0], n=len(items), runs={n: str(s["parts"]) for n, s in runs.items()},
               priors={n: s["prior"] for n, s in runs.items() if s.get("prior")}, verdict=verdict,
               rows=rows, ids=[it["id"] for it in items], gold=gold)
    (ROOT3 / "evalv3.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (ROOT3 / "results3_evalv.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def _read(names: list[str], cands: dict, title: str, note: str) -> tuple[list[str], dict]:
    """tune, dev-S, dev-R hold and the bars for every run of names; the verdict is names[0]'s"""
    runs = {n: s for name in names for n, s in cands[name].items()}
    tune = _devr("tune", runs)
    margins = {n: {c: e["combos"][c]["margin"] for c in COMBOS} for n, e in tune.items()}
    devs = _devs(runs, margins)
    hold = _devr("hold", runs, margins)
    R = devs["_ref"]
    L = [title, "",
         f"dev-S gold {R['n']} forms (macro over families): rules {R['rules']:.1f}, l2r alone {R['l2r_alone']:.1f}, "
         f"reference rules first + l2r **{R['l2r_rules_first']:.1f}**. {note}", "",
         "| run | tune rules / alone / first / first_rf | dev-S alone | first | first_rf | rules_first | hold rules / alone / first / first_rf / rules_first |",
         "|---|---|---|---|---|---|---|"]
    cell = lambda x: "{:.1f} ({:+.1f} [{:+.1f}, {:+.1f}])".format(x["macro"], x["gain"], *x["boot_vs_ref"])
    bars = {}
    for n in runs:
        t, d, h = tune[n], devs[n]["combos"], hold[n]
        L.append(f"| {n} | {t['rules'][2]} / {t['combos']['alone']['acc'][2]} / {t['combos']['first']['acc'][2]} / "
                 f"{t['combos']['first_rf']['acc'][2]} | {cell(d['alone'])} | {cell(d['first'])} | {cell(d['first_rf'])} | "
                 f"{cell(d['rules_first'])} | {h['rules'][2]} / " + " / ".join(str(h['combos'][c]['acc'][2]) for c in COMBOS) + " |")
        b = {}
        for c in ("alone", "first", "first_rf"):
            ok = d[c]["gain"] >= DEVS_GAIN and d[c]["boot_vs_ref"][0] > 0
            ok &= h["combos"][c]["acc"][2] >= h["rules"][2] - (HOLD_SLACK if c == "alone" else 0)
            if c == "alone":
                ok &= t["combos"][c]["acc"][2] >= t["rules"][2] - TUNE_SLACK
            b[c] = bool(ok)
        bars[n] = b
    pick = names[0]
    verdict = {c: all(bars[n][c] for n in cands[pick]) for c in ("alone", "first", "first_rf")}
    L += ["", f"Bars for the pick {pick} (every run, or the ensemble itself): " + json.dumps(verdict), ""]
    for n in runs:
        for c in ("alone", "first_rf"):
            for x in hold[n]["combos"][c]["changed"]:
                L.append(f"- hold {n} {c} {x['id']}: gold {x['gold']}, rules {x['rules']}, system {x['system']}")
    rep = dict(chosen=pick, runs={n: str(s["parts"]) for n, s in runs.items()},
               priors={n: s["prior"] for n, s in runs.items() if s.get("prior")}, tune=tune, devs=devs, hold=hold, bars=bars, verdict=verdict)
    return L, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("sweep", "final", "repro", "explore", "evalv"))
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    dict(sweep=sweep, final=final, repro=repro, explore=explore, evalv=evalv)[a.stage](a.names)


if __name__ == "__main__":
    main()
