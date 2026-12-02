"""Tables for short_sense_pair (README.md): every system on contraction val, dev-S, dev-R tune; dev-R hold only with --hold.

    python -m frontend.experiments.short_sense_pair.report [--hold SYSTEM[,SYSTEM]]   # -> outputs/short_sense_pair/{report.json,results.md}

Scores: zero-shot and l2r from encode.py's enc_<set>.npz, the probe from scores_probe_<set>.jsonl, pair_ft / pair_ft_cls from
ft/scores_{cos,cls}_<set>.jsonl (the cluster run dir copied back). dev-S rules and l2r are short_sense_rerank's stored rows;
dev-R rules are computed here once (the target labelled SHORT, as dev-S's ``rules``) and cached in devr_rules.jsonl.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from shared.rng import rng_for

from . import evalsets
from .encode import OUT
from .probe import load as load_enc
from .probe import macro as val_macro

LAYERS = ("last", "l4")
REF = "l2r"


def _rows(path: Path):
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


def system_scores(name: str, out: Path) -> dict[str, dict[str, dict[str, float]]]:
    """-> {system: {item id: {sense: score}}} for one set"""
    z, rows = load_enc(name, out)
    per: dict[str, list] = {}
    for lay in LAYERS:
        for kind in ("sim_pair", "sim_single"):
            if f"{kind}_{lay}" in z:
                per[f"{kind}_{lay}"] = z[f"{kind}_{lay}"].tolist()
    if "l2r" in z:
        per["l2r"] = z["l2r"].tolist()
    out_s: dict[str, dict[str, dict[str, float]]] = {}
    for sysname, scores in per.items():
        d = out_s.setdefault(sysname, {})
        for r, s in zip(rows, scores):
            e = d.setdefault(r["id"], {})
            e[r["sense"]] = max(e.get(r["sense"], -math.inf), float(s))
    files = {"probe": out / f"scores_probe_{name}.jsonl", "pair_ft": out / "ft" / f"scores_cos_{name}.jsonl",
             "pair_ft_cls": out / "ft" / f"scores_cls_{name}.jsonl"}
    for sysname, p in files.items():
        for r in _rows(p):
            e = out_s.setdefault(sysname, {}).setdefault(r["id"], {})
            e[r["sense"]] = max(e.get(r["sense"], -math.inf), float(r["score"]))
    return out_s


def pick(scores: dict[str, float]) -> tuple[str, float]:
    top = sorted(scores.items(), key=lambda kv: -kv[1])
    return top[0][0], (top[0][1] - top[1][1]) if len(top) > 1 else math.inf


def _fam_macro(items, ans) -> tuple[dict, float]:
    by = collections.defaultdict(lambda: [0, 0])
    for it, a in zip(items, ans):
        by[it["family"]][0] += a == it["sense"]
        by[it["family"]][1] += 1
    fam = {f: 100 * c / n for f, (c, n) in sorted(by.items())}
    return fam, sum(fam.values()) / len(fam)


def _boot(items, a, b, n=1000):
    """paired bootstrap within family: 95% interval of macro(a) - macro(b)"""
    rng = rng_for("short_sense_pair", "boot")
    fams = collections.defaultdict(list)
    for k, it in enumerate(items):
        fams[it["family"]].append(k)
    diffs = []
    for _ in range(n):
        d = 0.0
        for ks in fams.values():
            s = [ks[rng.randrange(len(ks))] for _ in ks]
            d += (sum(a[k] == items[k]["sense"] for k in s) - sum(b[k] == items[k]["sense"] for k in s)) / len(s)
        diffs.append(100 * d / len(fams))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def devr_rules(items, out: Path, name: str = "devr_rules.jsonl") -> dict[str, str | None]:
    """the rules' reading of every item (the form forced to a short-form tag), cached in ``out/name``"""
    from frontend.experiments.short_sense_rerank.bench import rules_reading
    path = out / name
    have = {r["id"]: r["rules"] for r in _rows(path)}
    with path.open("a", encoding="utf-8") as fh:
        for it in items:
            if it["id"] in have:
                continue
            rs = rules_reading(it["words"], it["i"], it["pair"], force_short=True)
            have[it["id"]] = rs["sense"]
            fh.write(json.dumps(dict(id=it["id"], rules=rs["sense"], how=rs["how"]), ensure_ascii=False, sort_keys=True) + "\n")
    return have


def _acc(items, ans):
    """micro (% of forms) and macro over gold meanings"""
    by = collections.defaultdict(list)
    for it, a in zip(items, ans):
        by[it["sense"]].append(a == it["sense"])
    micro = 100 * sum(sum(x) for x in by.values()) / max(1, len(items))
    return micro, 100 * sum(sum(x) / len(x) for x in by.values()) / max(1, len(by)), sum(sum(x) for x in by.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--hold", help="systems to read on dev-R hold (once, at the end)")
    a = ap.parse_args()
    out = Path(a.out)
    rep: dict = {}

    # ---- contraction val: every system standalone; the layer of each zero-shot system
    val = system_scores("val", out)
    gold_val = {r["id"]: r["gold"] for r in load_enc("val", out)[1]}
    rep["val"] = {}
    for s, d in val.items():
        by = collections.defaultdict(list)
        for i, sc in d.items():
            if i in gold_val:
                by[gold_val[i]].append(pick(sc)[0] == gold_val[i])
        rep["val"][s] = 100 * sum(sum(x) / len(x) for x in by.values()) / len(by)
    layer = {k: max(LAYERS, key=lambda lay: rep["val"].get(f"{k}_{lay}", -1)) for k in ("sim_pair", "sim_single")}
    rep["layer"] = layer
    names = {f"{k}_{layer[k]}": k for k in layer}

    def systems(sc):
        d = {names.get(s, s): v for s, v in sc.items() if s in names or not s.startswith("sim_")}
        return d

    # ---- dev-S gold
    devs_items = {it["id"]: it for it in evalsets.devs()}
    ds = systems(system_scores("devs", out))
    ds["l2r"] = {i: it["l2r"] for i, it in devs_items.items() if it["l2r"]}
    common = sorted(set.intersection(*(set(v) for v in ds.values())) & {i for i, it in devs_items.items() if it["split"] == "gold"})
    gi = [devs_items[i] for i in common]
    rules = [it["rules"] for it in gi]
    _, rules_macro = _fam_macro(gi, rules)
    rep["devs"] = dict(n=len(gi), rules=rules_macro, systems={})
    ans_rf = {}
    for s, d in ds.items():
        picks = [pick(d[i]) for i in common]
        alone = [p[0] for p in picks]
        rf = [r if r is not None else p for r, p in zip(rules, alone)]
        ans_rf[s] = rf
        fam, m_rf = _fam_macro(gi, rf)
        rep["devs"]["systems"][s] = dict(alone=_fam_macro(gi, alone)[1], rules_first=m_rf, fam_rules_first=fam,
                                         margins=[p[1] for p in picks])

    # ---- dev-R tune (and hold, on request)
    devr_all = [it for it in evalsets.devr()]
    dr = systems(system_scores("devr", out))
    rules_r = devr_rules([it for it in devr_all if it["split"] == "tune" or a.hold], out)
    rep["devr"] = {}
    margin = {}
    for split in ("tune",) + (("hold",) if a.hold else ()):
        keep = set(a.hold.split(",")) | {REF} if split == "hold" else set(dr)
        its = [it for it in devr_all if it["split"] == split and all(it["id"] in dr[s] for s in dr)]
        rr = [rules_r[it["id"]] for it in its]
        res = dict(n=len(its), by_how=dict(collections.Counter(it["how"] for it in its)), rules=_acc(its, rr), systems={})
        for s in sorted(keep & set(dr)):
            picks = [pick(dr[s][it["id"]]) for it in its]
            alone = [p[0] for p in picks]
            rf = [r if r is not None else p for r, p in zip(rr, alone)]
            per_gold = collections.defaultdict(lambda: [0, 0])
            for it, x in zip(its, alone):
                per_gold[f"{it['key']}:{it['sense']}"][0] += x == it["sense"]
                per_gold[f"{it['key']}:{it['sense']}"][1] += 1
            e = dict(alone=_acc(its, alone), rules_first=_acc(its, rf), per_gold_alone=dict(sorted(per_gold.items())))
            if split == "tune":                  # system first above m, else rules: the smallest m not worse than the rules
                ms = sorted({p[1] for p in picks if math.isfinite(p[1])})
                grid = [0.0] + [float(np.quantile(ms, q)) for q in np.linspace(0.05, 1, 20)] + [math.inf] if ms else [math.inf]
                base = res["rules"][2]
                for m in grid:
                    sf = [p[0] if p[1] >= m else r for r, p in zip(rr, picks)]
                    if _acc(its, sf)[2] >= base:
                        margin[s] = m
                        e["system_first"] = dict(margin=m, acc=_acc(its, sf), decided=sum(p[1] >= m for p in picks))
                        break
            elif s in margin:                    # hold: the margin fixed on tune; no more forms wrong than the rules
                m = margin[s]
                sf = [p[0] if p[1] >= m else r for r, p in zip(rr, picks)]
                e["system_first"] = dict(margin=m, acc=_acc(its, sf), decided=sum(p[1] >= m for p in picks),
                                         not_worse_than_rules=_acc(its, sf)[2] >= res["rules"][2],
                                         changed=[dict(id=it["id"], gold=it["sense"], rules=r, system=x)
                                                  for it, r, x in zip(its, rr, sf) if x != r])
            res["systems"][s] = e
        rep["devr"][split] = res

    # ---- dev-S: system first above the dev-R margin; bootstrap against rules-first l2r
    for s, e in rep["devs"]["systems"].items():
        m = margin.get(s, math.inf)
        alone = [pick(ds[s][i])[0] for i in common]
        mg = e.pop("margins")
        sf = [x if mm >= m else r for x, mm, r in zip(alone, mg, rules)]
        fam_sf, m_sf = _fam_macro(gi, sf)
        e["system_first"] = dict(margin=m, macro=m_sf, fam=fam_sf, decided=sum(mm >= m for mm in mg),
                                 overrode_rules=sum(r is not None and x != r for x, r in zip(sf, rules)))
        # post hoc (not declared): below the margin fall back to rules first, not the rules alone
        e["system_first_then_rules_first"] = _fam_macro(gi, [x if mm >= m or r is None else r
                                                             for x, mm, r in zip(alone, mg, rules)])[1]
        if s != REF:
            e["boot_rules_first_vs_l2r"] = _boot(gi, ans_rf[s], ans_rf[REF])
            e["boot_system_first_vs_l2r"] = _boot(gi, sf, ans_rf[REF])
            ref = rep["devs"]["systems"][REF]["rules_first"]
            tune = rep["devr"]["tune"]["systems"]
            e["passes"] = bool(e["rules_first"] - ref >= 2 and e["boot_rules_first_vs_l2r"][0] > 0
                               and tune[s]["rules_first"][2] >= tune[REF]["rules_first"][2])
            # system first: dev-S part of the bar here; dev-R hold (no more wrong than the rules) is read with --hold
            e["passes_system_first_devs"] = bool(m_sf - ref >= 2 and e["boot_system_first_vs_l2r"][0] > 0)
    cost = {f"{n} ({json.loads(p.read_text()).get('device', 'cpu')})": json.loads(p.read_text())["ms_per_form"]
            for n, p in (("devr", out / "cpu_devr" / "enc_devr.meta.json"), ("devs", out / "enc_devs.meta.json"),
                         ("devr", out / "enc_devr.meta.json")) if p.exists()}
    ft_meta = out / "ft" / "train_log.jsonl"
    if ft_meta.exists():
        cost["pair_ft (gpu, eval sets)"] = {k: v for r in _rows(ft_meta) for k, v in r.items() if k.startswith("ms_per_form")}
    rep["cost_ms_per_form"] = cost
    if (out / "ft" / "train_log.jsonl").exists():
        rep["ft_log"] = _rows(out / "ft" / "train_log.jsonl")
    if (out / "probe_grid.json").exists():
        rep["probe"] = json.loads((out / "probe_grid.json").read_text())
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    _md(out, rep)


def _md(out: Path, rep: dict):
    S = rep["devs"]["systems"]
    T = rep["devr"]["tune"]
    L = [f"# short_sense_pair results (layers chosen on val: {rep['layer']})", "",
         f"dev-S gold rows encoded: {rep['devs']['n']}; rules alone {rep['devs']['rules']:.1f}. dev-R tune forms: {T['n']} {T['by_how']};"
         f" rules {T['rules'][0]:.1f}% ({T['rules'][2]} right).", "",
         "| system | val macro | dev-S alone | dev-S rules first | vs l2r (95%) | dev-S system first (margin) | vs l2r (95%) | dev-R tune alone | dev-R tune rules first | passes (rules first) | passes (system first, dev-S part) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sorted(S, key=lambda k: -S[k]["rules_first"]):
        e, t = S[s], T["systems"].get(s, {})
        b = e.get("boot_rules_first_vs_l2r")
        vs = "" if b is None else "{:+.1f} [{:+.1f}, {:+.1f}]".format(e["rules_first"] - S[REF]["rules_first"], b[0], b[1])
        v = rep["val"].get(s, rep["val"].get(s + "_" + rep["layer"].get(s, ""), float("nan")))
        b2 = e.get("boot_system_first_vs_l2r")
        sf = e["system_first"]
        vs2 = "" if b2 is None else "{:+.1f} [{:+.1f}, {:+.1f}]".format(sf["macro"] - S[REF]["rules_first"], b2[0], b2[1])
        L.append(f"| {s} | {v:.1f} | {e['alone']:.1f} | **{e['rules_first']:.1f}** | {vs} | "
                 f"{sf['macro']:.1f} ({sf['margin']:.3g}) | {vs2} | "
                 f"{t.get('alone', [float('nan')])[0]:.1f} | {t.get('rules_first', [float('nan')])[0]:.1f} | {e.get('passes', '')} | "
                 f"{e.get('passes_system_first_devs', '')} |")
    L += ["", "## dev-S rules first, per family", ""]
    fams = list(S[REF]["fam_rules_first"])
    L += ["| system | " + " | ".join(f[2:] for f in fams) + " |", "|---|" + "---|" * len(fams)]
    for s in S:
        L.append(f"| {s} | " + " | ".join(f"{S[s]['fam_rules_first'][f]:.1f}" for f in fams) + " |")
    L += ["", f"## dev-S system first (margin from dev-R tune), per family; rules alone {rep['devs']['rules']:.1f}", "",
          "| system | " + " | ".join(f[2:] for f in fams) + " | forms decided by the system | rules' reading overridden | then rules first (post hoc) |",
          "|---|" + "---|" * (len(fams) + 3)]
    for s in S:
        sf = S[s]["system_first"]
        L.append(f"| {s} | " + " | ".join(f"{sf['fam'][f]:.1f}" for f in fams)
                 + f" | {sf['decided']}/{rep['devs']['n']} | {sf['overrode_rules']} | {S[s]['system_first_then_rules_first']:.1f} |")
    sft = {s: e["system_first"] for s, e in T["systems"].items() if "system_first" in e}
    L += ["", "dev-R tune system first at the chosen margin: " + "; ".join(
        f"{s} {e['acc'][2]} right, {e['decided']} decided by the system" for s, e in sft.items())]
    L += ["", "## dev-R tune, standalone, per gold meaning (right / forms)", ""]
    golds = sorted({g for e in T["systems"].values() for g in e["per_gold_alone"]})
    L += ["| meaning | " + " | ".join(T["systems"]) + " |", "|---|" + "---|" * len(T["systems"])]
    for g in golds:
        L.append(f"| {g} | " + " | ".join("{}/{}".format(*T["systems"][s]["per_gold_alone"].get(g, [0, 0])) for s in T["systems"]) + " |")
    if "hold" in rep["devr"]:
        H = rep["devr"]["hold"]
        L += ["", f"## dev-R hold (read once): {H['n']} forms, rules {H['rules'][0]:.1f}% ({H['rules'][2]} right)", ""]
        for s, e in H["systems"].items():
            line = f"- {s}: alone {e['alone'][0]:.1f}% ({e['alone'][2]} right), rules first {e['rules_first'][0]:.1f}% ({e['rules_first'][2]} right)"
            if "system_first" in e:
                sf = e["system_first"]
                line += (f"; system first (margin {sf['margin']:.3g}) {sf['acc'][0]:.1f}% ({sf['acc'][2]} right, "
                         f"{sf['decided']} decided, {len(sf['changed'])} changed from the rules), "
                         f"no more wrong than the rules: **{sf['not_worse_than_rules']}**")
            L.append(line)
            for c in e.get("system_first", {}).get("changed", []):
                L.append(f"  - {c['id']}: gold {c['gold']}, rules {c['rules']}, system first {c['system']}")
    L += ["", f"Cost (ms per form; device in brackets): {json.dumps(rep.get('cost_ms_per_form', {}))}"]
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
