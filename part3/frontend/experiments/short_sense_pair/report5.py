"""Phases 5 and 5b (README): one frozen MuRIL with LoRA adapters; deciders mean / linear / vote.

    python -m frontend.experiments.short_sense_pair.report5 pilot [--phase 5b]  # the pilot's setting per recipe (val only)
    python -m frontend.experiments.short_sense_pair.report5 read [--phase 5b]   # the deciders against B's bars

Phase 5: top 4 layers, run dirs ``p5_<recipe>_<lr>_r<k>``, span runs 1-3 + pair runs 1-2 -> ``pilot5.json``, ``results5_l5.md``.
Phase 5b: all 12 layers, ``p5b_<recipe>_<lr>_e<epochs>_r<k>``, span 1-3 + pair 1-3 -> ``pilot5b.json``, ``results5b_l6.md``.
Phase 5b2: 5b's second set, runs 4-6 at ``pilot5b.json``'s settings (no pilot) -> ``p5b2_dec_*``, ``results5b2_l6.md``.
Recipe ``span`` (head proto) or ``pair`` (head cls); run dirs are copied from the cluster under ``ROOT3``. ``linear`` and ``vote`` are
written as one-part score files (``ROOT3/<dec>_dec_<name>/scores_dec_<set>.jsonl``) so report4's reader treats them like any
part. No model is loaded.
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from .report2 import _logp, _scores
from .report3 import ROOT3
from .report4 import PAIR, SPAN, _read

HEAD = {"span": "proto", "pair": "cls"}
# a phase's settings in tie-break order (a tie goes to the earlier one): phase 5 the lower lr; phase 5b fewer epochs, then lower lr
_G5B = tuple(f"{lr}_e{ep}" for ep in (3, 6) for lr in ("2e-4", "5e-4", "1e-3"))
# prefix: run dirs; dec: the deciders' dirs; pilot: the phase whose pilot file fixes the settings
PHASES = {
    "5": dict(prefix="p5", dec="p5", pilot="5", settings=("1e-4", "2e-4", "5e-4"), runs={"span": (1, 2, 3), "pair": (1, 2)},
              stem="l5", title="one MuRIL, five LoRA adapters (top 4 layers)"),
    "5b": dict(prefix="p5b", dec="p5b", pilot="5b", settings=_G5B, runs={"span": (1, 2, 3), "pair": (1, 2, 3)},
               stem="l6", title="one MuRIL, six LoRA adapters (all 12 layers)"),
    "5b2": dict(prefix="p5b", dec="p5b2", pilot="5b", settings=_G5B, runs={"span": (4, 5, 6), "pair": (4, 5, 6)},
                stem="l6", title="one MuRIL, six LoRA adapters (all 12 layers), second set (runs 4-6)"),
    "5b12": dict(prefix="p5b", dec="p5b12", pilot="5b", settings=_G5B, runs={"span": tuple(range(1, 7)), "pair": tuple(range(1, 7))},
                 stem="l6", title="one MuRIL, both sets' twelve LoRA adapters (all 12 layers)"),
}
SETS = ("devr", "devs", "evalv", "val")
TIE = 0.005                                     # vote: the mean's probability x this breaks a tie (README: under 0.01)
ORDER = ("mean", "vote", "linear")              # declared: if several pass, the first is proposed


def _run(ph: str, recipe: str, setting: str, k: int):
    return ROOT3 / f"{PHASES[ph]['prefix']}_{recipe}_{setting}_r{k}"


def _val_macro(run, head: str) -> float:
    """macro accuracy over meanings on the run's contraction val rows (ids not ``gen:``), at its saved step"""
    gold, by = {}, {}
    for line in (run / f"scores_{head}_val.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["id"].startswith("gen:"):
            continue
        gold[r["id"]] = r["gold"]
        e = by.setdefault(r["id"], {})
        e[r["sense"]] = max(e.get(r["sense"], -math.inf), float(r["score"]))
    acc: dict[str, list[bool]] = {}
    for i, e in by.items():
        acc.setdefault(gold[i], []).append(max(e, key=e.get) == gold[i])
    return 100 * sum(sum(v) / len(v) for v in acc.values()) / len(acc)


def pilot(ph: str) -> dict[str, str]:
    assert PHASES[ph]["pilot"] == ph, f"phase {ph} reads phase {PHASES[ph]['pilot']}'s pilot; it has none of its own"
    out, rows, grid = {}, {}, PHASES[ph]["settings"]
    for recipe, head in HEAD.items():
        rows[recipe] = {g: _val_macro(_run(ph, recipe, g, 1), head) for g in grid
                        if (_run(ph, recipe, g, 1) / f"scores_{head}_val.jsonl").is_file()}
        assert len(rows[recipe]) == len(grid), f"{recipe}: pilot runs missing ({sorted(rows[recipe])})"
        out[recipe] = max(grid, key=lambda g: (rows[recipe][g], -grid.index(g)))
    rep = dict(val_macro=rows, lr=out, full_finetune_val=_full_ft_val())
    (ROOT3 / f"pilot{ph}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return out


def _full_ft_val() -> dict[str, list[float]]:
    """B's own parts on the same criterion, for reference"""
    return {"span": [round(_val_macro(d, h), 2) for d, h in SPAN], "pair": [round(_val_macro(d, h), 2) for d, h in PAIR]}


def adapters(ph: str) -> list[tuple]:
    pick = json.loads((ROOT3 / f"pilot{PHASES[ph]['pilot']}.json").read_text())["lr"]
    return [(_run(ph, r, pick[r], k), HEAD[r]) for r in ("span", "pair") for k in PHASES[ph]["runs"][r]]


def _each(parts, name: str) -> tuple[list[str], list[dict[str, dict[str, float]]]]:
    """the forms every part scored, and each part's log-probabilities on them"""
    raw = [_scores(d, name, h) for d, h in parts]
    ids = sorted(set.intersection(*(set(e) for e in raw)))
    return ids, [{i: _logp(e[i]) for i in ids} for e in raw]


def fit_linear(parts) -> list[float]:
    """w >= 0, one per part, by cross-entropy on the contraction val rows (projected gradient descent, deterministic)"""
    ids, lp = _each(parts, "val")
    ids = [i for i in ids if not i.startswith("gen:")]
    gold = {}
    for d, h in parts[:1]:
        for line in (d / f"scores_{h}_val.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            gold[r["id"]] = r["gold"]
    M = max(len(lp[0][i]) for i in ids)
    L = np.zeros((len(ids), len(parts), M))                              # forms x parts x meanings (padded)
    mask = np.zeros((len(ids), M), dtype=bool)
    y = np.zeros(len(ids), dtype=int)
    for n, i in enumerate(ids):
        senses = sorted(lp[0][i])
        L[n, :, : len(senses)] = [[e[i][s] for s in senses] for e in lp]
        mask[n, : len(senses)] = True
        y[n] = senses.index(gold[i])
    rows = np.arange(len(ids))

    def ce(w):
        s = np.where(mask, np.einsum("k,nkm->nm", w, L), -np.inf)
        z = s.max(1, keepdims=True)
        p = np.exp(s - z); p /= p.sum(1, keepdims=True)
        return float(np.mean(np.log(np.exp(s - z).sum(1)) + z[:, 0] - s[rows, y])), p

    w = np.full(len(parts), 1.0 / len(parts))
    for _ in range(3000):
        _, p = ce(w)
        g = (np.einsum("nkm,nm->k", L, p) - L[rows, :, y].sum(0)) / len(ids)
        w = np.maximum(0.0, w - 0.05 * g)
    loss0, _ = ce(np.full(len(parts), 1.0 / len(parts)))
    loss, _ = ce(w)
    print(json.dumps(dict(linear_w=[round(float(x), 4) for x in w], val_forms=len(ids), val_ce=round(loss, 4),
                          val_ce_mean=round(loss0, 4))))
    return [float(x) for x in w]


def _write(ph: str, name: str, sc: dict[str, dict[str, float]], set_name: str):
    d = ROOT3 / f"{PHASES[ph]['dec']}_dec_{name}"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"scores_dec_{set_name}.jsonl").open("w", encoding="utf-8") as fh:
        for i in sorted(sc):
            for s in sorted(sc[i]):
                fh.write(json.dumps(dict(id=i, sense=s, score=sc[i][s]), ensure_ascii=False, sort_keys=True) + "\n")


def deciders(ph: str, parts) -> dict:
    w = fit_linear(parts)
    for name in SETS:
        ids, lp = _each(parts, name)
        lin, vote = {}, {}
        for i in ids:
            senses = sorted(lp[0][i])
            lin[i] = {s: sum(wk * e[i][s] for wk, e in zip(w, lp)) for s in senses}
            mean = {s: sum(e[i][s] for e in lp) / len(lp) for s in senses}
            pm = {s: math.exp(v) for s, v in _logp(mean).items()}
            votes = {s: 0 for s in senses}
            for e in lp:
                votes[max(e[i], key=e[i].get)] += 1
            vote[i] = {s: votes[s] + TIE * pm[s] for s in senses}
        _write(ph, "linear", lin, name)
        _write(ph, "vote", vote, name)
    return dict(linear_w=w)


def read(ph: str):
    cfg = PHASES[ph]
    parts = adapters(ph)
    meta = deciders(ph, parts)
    span = [p for p in parts if p[1] == "proto"]
    pair = [p for p in parts if p[1] == "cls"]
    sysname, dec = cfg["stem"].upper(), cfg["dec"] + "_dec_"
    cands = {"B": {"B": dict(parts=SPAN + PAIR)},
             "mean": {f"{sysname}/mean": dict(parts=parts)},
             "vote": {f"{sysname}/vote": dict(parts=[(ROOT3 / f"{dec}vote", "dec")])},
             "linear": {f"{sysname}/linear": dict(parts=[(ROOT3 / f"{dec}linear", "dec")])},
             "x_span3": {"x/span3 (mean)": dict(parts=span)}}
    if ph != "5":
        cands["x_pair3"] = {"x/pair3 (mean)": dict(parts=pair)}
        cands["x_A1A4"] = {"x/A1+A4 (mean)": dict(parts=[span[0], pair[0]])}
    for k, p in enumerate(parts, 1):
        cands[f"x_A{k}"] = {f"x/A{k} {p[0].name}": dict(parts=[p])}
    pick = json.loads((ROOT3 / f"pilot{PHASES[ph]['pilot']}.json").read_text())["lr"]
    _read(cands, f"# short_sense_pair phase {ph}: {cfg['title']}; deciders (first_rf; stored scores)",
          cfg["stem"], [f"Adapters: {', '.join(p[0].name + ':' + p[1] for p in parts)} (pilot: span {pick['span']}, pair {pick['pair']}).",
                        f"linear weights (A1..A{len(parts)}): {', '.join(f'{x:.3f}' for x in meta['linear_w'])}.",
                        f"Declared order if several deciders pass: {', '.join(ORDER)}. Rows `x/...` are reported beside, not chosen from."],
          {f"{sysname}/mean", f"{sysname}/vote", f"{sysname}/linear"}, phase=ph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("pilot", "read"))
    ap.add_argument("--phase", default="5", choices=tuple(PHASES))
    a = ap.parse_args()
    pilot(a.phase) if a.stage == "pilot" else read(a.phase)


if __name__ == "__main__":
    main()
