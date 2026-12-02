"""Salvage generated rows that reconcile dropped (Member A, 30 Nov: the two models' strict agreement threw away 14.7k of 38.5k).

    python -m dataset_generation.data.final_v7.salvage --gen GEN.jsonl --labels LABELS_DIR --dropped DROPPED.jsonl --out OUT_DIR

Three rules, each deterministic; a row no rule settles stays dropped. Every kept row is built by reconcile.reconcile_row itself
(values, language fixes, the B/I spans), so salvaged rows have the same shape as strict ones.
1. plan_disagree / plan_lang / plan_span: both models AGREE on every span; only the generation plan differs. The models' agreed
   labels are kept (the plan is what the writer was asked for, not what it wrote).
2. lang_only: the models agree on every span's edges and class and differ only in a span's reading language. The v7 language
   rule (lang_rule.rule_lang, code) decides number facts; a planned slot with a language decides the others; else the row stays out.
3. plan_vote: the models differ on spans that all sit on planned slots, and exactly one model's spans fit every planned slot. That
   model's read wins 2 to 1 (the plan is the third vote).
4. gemma_on_plan (--gemma-wins): any remaining divergence takes Gemma's read when it fits every planned slot (the labelling prompt
   was tuned on Gemma; Member A, 30 Nov). Only Gemma and Qwen label; no third model.
Writes OUT_DIR/salvage.jsonl (train split only) and OUT_DIR/salvage.md (counts per rule and cell, examples).
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
from pathlib import Path

from dataset_generation.data.final_v7 import reconcile as R
from dataset_generation.data.final_v7.lang_rule import rule_lang


def spans_of(row):
    return {(s["i"], s["j"], s["leaf"]): row["langs"][s["i"]] for s in row["spans"]}


def fits_plan(row, plan):
    sp = [(s["i"], s["j"], s["leaf"]) for s in row["spans"]]
    return all(any(a <= p["i"] and p["j"] <= b and lf == p["leaf"] for a, b, lf in sp) for p in plan if p["leaf"] != "PLAIN")


def lang_only(stored, g, q):
    """-> the two reads with the disputed span languages set by rule, or None"""
    sg, sq = spans_of(g), spans_of(q)
    if set(sg) != set(sq): return None
    plan = stored.get("plan") or []
    ordered = sorted(sg)
    g2, q2 = copy.deepcopy(g), copy.deepcopy(q)
    for n, (i, j, leaf) in enumerate(ordered):
        if sg[(i, j, leaf)] == sq[(i, j, leaf)]: continue
        lang, _why = rule_lang(stored["tokens"], g["langs"], ordered, n, stored["pair"])
        if lang is None:
            slot = [p for p in plan if p.get("lang") and p["i"] <= i and j <= p["j"] or (p.get("lang") and i <= p["i"] and p["j"] <= j)]
            lang = slot[0]["lang"] if len(slot) == 1 else None
        if lang is None: return None
        for k in range(i, j): g2["langs"][k] = lang; q2["langs"][k] = lang
    return g2, q2


def plan_vote(stored, g, q):
    plan = [p for p in (stored.get("plan") or []) if p["leaf"] != "PLAIN"]
    if not plan: return None
    kg, kq = R.span_key(g), R.span_key(q)
    disputed = {(a, b) for a, b, _l, _g in set(kg) ^ set(kq)}
    if not all(any(not (b <= p["i"] or p["j"] <= a) for p in plan) for a, b in disputed): return None
    fg, fq = fits_plan(g, plan), fits_plan(q, plan)
    if fg == fq: return None
    w = g if fg else q
    return w, copy.deepcopy(w)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=Path, required=True); ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--dropped", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gemma-wins", action="store_true", help="rule 4: a divergence no other rule settles takes Gemma's on-plan read")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    gen = {r["id"]: r for r in R.rd(a.gen)}
    outs = {m: R.labels_of(a.labels, "gen", m) for m in R.MODELS}
    with open(a.dropped, encoding="utf-8") as _fh:
        dropped = [json.loads(l) for l in _fh]
    cnt, vagree = collections.Counter(), collections.defaultdict(collections.Counter)
    rules, cells, ex, kept = collections.Counter(), collections.Counter(), collections.defaultdict(list), []
    for d in dropped:
        rid, why = d["id"], d["why"]
        stored = gen.get(rid)
        g, q = outs["gemma"].get(rid), outs["qwen"].get(rid)
        if stored is None or not (R.ok(g) and R.ok(q)): continue
        rule, pair = None, None
        if why in ("plan_disagree", "plan_lang", "plan_span"):
            rule, pair, stored = "agreed_off_plan", (g, q), dict(stored, plan=None)
        elif why == "models_disagree":
            pair = lang_only(stored, g, q)
            if pair: rule = "lang_only"
            else:
                pair = plan_vote(stored, g, q)
                if pair: rule = "plan_vote"
                elif a.gemma_wins and R.plan_check(stored.get("plan") or [], sorted(R.span_key(g)), {"gemma": g}) is None:
                    pair, rule = (g, copy.deepcopy(g)), "gemma_on_plan"
        if not rule: continue
        row, res = R.reconcile_row(stored, {"gemma": pair[0], "qwen": pair[1]}, True, cnt, vagree)
        if row is None and res.startswith("plan"):                      # rule 1 again: the models agree, the plan does not
            row, res = R.reconcile_row(dict(stored, plan=None), {"gemma": pair[0], "qwen": pair[1]}, True, cnt, vagree)
        if row is None:
            rules[f"{rule}: still dropped ({res})"] += 1; continue
        if row.get("split") != "train": rules[f"{rule}: held out (not train)"] += 1; continue
        row["salvage"] = rule
        kept.append(row); rules[rule] += 1; cells[(rule, stored.get("cell"))] += 1
        if len(ex[rule]) < 4: ex[rule].append(" ".join(row["tokens"])[:140])
    R.wr(a.out / "salvage.jsonl", kept)
    L = ["# salvage of reconcile's dropped generated rows", "", f"dropped rows read: {len(dropped)}; salvaged into train: {len(kept)}", "",
         "| rule / outcome | rows |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in rules.most_common()]
    L += ["", "| rule | cell | rows |", "|---|---|---:|"] + [f"| {r} | {c} | {v} |" for (r, c), v in sorted(cells.items())]
    for r, xs in ex.items(): L += ["", f"examples, {r}:", ""] + [f"- {x}" for x in xs]
    (a.out / "salvage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
