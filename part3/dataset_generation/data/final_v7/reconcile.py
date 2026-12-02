"""Reconcile the second read (docs/plans/final_tagger_run.md §4.3-4.6): stored label vs Gemma v7 vs Qwen v7 -> the training rows.

  python -m dataset_generation.data.final_v7.reconcile --sets outputs/final_v7/sets --labels outputs/final_v7/labels --out outputs/final_v7/data

read rows (re-tagged by both models): the span set (edges, leaf, span lang) that at least two of {stored, Gemma, Qwen} give is kept; no two
agree -> the row is dropped. Plain-word lang: majority of the versions read (a tie keeps the stored one). value rows (value pass only):
the stored spans are kept. Values, for every span with more than one legal value: a value that two of the versions holding that span give
wins; versions that disagree -> a partial label over the values they gave (`LEAF.a|b`); fewer than two votes -> the stored value
(itself often partial). Then the two shape rules of sets.py (C1, C2) again, and the cap on synthetic ID spans (plan §4.6:
gemma_v5_synth rows holding ID spans are dropped at random, rng_for("final_v7_reconcile", "id_cap"), until <= --id-cap; real and CuCom
rows are kept). Dev rows (attrs_v5dev) are reconciled the same way but never capped. Mined real rows (--mine, plan §5.1 / §5.3) have no
stored label: kept only when Gemma and Qwen give the same span set; a plain word whose lang they split goes native when written in native
script, else Gemma's (counted as mine_lang_tie). Generated rows (--gen, write.py; plan §5.3) are read like mined rows, and every planned
slot must lie inside one agreed span of the planned leaf (and planned lang, when the plan fixes one), else `plan_disagree`; the plan's
value counts as the stored vote.

Writes: train_v7.jsonl (split train only), v5dev.jsonl, synth_dev.jsonl (attrs_synth6 rows of split dev), dropped.jsonl ({id, why}), reconcile.md (counts; per-source disagreement on the 20% sample, plan
§4.4: a source above 15% span disagreement is flagged for a full re-read; per-leaf value agreement Gemma vs Qwen).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from dataset_generation.data.final_v7 import fixes as F
from dataset_generation.data.final_v7.sets import lang_fixes
from shared import tags_v7 as T
from shared.rng import rng_for

MODELS = ("gemma", "qwen")
NATIVE_SCRIPT = re.compile(r"[\u0900-\u097F\u0B80-\u0BFF]")
SYNTH_ID_SOURCES = ("gemma_v5_synth",)


def rd(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id(p):
    return {r["id"]: r for r in rd(p)} if p.exists() else {}


def labels_of(d, name, model):
    """{id: row} from <name>.<model>.jsonl plus its shards <name>.<model>.s<i>of<n>.jsonl (label.sh SHARD); the first file holding an
    id wins (the unsharded file, then shards in name order)"""
    out = {}
    for p in [d / f"{name}.{model}.jsonl"] + sorted(d.glob(f"{name}.{model}.s*of*.jsonl")):
        for i, r in by_id(p).items(): out.setdefault(i, r)
    return out


def span_key(row):
    """((i, j, leaf, lang), ...) of a row"""
    return tuple((s["i"], s["j"], s["leaf"], row["langs"][s["i"]]) for s in sorted(row["spans"], key=lambda s: s["i"]))


def span_vals(row):
    return {(s["i"], s["j"], s["leaf"], row["langs"][s["i"]]): T.value_of(s.get("s")) for s in row["spans"]}


def single(v):
    return v if v and v != "*" and "|" not in v else None


def vote_value(leaf, words, lang, stored, models):
    """-> (value for the `s` field, kind): kind agree | partial | stored | fixed (one legal value)"""
    legal = T.allowed(leaf, words, lang)
    if len(legal) <= 1: return "default", "fixed"
    votes = [v for v in [single(stored)] + [single(m) for m in models] if v in legal]
    top = collections.Counter(votes).most_common(1)
    if top and top[0][1] >= 2: return top[0][0], "agree"
    if len(set(votes)) >= 2: return "|".join(v for v in legal if v in set(votes)), "partial"
    return stored or "*", "stored"


def ok(r):
    return r is not None and r.get("status", "ok") == "ok" and r.get("spans") is not None


def plan_check(plan, chosen, vers=None):
    """None when every planned slot (i, j, leaf, lang) lies inside one chosen span of that leaf (and lang, if planned), else why.
    A PLAIN slot (homographs) must lie in no span, and every read in `vers` must give its tokens the planned lang. An `exact` slot must equal the span."""
    for p in plan:
        if p["leaf"] == "PLAIN":
            if any(c[0] < p["j"] and p["i"] < c[1] for c in chosen): return "plan_disagree"
            if p.get("lang") and vers and any(v["langs"][x] != p["lang"] for v in vers.values() for x in range(p["i"], p["j"])): return "plan_lang"
            continue
        hit = [c for c in chosen if c[0] <= p["i"] and p["j"] <= c[1]]
        if len(hit) != 1 or hit[0][2] != p["leaf"]: return "plan_disagree"
        if p.get("exact") and (hit[0][0], hit[0][1]) != (p["i"], p["j"]): return "plan_span"
        if p.get("lang") and hit[0][3] != p["lang"]: return "plan_lang"
    return None


def plan_value(plan, i, j, leaf):
    """the planned value (bare, as span_vals gives) of the slot inside span (i, j), or None"""
    for p in plan or []:
        if i <= p["i"] and p["j"] <= j and p["leaf"] == leaf and p.get("value"): return p["value"]
    return None


def reconcile_row(stored, outs, retag, cnt, vagree):
    """-> (row or None, why)"""
    mined = stored.get("spans") is None                                         # a mined row: no stored label, both models must agree
    n = len(stored["tokens"])
    vers = ({} if mined else {"stored": stored}) | {m: r for m, r in outs.items() if ok(r) and len(r["langs"]) == n}   # a read of another row: unusable
    if mined:
        if len(vers) < 2: return None, "no_model_read"
        if span_key(vers["gemma"]) != span_key(vers["qwen"]): return None, "models_disagree"
        chosen, winners = span_key(vers["gemma"]), ["gemma", "qwen"]
        if stored.get("plan") is not None and (why := plan_check(stored["plan"], chosen, vers)): return None, why
    elif retag:
        if len(vers) < 2: return None, "no_model_read"
        keys = {n: span_key(v) for n, v in vers.items()}
        top = collections.Counter(keys.values()).most_common()
        if top[0][1] < 2: return None, "no_majority"
        chosen = top[0][0]
        if len(top) > 1 and top[1][1] == top[0][1]: return None, "no_majority"     # 2 versions, 1 vs 1 (cannot happen with 3)
        winners = [n for n, k in keys.items() if k == chosen]
        cnt["won_by:" + "+".join(sorted(winners))] += 1
    else:
        chosen = span_key(stored); winners = ["stored"] + [m for m in outs if ok(outs[m]) and span_key(outs[m]) == chosen]
    langs, tags = [], ["PLAIN"] * n
    for k in range(n):
        seen = [v["langs"][k] for v in vers.values()] if retag or mined else [stored["langs"][k]]
        c = collections.Counter(seen).most_common()
        if len(c) == 1 or c[0][1] > c[1][1]: langs.append(c[0][0])
        elif not mined: langs.append(stored["langs"][k])
        else:                                                                    # 1 vs 1: native script -> native, else Gemma's
            cnt["mine_lang_tie"] += 1
            nat = "ta" if stored["pair"] == "ta-en" else "hi"
            langs.append(nat if nat in seen and NATIVE_SCRIPT.search(stored["tokens"][k]) else vers["gemma"]["langs"][k])
    spans = []
    for i, j, leaf, lang in chosen:
        for k in range(i, j): tags[k], langs[k] = leaf, lang
        vals = {w: span_vals(vers[w]).get((i, j, leaf, lang)) for w in winners}
        words = stored["tokens"][i:j]
        if leaf in T.SUBHEADS:
            mv = [vals.get(m) for m in MODELS if m in vals]
            if len(mv) == 2 and single(mv[0]) and single(mv[1]) and len(T.allowed(leaf, words, lang)) > 1:
                vagree[leaf][mv[0] == mv[1]] += 1
            sv = vals.get("stored") if "stored" in vals else plan_value(stored.get("plan"), i, j, leaf)
            v, kind = vote_value(leaf, words, lang, sv, mv)
            cnt[f"value_{kind}"] += 1
            s = f"{leaf}.{v}"
        else: s = f"{leaf}.default"
        spans.append({"i": i, "j": j, "leaf": leaf, "s": s})
    keep = ("id", "pair", "tokens", "source", "split", "file")
    row = {k: stored[k] for k in keep if k in stored}
    row.update(tags=tags, langs=langs, spans=spans, recon={"winners": sorted(winners), "retag": retag,
               "lang_fixed": {m: outs[m].get("lang_fixed", 0) for m in outs if ok(outs[m])}})
    T.check_row(row)
    if not {"gemma", "qwen"} <= set(winners): return None, "models_not_both"     # audit1k: rows one model backed erred 38-50%
    return F.apply(lang_fixes(row, cnt), cnt), "kept"


def disagreement(rows, outs):
    """per source, on the 20% sample: share of rows whose span set (edges, leaf, lang) differs from the stored one, per model"""
    tab = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        if r.get("read_why") != "sample": continue
        src = r.get("source", "?")
        for m in MODELS:
            o = outs[m].get(r["id"])
            if not ok(o): continue
            tab[src][f"{m}_n"] += 1; tab[src][f"{m}_diff"] += span_key(o) != span_key(r)
    return tab


def cap_ids(train, cap, cnt):
    syn = [r for r in train if r.get("source") in SYNTH_ID_SOURCES and any(s["leaf"] == "ID" for s in r["spans"])]
    total = sum(1 for r in syn for s in r["spans"] if s["leaf"] == "ID")
    cnt["synth_id_spans_before"] = total
    if total <= cap: return train, []
    rnd = rng_for("final_v7_reconcile", "id_cap")
    order = sorted(syn, key=lambda r: r["id"]); rnd.shuffle(order)
    drop = set()
    for r in order:
        if total <= cap: break
        drop.add(r["id"]); total -= sum(s["leaf"] == "ID" for s in r["spans"])
    cnt["synth_id_spans_after"] = total
    return [r for r in train if r["id"] not in drop], sorted(drop)


def wr(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", type=Path, required=True); ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--id-cap", type=int, default=15000)
    ap.add_argument("--mine", type=Path, default=None, help="mine.jsonl (mined real rows; labels <labels>/mine.{gemma,qwen}.jsonl)")
    ap.add_argument("--gen", type=Path, default=None, help="gen.jsonl (write.py rows with a plan; labels <labels>/gen.{gemma,qwen}.jsonl)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    cnt, vagree = collections.Counter(), collections.defaultdict(collections.Counter)
    why_by = collections.defaultdict(collections.Counter)
    kept, dropped, tabs = [], [], {}
    for name, retag in (("read", True), ("value", False), ("mine", True), ("gen", True)):
        src = {"mine": a.mine, "gen": a.gen}.get(name) or a.sets / f"{name}.jsonl"
        if name in ("mine", "gen") and not ({"mine": a.mine, "gen": a.gen}[name] and src.exists()): continue
        rows = rd(src)
        ids = collections.Counter(r["id"] for r in rows)
        if (dup := {i for i, k in ids.items() if k > 1}):                        # mine.py gave several sentences of one doc the same id:
            dropped += [{"id": r["id"], "why": "dup_id", "source": r.get("source")} for r in rows if r["id"] in dup]   # labels are by id, so
            cnt[f"{name}_dup_id_rows"] = sum(ids[i] for i in dup); rows = [r for r in rows if r["id"] not in dup]  # unusable
        outs = {m: labels_of(a.labels, name, m) for m in MODELS}
        for m in MODELS: cnt[f"{name}_{m}_missing"] = sum(r["id"] not in outs[m] for r in rows)
        if name == "read": tabs = disagreement(rows, outs)
        for r in rows:
            assert not str(r.get("source", "")).startswith("claude"), r["id"]          # PS §9
            row, why = reconcile_row(r, {m: outs[m].get(r["id"]) for m in MODELS}, retag, cnt, vagree)
            why_by[f"{name}:{r.get('read_why', 'value')}"][why] += 1
            if row is None: dropped.append({"id": r["id"], "why": why, "source": r.get("source")}); continue
            kept.append(row)
    dev = [r for r in kept if r.get("file") == "attrs_v5dev"]
    sdev = [r for r in kept if r.get("file") != "attrs_v5dev" and r.get("split") != "train"]     # synth6 held-out rows: not trained on
    train = [r for r in kept if r.get("file") != "attrs_v5dev" and r.get("split") == "train"]
    train, capped = cap_ids(train, a.id_cap, cnt)
    dropped += [{"id": i, "why": "id_cap"} for i in capped]
    wr(a.out / "train_v7.jsonl", train); wr(a.out / "v5dev.jsonl", dev); wr(a.out / "synth_dev.jsonl", sdev)
    wr(a.out / "dropped.jsonl", dropped)
    leaf = collections.Counter(s["leaf"] for r in train for s in r["spans"])
    L = ["# final_v7 reconcile (stored vs Gemma vs Qwen)", "",
         f"train {len(train)} rows, v5dev {len(dev)} rows, synth_dev {len(sdev)} rows (held out, not trained), dropped {len(dropped)}", "",
         "## outcome per set:why", ""] + [f"- {k}: {dict(v)}" for k, v in sorted(why_by.items())] + [
         "", "## counts", ""] + [f"- {k}: {v}" for k, v in sorted(cnt.items())] + [
         "", "## span disagreement with the stored label on the 20% sample (plan §4.4: > 15% -> full re-read)", "",
         "| source | rows | Gemma | Qwen | flag |", "|---|---|---|---|---|"]
    for src, t in sorted(tabs.items(), key=lambda x: -x[1]["qwen_n"]):
        g = t["gemma_diff"] / max(t["gemma_n"], 1); q = t["qwen_diff"] / max(t["qwen_n"], 1)
        L.append(f"| {src} | {t['qwen_n']} | {g:.1%} | {q:.1%} | {'RE-READ' if max(g, q) > 0.15 else ''} |")
    L += ["", "## value agreement Gemma vs Qwen (spans both read with one value each)", "", "| leaf | spans | agree |", "|---|---|---|"]
    for lf, c in sorted(vagree.items()):
        L.append(f"| {lf} | {c[True] + c[False]} | {c[True] / max(c[True] + c[False], 1):.1%} |")
    L += ["", "## training spans per leaf", "", ", ".join(f"{k} {v}" for k, v in leaf.most_common())]
    (a.out / "reconcile.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
