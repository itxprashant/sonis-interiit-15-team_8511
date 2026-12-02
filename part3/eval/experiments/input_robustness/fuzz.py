"""The format fuzz: eval replies x meaning-preserving perturbations x {raw, sanitized}, through a frontend, scored.

    python -m eval.experiments.input_robustness.fuzz build --set fuzz --out DIR       # items.json (holy-bench format)
    python -m eval.experiments.input_robustness.fuzz local --dir DIR                  # rules-only labels, identity translit
    python -m eval.experiments.input_robustness.fuzz score --dir DIR --system NAME    # tables from DIR/outputs_<NAME>.json

Item id: ``<row id>~<perturbation>~<arm>``; perturbation ``clean`` is the reply as written; arm ``raw`` feeds the text as
it is, ``san`` feeds ``frontend.common.sanitize.sanitize(text)``. Sets (rows never from the eval ``test`` split):
``fuzz`` = the 100 hand-written mid-term replies + 150 + 150 validation replies (seeded sample; the sanitizer was
developed against these); ``holdout`` = 150 + 150 other validation replies, never read while the sanitizer was written
(T1 is judged here); ``holdout2`` = 150 + 150 further validation replies (T2); ``holdout3`` = the next 150 + 123 (T3,
all that is left of Tamil validation); ``dev`` = every validation reply,
clean only (what the sanitizer costs on clean text).

Measures per (perturbation, arm), over rows where the perturbation changed the text:
- ``same_words``: the spoken words equal those of the clean reply's output under the same system, unsanitized (punctuation
  and spacing ignored). The criterion's measure.
- ``fact_lost``: facts read right (Appendix B text verdict) on the clean output and not on the perturbed one.
- ``value_lost``: of those, the ones whose value is gone too (``fact_said``: an amount / ID / number changed, not just
  its wording); ``value_lost`` on MONEY / ID / PHONE / CARDINAL / DATETIME is the "0 amount or ID values change" rule.
- ``residue``: outputs that still carry a format character the TTS would get (``* # • `` `` emoji, zero-width, NBSP).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
from pathlib import Path

from shared.paths import EVAL_DATA
from shared.rng import rng_for

from .perturb import PERTURBATIONS

ARMS = ("raw", "san")
VALUE_CLASSES = {"MONEY", "ID", "PHONE", "CARDINAL", "DATETIME", "MEASURE", "DECIMAL", "PERCENT", "FRACTION", "RANGE",
                 "ORDINAL", "EMAIL", "URL"}
_RESIDUE = re.compile("[*#•`\u200b‌‍⁠﻿ \U0001F000-\U0001FAFF☀-➿️]")


def load_rows(which):
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh:
        clean = [json.loads(l) for l in _fh if l.strip()]
    val = [r for r in clean if r["split"] == "validation"]
    if which == "dev":
        return val
    if which in ("devr_hold", "devr_tune"):                         # dev-R: Gemma-written hard replies (hold: T4; tune: the 29 Nov check)
        return [json.loads(l) for l in open(EVAL_DATA / "devr" / "final.jsonl", encoding="utf-8")
                if l.strip() and json.loads(l)["split"] == which.split("_")[1]]
    with open(EVAL_DATA / "handwritten" / "final.jsonl", encoding="utf-8") as _fh:
        hw = [json.loads(l) for l in _fh if l.strip()]
    take = []
    lo, hi = {"fuzz": (0, 150), "holdout": (150, 300), "holdout2": (300, 450), "holdout3": (450, 600)}[which]   # disjoint samples
    for pair in ("hi-en", "ta-en"):
        pool = sorted((r for r in val if r["pair"] == pair), key=lambda r: r["id"])
        rng_for("input_robustness", "fuzz_sample", pair).shuffle(pool)
        take += sorted(pool[lo:hi], key=lambda r: r["id"])
    return hw + take if which == "fuzz" else take


def make_items(rows, perts, arms=ARMS, sanitizer=None):
    from frontend.common.sanitize import sanitize
    sanitizer = sanitizer or sanitize
    items = []
    for r in rows:
        for p in ["clean", *perts]:
            text = r["text"] if p == "clean" else PERTURBATIONS[p](r["text"], r, rng_for("input_robustness", p, r["id"]))
            if p != "clean" and text == r["text"]:
                continue                                            # not applicable to this reply
            for arm in arms:
                t = sanitizer(text) if arm == "san" else text
                items.append({"id": f"{r['id']}~{p}~{arm}", "base": r["id"], "pert": p, "arm": arm, "pair": r["pair"],
                                  "slice": r.get("slice", "handwritten"), "split": r.get("split", "handwritten"), "text": t,
                                  "words": t.split(), "gold_labels": [], "facts": r["facts"], "others": r["others"],
                                  "names": r["names"], "oracle": r["normalised"], "flags": []})
    return items


def naive_sanitize(text):
    """the "simple alternative" a sanitizer is compared with: NFKC, every markdown / list mark and emoji removed, spaces
    collapsed (no rule for codes, digits in other scripts, case, glued punctuation)"""
    t = unicodedata.normalize("NFKC", text or "")
    t = re.sub(r"[*_#`~>|•▪●◦‣⁃\u200b\u2060\ufeff\ufe0f]", " ", t)
    t = re.sub("[\U0001F000-\U0001FAFF\u2600-\u27bf\u2b00-\u2bff]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def ablation_items(rows, perts):
    """every reply x perturbation under: raw, the full sanitizer (san), the sanitizer without one rule (san-<rule>),
    the naive alternative (naive)"""
    from frontend.common.sanitize import RULES, sanitize
    arms = {"raw": lambda t: t, "san": sanitize, "naive": naive_sanitize}
    arms.update({f"san-{r}": (lambda rule: lambda t: sanitize(t, skip={rule}))(r) for r in RULES})  # noqa: PLC3002 - closure factory binds the loop variable
    items = []
    for name, fn in arms.items():
        for it in make_items(rows, perts, arms=("raw",), sanitizer=None):
            t = fn(it["text"])
            items.append(dict(it, id=f"{it['base']}~{it['pert']}~{name}", arm=name, text=t, words=t.split()))
    return items


def build(a):
    if a.set.startswith("ablation:"):                              # ablation:<set>
        rows = load_rows(a.set.split(":", 1)[1])
        items = ablation_items(rows, list(PERTURBATIONS))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        uniq, mapping = {}, {}                                      # one model run per distinct (reply, text)
        for it in items:
            key = (it["base"], it["text"])
            if key not in uniq:
                uniq[key] = dict(it, id=f"u{len(uniq)}")
            mapping[it["id"]] = uniq[key]["id"]
        with open(out / "items.json", "w", encoding="utf-8") as _fh:
            json.dump({"set": a.set, "n": len(uniq), "items": list(uniq.values())}, _fh,
                      ensure_ascii=False)
        with open(out / "full.json", "w", encoding="utf-8") as _fh:
            json.dump({"items": items, "map": mapping}, _fh, ensure_ascii=False)
        print(f"{len(items)} items, {len(uniq)} distinct, from {len(rows)} rows -> {out / 'items.json'}")
        return
    rows = load_rows(a.set)
    perts = list(PERTURBATIONS) if a.set in ("fuzz", "holdout", "holdout2", "holdout3", "devr_hold", "devr_tune") else []
    items = make_items(rows, perts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items.json", "w", encoding="utf-8") as _fh:
        json.dump({"set": a.set, "n": len(items), "items": items}, _fh, ensure_ascii=False)
    print(f"{len(items)} items from {len(rows)} rows -> {out / 'items.json'}")


def run_local(a):
    """rules-only labels + the regex renderer with identity transliteration (CPU; no model weights)"""
    from frontend.common.reading.pipeline import render
    from frontend.common.reading.rule_labels import rule_labels
    d = Path(a.dir)
    with open(d / "items.json", encoding="utf-8") as _fh:
        its = json.load(_fh)["items"]
    out, errors = {}, 0
    for it in its:
        try:
            out[it["id"]] = render(it["text"], rule_labels(it["words"], it["pair"]), it["pair"]) if it["text"].strip() else ""
        except Exception as e:                                      # counted; the raw text is what would go on  # noqa: BLE001 - broad catch kept as in the run
            errors += 1
            out[it["id"]] = it["text"]
            print("ERROR", it["id"], type(e).__name__, e)
    with open(d / "outputs_rules_identity.json", "w", encoding="utf-8") as _fh:
        json.dump({"outputs": out, "errors": errors, "system": "rules_identity"}, _fh,
                  ensure_ascii=False)
    print(f"{len(out)} outputs, {errors} errors")


# ------------------------------------------------------------------------------------------------------------ scoring
def words_of(s):
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"[^\w\s]", " ", s)
    return s.lower().split()


def score_items(its, outputs):
    """-> per-item records: spoken words, fact verdicts (text, Appendix B list) and values, residue"""
    from eval.runner.score import Judge
    J = Judge()
    recs = []
    for it in its:
        o = outputs.get(it["id"])
        if o is None:
            continue
        facts = []
        for f in it["facts"]:
            acc, bad = J.strict(f, o)
            facts.append({"cls": f["cls"], "ok": acc and not bad, "value": J.value(f, o)})
        recs.append({"id": it["id"], "base": it["base"], "pert": it["pert"], "arm": it["arm"], "pair": it["pair"], "words": words_of(o),
                         "facts": facts, "residue": bool(_RESIDUE.search(o)), "empty": not o.strip()})
    return recs


def compare(ref, r):
    """r against a reference record of the same reply: same words, facts lost / gained, values lost"""
    c = collections.Counter(n=1, same_words=r["words"] == ref["words"], residue=r["residue"], empty=r["empty"])
    for f0, f in zip(ref["facts"], r["facts"]):
        c["facts"] += 1
        if f0["ok"] and not f["ok"]:
            c["fact_lost"] += 1
            if f0["value"] and f["value"] is False and f["cls"] in VALUE_CLASSES:
                c["value_lost"] += 1
        if not f0["ok"] and f["ok"]:
            c["fact_gained"] += 1
    return c


def tables(recs):
    """(perturbation, arm) -> counts. A perturbed row is compared with the SAME arm's clean output (invariance: does the
    format change still matter?) and, as ``orig_*``, with the clean reply's unsanitized output (the doc's criterion).
    The row (clean, san) compares the sanitized clean reply with the unsanitized one: what the sanitizer costs or fixes."""
    by = {(r["base"], r["pert"], r["arm"]): r for r in recs}
    agg = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    for r in recs:
        if r["pert"] == "clean" and r["arm"] == "raw":
            continue
        ref = by.get((r["base"], "clean", r["arm"] if r["pert"] != "clean" else "raw"))
        orig = by.get((r["base"], "clean", "raw"))
        if ref is None or orig is None:
            continue
        c = compare(ref, r)
        c["orig_same_words"] = r["words"] == orig["words"]
        o = compare(orig, r)
        c["orig_value_lost"], c["orig_fact_lost"] = o["value_lost"], o["fact_lost"]
        agg[(r["pert"], r["arm"])].update(c)
        if c["value_lost"] and len(examples[(r["pert"], r["arm"])]) < 5:
            examples[(r["pert"], r["arm"])].append(r["id"])
    return agg, examples


def report(agg, title=""):
    order = ["clean", *PERTURBATIONS]
    perts = sorted({p for p, _ in agg}, key=lambda p: order.index(p) if p in order else 99)
    pct = lambda c, k="same_words": f"{100 * c[k] / c['n']:.1f}" if c["n"] else "-"
    lines = [f"### {title}", "",
             ("Perturbed rows against the same arm's clean output (invariance); `orig`: against the clean reply's unsanitized output. "
             "Row `clean`: the sanitized clean reply against the unsanitized one."), "",
             "| perturbation | n | same words raw | same words san | san = orig | facts lost raw | san | gained san | values lost raw | san | residue raw | san |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = {arm: collections.Counter() for arm in ARMS}
    for p in perts:
        R, S = agg.get((p, "raw"), collections.Counter()), agg.get((p, "san"), collections.Counter())
        n = S["n"] or R["n"]
        lines.append(f"| {p} | {n} | {pct(R)} | {pct(S)} | {pct(S, 'orig_same_words')} | {R['fact_lost']} | {S['fact_lost']} | "
                     f"{S['fact_gained']} | {R['value_lost']} | {S['value_lost']} | {R['residue']} | {S['residue']} |")
        if p != "clean":
            for arm, c in (("raw", R), ("san", S)):
                tot[arm].update(c)
    R, S = tot["raw"], tot["san"]
    lines.append(f"| **all perturbed** | {S['n']} | {pct(R)} | {pct(S)} | {pct(S, 'orig_same_words')} | {R['fact_lost']} | {S['fact_lost']} | "
                 f"{S['fact_gained']} | {R['value_lost']} | {S['value_lost']} | {R['residue']} | {S['residue']} |")
    return "\n".join(lines)


def absolute(recs):
    """the Appendix B text fact score per (perturbation, arm): facts read right / facts, and value-class facts"""
    c = collections.defaultdict(collections.Counter)
    for r in recs:
        k = (r["pert"], r["arm"])
        for f in r["facts"]:
            c[k]["facts"] += 1
            c[k]["ok"] += f["ok"]
            if f["cls"] in VALUE_CLASSES:
                c[k]["vfacts"] += 1
                c[k]["vok"] += f["ok"]
        c[k]["replies"] += 1
        c[k]["all_ok"] += all(f["ok"] for f in r["facts"])
    lines = ["| perturbation | arm | replies | facts | text fact score | value-class score | replies all facts right |", "|---|---|---|---|---|---|---|"]
    order = ["clean", *PERTURBATIONS]
    for (p, arm), x in sorted(c.items(), key=lambda kv: (order.index(kv[0][0]) if kv[0][0] in order else 99, kv[0][0], kv[0][1])):
        lines.append(f"| {p} | {arm} | {x['replies']} | {x['facts']} | {100 * x['ok'] / max(x['facts'], 1):.2f} | "
                     f"{100 * x['vok'] / max(x['vfacts'], 1):.2f} | {100 * x['all_ok'] / max(x['replies'], 1):.1f} |")
    return "\n".join(lines)


CASE_SPACE = ("allcaps", "caps_run", "no_space_punct")


def ablation_report(recs):
    """one row per arm (raw, san, san-<rule>, naive): same words / facts / values against the arm's own clean output,
    pooled and for the 17 non-case perturbations; the text fact score over every perturbed row and over clean rows"""
    by = {(r["base"], r["pert"], r["arm"]): r for r in recs}
    arms = sorted({r["arm"] for r in recs}, key=lambda a: (a != "raw", a != "san", a != "naive", a))
    lines = [("| arm | same words (all) | same words (17) | facts lost (17) | values lost (17) | values lost (case/space) | "
             "fact score perturbed | fact score clean |"), "|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        A, B, C = collections.Counter(), collections.Counter(), collections.Counter()
        ok = tot = cok = ctot = 0
        for r in recs:
            if r["arm"] != arm:
                continue
            if r["pert"] == "clean":
                cok += sum(f["ok"] for f in r["facts"]); ctot += len(r["facts"])
                continue
            ok += sum(f["ok"] for f in r["facts"]); tot += len(r["facts"])
            ref = by.get((r["base"], "clean", arm))
            if ref is None:
                continue
            c = compare(ref, r)
            A.update(c)
            (C if r["pert"] in CASE_SPACE else B).update(c)
        pct = lambda c: f"{100 * c['same_words'] / c['n']:.1f}" if c["n"] else "-"
        lines.append(f"| {arm} | {pct(A)} | {pct(B)} | {B['fact_lost']} | {B['value_lost']} | {C['value_lost']} | "
                     f"{100 * ok / max(tot, 1):.2f} | {100 * cok / max(ctot, 1):.2f} |")
    return "\n".join(lines)


def score(a):
    d = Path(a.dir)
    with open(d / "items.json", encoding="utf-8") as _fh:
        its = json.load(_fh)["items"]
    with open(d / f"outputs_{a.system}.json", encoding="utf-8") as _fh:
        outputs = json.load(_fh)["outputs"]
    if (d / "full.json").exists():                                  # an ablation set: expand the distinct texts back
        with open(d / "full.json", encoding="utf-8") as _fh:
            full = json.load(_fh)
        its, outputs = full["items"], {k: outputs[u] for k, u in full["map"].items() if u in outputs}
    recs = score_items(its, outputs)
    with open(d / f"records_{a.system}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs)
    agg, ex = tables(recs)
    md = report(agg, f"{a.system} ({d.name})") + "\n\n" + absolute(recs)
    if {r["arm"] for r in recs} - set(ARMS):
        md = ablation_report(recs)
    (d / f"report_{a.system}.md").write_text(md + "\n\nexamples of values lost:\n" + json.dumps({"|".join(k): v for k, v in ex.items()}, indent=1, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    print(md)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--set", default="fuzz", help="fuzz | holdout | holdout2 | holdout3 | devr_hold | dev | ablation:<set>"); b.add_argument("--out", required=True)
    l = sub.add_parser("local"); l.add_argument("--dir", required=True)
    s = sub.add_parser("score"); s.add_argument("--dir", required=True); s.add_argument("--system", required=True)
    a = p.parse_args()
    {"build": build, "local": run_local, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
