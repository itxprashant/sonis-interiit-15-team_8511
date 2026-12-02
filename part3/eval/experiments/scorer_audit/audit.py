"""Reproduces every number in README.md and writes results.md. See README.md for the question and the criterion.

    python eval/experiments/scorer_audit/audit.py [--base GIT_REF]

Needs `pip install -e ".[eval]"`. About 2 minutes. The renderer runs on gold tags with no models (FAKE=1)."""
import argparse
import collections
import functools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONPATH", str(ROOT))

from eval.scoring import text as new
from eval.scoring.p3 import namespace
from eval.scoring.p3bridge import to_p3, to_range
from shared.paths import EVAL_DATA

OUT = Path(__file__).with_name("results.md")


def load_old(ref):
    src = subprocess.run(["git", "show", f"{ref}:eval/scoring/text.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    mod = type(sys)("old_text"); exec(compile(src, "old_text.py", "exec"), mod.__dict__); return mod  # noqa: S102 - exec of the old scorer source, as audited


def old_rows(ref):
    """the dataset as it was at `ref`: {id: row}; 'before' = old scorer on old gold"""
    src = subprocess.run(["git", "show", f"{ref}:eval/data/clean/final.jsonl"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return {r["id"]: r for r in map(json.loads, src.splitlines())}


def traces(split, work):
    d = Path(work) / split; d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, FAKE="1", SPLIT=split, OUT_DIR=str(d))
    for args in (["items"], ["xlit", "decode"], ["run", "regex", "decode"]):
        subprocess.run([sys.executable, "-m", "eval.runner.bench", *args], cwd=ROOT, env=env, check=True, capture_output=True)
    with open(d / "items.json") as _fh:
        items = json.load(_fh)["items"]
    out = {}
    with open(d / "trace_regex@decode.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            r = json.loads(line)
            if "id" in r: out[r["id"]] = r["output"]
    return items, out


def verdict(mod, span, text, *, loose=False, newstyle=True):
    """the strict verdict of one span: an accepted reading said, no forbidden one said outside an accepted one"""
    if newstyle:
        said = [r for r in span.get("readings", []) if mod.appears_in(r, text, loose)]
        bad = [r for r in span.get("forbidden", []) if r and mod.appears_in(r, text, loose) and not any(mod.contained(r, a, loose) for a in said)]
    else:
        said = [r for r in span.get("readings", []) if mod.appears_in(r, text)]
        bad = [r for r in span.get("forbidden", []) if r and mod.appears_in(r, text) and not any(r in a for a in said)]
    return bool(said) and not bad


def value_ok(fs, fact, text, digits=False):
    """the value verdict as eval.runner.score.Judge.value gives it; None where it cannot judge"""
    if fact.get("cls") == "EMAIL": return None
    spec = to_range(fact) if fact.get("cls") == "RANGE" else (to_p3(fact) or (None, None))[1]
    if spec is None: return None
    if not digits: text = re.sub(r"[0-9०-९]", " ", text)
    try: return bool(fs(spec, text))
    except Exception: return None  # noqa: BLE001 - broad catch kept as in the run


def pct(x, n): return f"{100 * x / n:.1f}" if n else "-"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="f13a734", help="git ref of the pre-audit scorer")
    ref = ap.parse_args().base
    old = load_old(ref); OLDROWS = old_rows(ref)
    def was(it, kind, k, f):                         # the span as it stood before the audit (same id, same position); new rows have none
        try: return OLDROWS[it["id"]][kind][k]
        except (KeyError, IndexError): return f
    fs = namespace()["fact_said"]
    L = ["# scorer_audit results", "", f"Pre-audit scorer: `{ref}`. Renderer: regex frontend, gold tags, FAKE=1 (no models). All numbers are % of facts unless said.", ""]
    work = tempfile.mkdtemp(prefix="scorer_audit_")
    data = {sp: traces(sp, work) for sp in ("test", "validation")}

    # ---------------------------------------------------------------------------------------------- 1. headline, three scorers
    L += ["## 1. Fact accuracy of regex@decode under each scorer", "",
          "`before` = the scorer AND the gold as they were at `BASE` (the review's 82.2 %, give or take 2 rows). `old scorer, new gold` = what the gold edits alone (source words kept in ranges, UPI handles spelled, thin lists patched) are worth. `new scorer (headline)` = spelling folds only (`text.CONVENTIONS = False`, RANGE strict) on the new gold.",
          "`+conventions` = also UPI-handle spellings, `a m` = `am`, and RANGE connectors/units/month position (NOT the headline: a judgement, switch `text.CONVENTIONS`).",
          "`value` = the numbers control: the fact's numbers parse back out in order (`fact_said`). An upper bound, not an accuracy (ignores units, currency, symbols, clock-vs-range misreadings; skips EMAIL, foreign currency, year-only dates).", "",
          "| split | pair | n | before | old scorer, new gold | new scorer (headline) | +conventions | value (n judged) |", "|---|---|---|---|---|---|---|---|"]
    per_class = {}
    for sp, (items, out) in data.items():
        for pair in ("all", "hi-en", "ta-en"):
            n = b = a = c = vj = vn = dg = 0
            for it in items:
                if pair != "all" and it["pair"] != pair: continue
                t = out[it["id"]]
                for k_, f in enumerate(it["facts"]):
                    n += 1; loose = f["cls"] == "RANGE"
                    b += verdict(old, was(it, "facts", k_, f), t, newstyle=False)
                    dg += verdict(old, f, t, newstyle=False)
                    new.CONVENTIONS = False; a += verdict(new, f, t)
                    new.CONVENTIONS = True; c += verdict(new, f, t, loose=loose); new.CONVENTIONS = False
                    v = value_ok(fs, f, t)
                    if v is not None: vn += 1; vj += v
                    if pair == "all" and sp == "test":
                        k = per_class.setdefault(f["cls"], [0, 0, 0, 0]); k[0] += 1; k[1] += verdict(old, was(it, "facts", k_, f), t, newstyle=False); k[2] += verdict(new, f, t, loose=loose)
                        k[3] += bool(v)
            L.append(f"| {sp} | {pair} | {n} | {pct(b, n)} | {pct(dg, n)} | {pct(a, n)} | {pct(c, n)} | {pct(vj, vn)} ({vn}) |")
    L += ["", "test, by class (before -> shipped):", "", "| class | n | before | now |", "|---|---|---|---|"]
    L += [f"| {c} | {k[0]} | {pct(k[1], k[0])} | {pct(k[2], k[0])} |" for c, k in sorted(per_class.items())]

    # ---------------------------------------------------------------------------------------------- 2. controls on the strict scorer
    L += ["", "## 2. Controls", "", "### 2a. Nothing right became wrong (facts AND others, headline scorer); `raw` and `oracle` do not move", "",
          "| split | system | n | before | now | right -> wrong |", "|---|---|---|---|---|---|"]
    for sp, (items, out) in data.items():
        for name, get in (("regex", lambda it: out[it["id"]]), ("oracle (gold spoken text)", lambda it: it["oracle"]), ("raw (input unchanged)", lambda it: it["text"])):  # noqa: B023 - closure left as written (frozen study)
            n = b = c = lost = 0
            for it in items:
                for k_, f in enumerate(it["facts"] + it["others"]):
                    kind, kk = ("facts", k_) if k_ < len(it["facts"]) else ("others", k_ - len(it["facts"]))
                    t_old = OLDROWS[it["id"]]["normalised"] if name.startswith("oracle") and it["id"] in OLDROWS else get(it)
                    x = verdict(old, was(it, kind, kk, f), t_old, newstyle=False); y = verdict(new, f, get(it), loose=f.get("cls") == "RANGE")
                    n += 1; b += x; c += y; lost += x and not y
            L.append(f"| {sp} | {name} | {n} | {pct(b, n)} | {pct(c, n)} | {lost} |")

    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh]
    facts = [(r["pair"], f["cls"], f["surface"], f["readings"], f["preferred"], json.dumps(f.get("value"), sort_keys=True), f) for r in rows for f in r["facts"]]
    by = collections.defaultdict(list)
    for x in facts: by[(x[0], x[1])].append(x)
    old.norm = functools.lru_cache(maxsize=None)(old.norm)
    rng = random.Random(4); tr = collections.Counter(); oa = collections.Counter(); na = collections.Counter(); new_only = []
    for (pair, cls), grp in by.items():
        for a in grp:
            for b in rng.sample(grp, min(60, len(grp))):
                if a[5] == b[5] or a[2] == b[2]: continue
                tr[cls] += 1
                o = any(old.appears_in(r, b[4]) for r in a[3]); n_ = any(new.appears_in(r, b[4], cls == "RANGE") for r in a[3])
                oa[cls] += o; na[cls] += n_
                if n_ and not o: new_only.append((pair, cls, a[2], b[2], b[4][:60]))
    L += ["", "### 2b. Wrong-fact control (strict scorer)", "",
          ("Fact A's accepted readings against the spoken text of a *different* fact B of the same class and pair (different value and surface). "
          "An accept is a wrong value passing (or A's words legitimately inside B's: a year inside a date)."), "",
          "| class | trials | accepts before | accepts now |", "|---|---|---|---|"]
    L += [f"| {c} | {tr[c]} | {oa[c]} | {na[c]} |" for c in sorted(tr)]
    L += ["", f"total {sum(tr.values())} trials: before {sum(oa.values())}, now {sum(na.values())}. Accepts that are new ({len(new_only)}):", ""]
    L += [f"- {p} {c}: `{a}` accepted inside the text of `{b}` ({t})" for p, c, a, b, t in new_only]

    vtr = vac = 0; per = collections.Counter(); pert = collections.Counter()
    vfacts = [(x[0], x[1], x[2], to_range(x[6]) if x[1] == "RANGE" else (to_p3(x[6]) or (None, None))[1], x[4], x[5]) for x in facts if x[1] != "EMAIL"]
    vby = collections.defaultdict(list)
    for x in vfacts:
        if x[3]: vby[(x[0], x[1])].append(x)
    for key, grp in vby.items():
        for a in grp:
            for b in rng.sample(grp, min(25, len(grp))):
                if a[5] == b[5]: continue
                vtr += 1; pert[key[1]] += 1
                if fs(a[3], re.sub(r"[0-9०-९]", " ", b[4])): vac += 1; per[key[1]] += 1
    L += ["", "### 2c. Wrong-fact control (value scorer)", "",
          (f"{vtr} trials, {vac} accepts ({pct(vac, vtr)} %). Many are the same value under another surface (`₹5K` vs `5000 rupees`). EMAIL is left out of the value column: "
          "on this control it accepted 3.9 % (it matches the first four letters of the name)."), "", "| class | trials | accepts |", "|---|---|---|"]
    L += [f"| {c} | {pert[c]} | {per[c]} |" for c in sorted(pert)]

    # ---------------------------------------------------------------------------------------------- 3. value scorer on gold text
    L += ["", "### 2d. The gold spoken text must pass the value scorer", "", "| split | facts judged | gold text rejected | share |", "|---|---|---|---|"]
    for sp, (items, _out) in data.items():
        n = bad = 0; ex = []
        for it in items:
            for f in it["facts"]:
                v = value_ok(fs, f, it["oracle"])
                if v is None: continue
                n += 1; bad += not v
                if not v: ex.append((f["cls"], f["surface"]))
        L.append(f"| {sp} | {n} | {bad} | {pct(bad, n)} % |")
        if sp == "test": L.append(""); L.append("test, the ones still rejected: " + "; ".join(f"{c} `{s}`" for c, s in ex)); L.append("")

    # ---------------------------------------------------------------------------------------------- 4. residual
    L += ["## 3. What is left (test, strict, shipped scorer)", "", "| class | misses |", "|---|---|"]
    items, out = data["test"]; miss = collections.defaultdict(list)
    for it in items:
        for f in it["facts"]:
            if not verdict(new, f, out[it["id"]], loose=f["cls"] == "RANGE"):
                v = value_ok(fs, f, out[it["id"]]); miss[f["cls"]].append((f["surface"], v))
    L += [f"| {c} | {len(v)} (value says right: {sum(1 for _, x in v if x is True)}, wrong: {sum(1 for _, x in v if x is False)}, not judged: {sum(1 for _, x in v if x is None)}) |" for c, v in sorted(miss.items())]
    L += ["", f"total {sum(len(v) for v in miss.values())} of {sum(len(i['facts']) for i in items)}. Hand classification of these is in README.md."]

    # ---------------------------------------------------------------------------------------------- 5. dataset
    L += ["", "## 4. The dataset (`eval/data/clean/final.jsonl`)", ""]
    from eval.scoring.text import BANNED_IN_SPOKEN, NEEDS_SPAN, norm
    with open(EVAL_DATA / "clean" / "splits.json", encoding="utf-8") as _fh:
        sp_pinned = json.load(_fh)
    probs = collections.Counter()
    for r in rows:
        if r["tokens"] != r["text"].split(): probs["tokens != text.split()"] += 1
        if not (len(r["tags"]) == len(r["langs"]) == len(r["tokens"])): probs["tags / langs length"] += 1
        if sp_pinned.get(r["id"]) != r["split"]: probs["split differs from splits.json"] += 1
        if r["errors"]: probs["check_gold errors left"] += 1
        for k in ("facts", "others", "names"):
            for s in r[k]:
                if s["surface"] not in r["text"]: probs[f"{k}: surface not in text"] += 1
                if k == "names": continue
                if not s.get("readings"): probs[f"{k}: no readings"] += 1
                if any(BANNED_IN_SPOKEN.search(x) for x in s["readings"]): probs[f"{k}: banned character in a reading"] += 1
                if len({norm(x) for x in s["readings"]}) != len(s["readings"]): probs[f"{k}: duplicate reading"] += 1
                if any(fb and any(new.fold_words(norm(fb).split()) == new.fold_words(norm(a).split()) for a in s["readings"]) for fb in s.get("forbidden", [])):
                    probs[f"{k}: forbidden == an accepted reading"] += 1
    texts = collections.defaultdict(set)
    for r in rows: texts[norm(r["text"])].add(r["split"])
    L += [f"{len(rows)} rows. Problems found: " + (", ".join(f"{k} = {v}" for k, v in sorted(probs.items())) or "none") + ".",
          f"Identical texts in both splits: {sum(1 for v in texts.values() if len(v) > 1)}.",
          "Facts whose surface needs no verbalisation: " + ", ".join(f"`{f['surface']}`" for r in rows for f in r["facts"]
                                                                  if not NEEDS_SPAN.search(f["surface"]) and not re.search(r"[./@-]", f["surface"])) + ".", "",
          "### Tags: v3e token tags vs the audited spans", "",
          ("The bench's `gold_labels` take the class from the spans where a token is in one, so a gold-tag tagger score is the gold scored against itself "
          "(99.9 %). The independent check is this: does the v3e token-tag run over a span contain the span's audited class?"), "",
          "| group | class | spans | agree |", "|---|---|---|---|"]
    from eval.runner.data import _word_spans
    EQ = {"ID": {"ID", "PHONE"}, "PHONE": {"ID", "PHONE"}}; ag = collections.Counter()
    for r in rows:
        ws = _word_spans(r["text"], r["tokens"])
        for kind, key in (("facts", "cls"), ("others", "kind")):
            for s in r[kind]:
                if s.get("kind") == "PLAIN": continue
                at = r["text"].find(s["surface"])
                if at < 0: continue
                tg = {r["tags"][i] for i, (a, b) in enumerate(ws) if a < at + len(s["surface"]) and b > at}
                ag[(kind, s[key], bool(tg & EQ.get(s[key], {s[key]})))] += 1
    for kind in ("facts", "others"):
        for c in sorted({k[1] for k in ag if k[0] == kind}):
            a, b = ag[(kind, c, True)], ag[(kind, c, False)]
            L.append(f"| {kind} | {c} | {a + b} | {pct(a, a + b)} % |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8"); print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
