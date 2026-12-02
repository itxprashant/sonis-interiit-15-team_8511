"""Audit high-precision tag rules against the Gemma labels and V2 predictions.
python -m frontend.experiments.rule_audit [--v2-dir DIR] [--samples 15]"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import random
from pathlib import Path

from shared.paths import GEMMA_TRAIN, OUTPUTS

from . import rules as R
from .rules import TARGET

OUT = OUTPUTS / "rule_audit"


def plain(tag: str) -> str:
    """BIO 'B-NAME.hi' / 'EN' -> 'NAME' / 'PLAIN'; plain tags pass through."""
    if tag in ("EN", "HI", "TA", "O"):
        return "PLAIN"
    return tag.split("-", 1)[-1].split(".")[0] if "-" in tag[:2] else tag.split(".")[0]


def ctx(toks, i, w=6):
    return " ".join(toks[max(0, i - w):i]) + " [[" + toks[i] + "]] " + " ".join(toks[i + 1:i + 1 + w])


def audit_gemma(samples: int, RULES):
    rng = random.Random(4)
    fires = collections.Counter(); agree = collections.Counter()
    dis = collections.defaultdict(collections.Counter)          # rule -> gemma tag -> n
    ex = collections.defaultdict(list)                          # (rule, gemma tag) -> reservoir
    seen = collections.Counter()
    tag_total = collections.Counter(); tag_caught = collections.defaultdict(collections.Counter)
    by_src = collections.defaultdict(collections.Counter)       # rule -> source -> disagreements
    with gzip.open(GEMMA_TRAIN, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"].startswith("claude_synth"):
                continue
            toks, tags = r["tokens"], r["tags"]
            for g in tags:
                tag_total[g] += 1
            for name, fn in RULES.items():
                for i in range(len(toks)):
                    p = fn(toks, i)
                    if not p:
                        continue
                    g = tags[i]
                    fires[name] += 1
                    if g == p:
                        agree[name] += 1; tag_caught[TARGET[name]][name] += 1
                        continue
                    dis[name][g] += 1; by_src[name][r["source"]] += 1
                    k = (name, g); seen[k] += 1
                    item = f"{r['source']} | {ctx(toks, i)}"
                    if len(ex[k]) < samples:
                        ex[k].append(item)
                    elif rng.random() < samples / seen[k]:
                        ex[k][rng.randrange(samples)] = item
    return fires, agree, dis, ex, tag_total, tag_caught, by_src


def audit_v2(v2_dir: Path, samples: int, RULES):
    """Rule vs Gemma gold vs V2 prediction on the held-out sets."""
    res = {}
    for f in sorted(v2_dir.glob("*_preds_*.jsonl")):
        c = collections.defaultdict(collections.Counter); exs = collections.defaultdict(list)
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            toks = r["tokens"]
            gold = [plain(x) for x in r["gold"]]; pred = [plain(x) for x in r["pred"]]
            for name, fn in RULES.items():
                for i in range(len(toks)):
                    p = fn(toks, i)
                    if not p:
                        continue
                    g, v = gold[i], pred[i]
                    if g == v == p: k = "all agree"
                    elif v == g != p: k = "BREAK (rule wrong vs gold, V2 right)"
                    elif p == g != v: k = "FIX (V2 wrong, rule right)"
                    elif p == v != g: k = "rule+V2 agree, gold differs"
                    else: k = "all differ"
                    c[name][k] += 1
                    if k != "all agree" and len(exs[(name, k)]) < samples:
                        exs[(name, k)].append(f"gold {g} · V2 {v} · rule {p} | {ctx(toks, i)}")
        res[f.name.split("_preds")[0]] = (c, exs)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", type=Path, default=None, help="folder with *_preds_V2_*.jsonl")
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--rules", choices=["v1", "v2"], default="v2")
    a = ap.parse_args()
    RULES = R.RULES if a.rules == "v1" else R.RULES_V2
    global OUT
    OUT = OUT / a.rules
    OUT.mkdir(parents=True, exist_ok=True)
    fires, agree, dis, ex, tag_total, tag_caught, by_src = audit_gemma(a.samples, RULES)
    L = ["# Rule audit vs Gemma labels (real rows, all splits, no claude_synth)", "",
         "P = share of rule fires where Gemma has the same tag. Caught = share of ALL Gemma tokens of that tag the rule fires on (and agrees).", "",
         "| rule | target | fires | agree | P % | disagreements by Gemma tag | caught % of Gemma's tag |", "|---|---|---|---|---|---|---|"]
    stats = {}
    for name in RULES:
        n, ok = fires[name], agree[name]
        t = TARGET[name]
        P = 100 * ok / n if n else 0
        cov = 100 * tag_caught[t][name] / tag_total[t] if tag_total[t] else 0
        top = ", ".join(f"{g} {v}" for g, v in dis[name].most_common(4))
        L.append(f"| {name} | {t} | {n} | {ok} | {P:.1f} | {top} | {cov:.1f} |")
        stats[name] = {"fires": n, "agree": ok, "P": P, "dis": dict(dis[name]), "src": dict(by_src[name]), "caught": cov}
    L += ["", "## Disagreement samples ([[token]] = rule fired here; text = Gemma's tag)"]
    for name in RULES:
        for g, _ in dis[name].most_common():
            L.append(f"\n### {name}: rule {TARGET[name]} vs Gemma {g} ({dis[name][g]})")
            L += [f"- {e}" for e in ex[(name, g)]]
    (OUT / "gemma_audit.md").write_text("\n".join(L), encoding="utf-8")
    (OUT / "gemma_audit.json").write_text(json.dumps(stats, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    print("\n".join(L[:len(RULES) + 6]))
    if a.v2_dir:
        res = audit_v2(a.v2_dir, a.samples, RULES)
        V = ["# Rule vs Gemma gold vs V2 on held-out sets", ""]
        keys = ["all agree", "FIX (V2 wrong, rule right)", "BREAK (rule wrong vs gold, V2 right)", "rule+V2 agree, gold differs", "all differ"]
        for split, (c, exs) in res.items():
            V += [f"## {split}", "", "| rule | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
            for name in RULES:
                if sum(c[name].values()):
                    V.append(f"| {name} | " + " | ".join(str(c[name][k]) for k in keys) + " |")
            V.append("")
            for (name, k), items in exs.items():
                V.append(f"**{split} · {name} · {k}**")
                V += [f"- {e}" for e in items]
            V.append("")
        (OUT / "v2_audit.md").write_text("\n".join(V), encoding="utf-8")
        print("\n".join(l for l in V if l.startswith(("|", "##"))))


if __name__ == "__main__":
    main()
