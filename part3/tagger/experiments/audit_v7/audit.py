"""Score stored tagger labels against the v7 gold and break the errors down (README here).

    python -m tagger.experiments.audit_v7.audit OUT_DIR NAME=PRED_DIR:GOLD_SET [NAME=PRED_DIR:GOLD_SET ...]
        PRED_DIR holds items.json + labels_tagger.json (a bench run); GOLD_SET in val / devr / hw (eval/data/labels_v7/)

Writes OUT_DIR/summary.md and OUT_DIR/errors.jsonl (one row per wrong span, with its context).
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

from shared.paths import ROOT

GOLD = ROOT / "eval/data/labels_v7"
TAMIL = re.compile(r"[஀-௿]")
DEVA = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")


def script_of(words, pair):
    nat = TAMIL if pair == "ta-en" else DEVA
    n = sum(bool(nat.search(w)) for w in words)
    l = sum(bool(LATIN.search(w)) and not nat.search(w) for w in words)
    tot = max(1, n + l)
    if n / tot >= 0.8: return "native"
    if l / tot >= 0.9: return "roman"
    return "mixed"


def pred_spans(labels):
    """v16 labels ('B-MONEY.hi', 'HI') -> [(i, j, leaf, lang)], plain lang per token"""
    out, plain = [], []
    for k, lab in enumerate(labels):
        if "-" not in lab:
            plain.append(lab.lower()); continue
        plain.append(None)
        bio, rest = lab.split("-", 1)
        leaf, _, lang = rest.partition(".")
        if bio == "B" or not out or out[-1][1] != k or out[-1][2] != leaf or out[-1][3] != lang:
            out.append([k, k + 1, leaf, lang])
        else:
            out[-1][1] = k + 1
    return [tuple(s) for s in out], plain


def gold_spans(row):
    langs = row["langs"]
    return [(s["i"], s["j"], s["leaf"], langs[s["i"]], (s.get("s") or "").partition(".")[2] or "default")
            for s in sorted(row["spans"], key=lambda s: s["i"])]


def classify(g, preds):
    """error type of a gold span against the predicted spans"""
    i, j, leaf = g[:3]
    ov = [p for p in preds if p[0] < j and i < p[1]]
    if not ov: return "missed", None
    same = [p for p in ov if (p[0], p[1]) == (i, j)]
    if same:
        p = same[0]
        return ("ok" if p[2] == leaf else "leaf"), p
    if len(ov) > 1: return ("split" if all(p[2] == leaf for p in ov) else "split+leaf"), ov[0]
    p = ov[0]
    if p[0] <= i and p[1] >= j: return ("too_long" if p[2] == leaf else "too_long+leaf"), p
    if p[0] >= i and p[1] <= j: return ("too_short" if p[2] == leaf else "too_short+leaf"), p
    return ("shifted" if p[2] == leaf else "shifted+leaf"), p


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 100 * p, 100 * r, (200 * p * r / (p + r) if p + r else 0.0)


def main(out_dir, specs):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    md, errs = [], []
    for spec in specs:
        name, rest = spec.split("=", 1)
        pdir, gset = rest.rsplit(":", 1)
        with open(Path(pdir) / "items.json", encoding="utf-8") as _fh2:
            items = {it["id"]: it for it in json.load(_fh2)["items"]}
        with open(Path(pdir) / "labels_tagger.json", encoding="utf-8") as _fh1:
            lab = json.load(_fh1)
        P, A = lab["labels"], lab.get("attrs") or {}
        with open(GOLD / f"{gset}.jsonl", encoding="utf-8") as _fh:
            gold = {r["id"]: r for r in map(json.loads, _fh) if r["id"] in P}
        C = collections.defaultdict(collections.Counter)          # key -> tp / fp / fn
        etype = collections.defaultdict(collections.Counter)      # (pair, leaf) -> error type
        conf = collections.Counter()                              # (pair, gold leaf, pred leaf) on same bounds
        lang = collections.defaultdict(collections.Counter)       # pair -> span lang ok/bad, plain ok/bad
        val = collections.Counter()
        skipped = 0
        for rid, g in gold.items():
            it, labels = items[rid], P[rid]
            words = it["words"]
            if len(labels) != len(g["langs"]):
                skipped += 1; continue
            pair = g["pair"]; sc = script_of(words, pair)
            ps, plain = pred_spans(labels)
            gs = gold_spans(g)
            pset = {(p[0], p[1], p[2]) for p in ps}
            gset_ = {(s[0], s[1], s[2]) for s in gs}
            for key in (("all", pair), ("script", pair, sc), ("src", pair, it.get("source", "?").split(":")[0])):
                C[key]["tp"] += len(pset & gset_); C[key]["fp"] += len(pset - gset_); C[key]["fn"] += len(gset_ - pset)
            for leaf in {s[2] for s in gs} | {p[2] for p in ps}:
                gl = {s for s in gset_ if s[2] == leaf}; pl = {p for p in pset if p[2] == leaf}
                C[("leaf", pair, leaf)]["tp"] += len(gl & pl); C[("leaf", pair, leaf)]["fp"] += len(pl - gl)
                C[("leaf", pair, leaf)]["fn"] += len(gl - pl)
            for s in gs:
                t, p = classify(s, ps)
                etype[(pair, s[2])][t] += 1
                if t == "leaf": conf[(pair, s[2], p[2])] += 1
                if t == "ok":
                    lang[pair]["span_lang_ok" if p[3] == s[3] else "span_lang_bad"] += 1
                    if s[4] != "default" or (A.get(rid) or [None] * 999)[s[0]]:
                        pv = (A.get(rid) or [None] * 999)[s[0]] or "default"
                        val[(s[2], s[4], pv)] += 1
                if t != "ok" or p[3] != s[3]:
                    errs.append({"set": name, "id": rid, "pair": pair, "script": sc, "type": t if t != "ok" else "lang",
                                     "gold": [s[0], s[1], s[2], s[3]], "pred": list(p) if p else None,
                                     "span": " ".join(words[s[0]:s[1]]),
                                     "ctx": " ".join(words[max(0, s[0] - 5):s[1] + 5])})
            for p in ps:                                          # spurious: no gold span overlaps
                if not any(s[0] < p[1] and p[0] < s[1] for s in gs):
                    etype[(pair, p[2])]["spurious"] += 1
                    errs.append({"set": name, "id": rid, "pair": pair, "script": sc, "type": "spurious", "gold": None, "pred": list(p),
                                     "span": " ".join(words[p[0]:p[1]]), "ctx": " ".join(words[max(0, p[0] - 5):p[1] + 5])})
            for k, pl in enumerate(plain):
                if pl is not None and k < len(g["langs"]) and g["tags"][k] == "PLAIN":
                    lang[pair]["plain_ok" if pl == g["langs"][k] else "plain_bad"] += 1
        md.append(f"## {name} ({len(gold)} rows, {skipped} skipped: length mismatch)\n")
        md.append("| slice | n gold | P | R | F1 |\n|---|---|---|---|---|")
        for key in sorted(k for k in C if k[0] in ("all", "script")):
            c = C[key]; p, r, f = prf(c["tp"], c["fp"], c["fn"])
            md.append(f"| {' / '.join(key)} | {c['tp'] + c['fn']} | {p:.1f} | {r:.1f} | {f:.1f} |")
        md.append("\n| source | n gold | P | R | F1 |\n|---|---|---|---|---|")
        for key in sorted((k for k in C if k[0] == "src"), key=lambda k: -(C[k]["tp"] + C[k]["fn"])):
            c = C[key]; p, r, f = prf(c["tp"], c["fp"], c["fn"])
            if c["tp"] + c["fn"] >= 15: md.append(f"| {key[1]} {key[2]} | {c['tp'] + c['fn']} | {p:.1f} | {r:.1f} | {f:.1f} |")
        md.append("\n| leaf | hi-en n | hi-en F1 | ta-en n | ta-en F1 | ta - hi |\n|---|---|---|---|---|---|")
        leaves = sorted({k[2] for k in C if k[0] == "leaf"})
        for leaf in leaves:
            row = []
            fs = {}
            for pair in ("hi-en", "ta-en"):
                c = C[("leaf", pair, leaf)]; fs[pair] = prf(c["tp"], c["fp"], c["fn"])[2]
                row += [str(c["tp"] + c["fn"]), f"{fs[pair]:.1f}"]
            md.append(f"| {leaf} | {' | '.join(row)} | {fs['ta-en'] - fs['hi-en']:+.1f} |")
        md.append("\n| pair | span lang acc | plain lang acc |\n|---|---|---|")
        for pair, c in sorted(lang.items()):
            sl = 100 * c["span_lang_ok"] / max(1, c["span_lang_ok"] + c["span_lang_bad"])
            pl = 100 * c["plain_ok"] / max(1, c["plain_ok"] + c["plain_bad"])
            md.append(f"| {pair} | {sl:.1f} ({c['span_lang_bad']} bad) | {pl:.1f} ({c['plain_bad']} bad) |")
        md.append("\nError types per gold span (pair / leaf: counts)\n")
        for pair in ("hi-en", "ta-en"):
            tot = collections.Counter()
            for (pp, leaf), c in etype.items():
                if pp == pair: tot.update(c)
            md.append(f"- **{pair} all**: " + ", ".join(f"{t} {n}" for t, n in tot.most_common()))
            for (pp, leaf), c in sorted(etype.items()):
                if pp == pair and sum(v for t, v in c.items() if t != "ok") >= 3:
                    md.append(f"  - {leaf}: " + ", ".join(f"{t} {n}" for t, n in c.most_common()))
        md.append("\nLeaf confusions on the same bounds (pair: gold -> pred, n >= 2)\n")
        for (pair, g_, p_), n in conf.most_common():
            if n >= 2: md.append(f"- {pair}: {g_} -> {p_}: {n}")
        md.append("\nValues (gold value -> pred value, spans with right bounds and leaf)\n")
        for (leaf, gv, pv), n in sorted(val.items()):
            md.append(f"- {leaf}: {gv} -> {pv}: {n}")
        md.append("")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    with open(out / "errors.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n" for e in errs)
    print(f"{out / 'summary.md'}: {len(errs)} error rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
