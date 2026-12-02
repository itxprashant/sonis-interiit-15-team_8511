"""Rescore the current taggers on the validation rows against the old 14-tag gold and the new v7 gold. See README.md."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from eval.runner.data import gold_labels
from frontend.common.labels import span_runs
from shared.paths import EVAL_DATA
from shared.tags_v7 import TO14

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_PRED = {"m_ind": "outputs/v5_renderer/bench/mind_val/labels_tagger.json",
                "L_final": "outputs/v5_renderer/bench/lfinal_regex/labels_tagger.json"}


def label_spans(labels, m14):
    """V2 labels -> [(i, j, class, lang of the first token)]"""
    out = []
    for i, j, t in span_runs(labels):
        out.append((i, j, TO14.get(t, t) if m14 else t, labels[i].split(".")[-1]))
    return out


def old_gold(split="validation"):
    with open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8") as _fh:
        rows = [json.loads(l) for l in _fh if l.strip()]
    return {r["id"]: (r["tokens"], gold_labels(r)) for r in rows if r["split"] == split}


def new_gold(path, m14):
    out = {}
    with open(path, encoding="utf-8") as _fh:
        for l in _fh:
            if not l.strip(): continue
            r = json.loads(l)
            out[r["id"]] = (r["tokens"], [(s["i"], s["j"], TO14.get(s["leaf"], s["leaf"]) if m14 else s["leaf"], r["langs"][s["i"]]) for s in r["spans"]])
    return out


def score(gold, pred):
    """gold {id: [(i,j,c,lang)]}, pred same -> per-class counts, lang accuracy, and the gold spans lost with their reason"""
    tp, ng, npred = (collections.Counter() for _ in range(3))
    lang = collections.Counter(); lost = []
    for rid, G in gold.items():
        P = pred[rid]
        pe = {(i, j): (c, lg) for i, j, c, lg in P}
        for _i, _j, c, _lg in P: npred[c] += 1
        for i, j, c, lg in G:
            ng[c] += 1
            if (i, j) in pe and pe[(i, j)][0] == c:
                tp[c] += 1; lang["n"] += 1; lang["ok"] += pe[(i, j)][1] == lg
                continue
            ov = [p for p in P if p[0] < j and p[1] > i]
            if not ov: kind, got = "missed (no predicted span)", "O"
            elif (i, j) in pe: kind, got = "leaf", pe[(i, j)][0]
            else:
                same = [p for p in ov if p[2] == c]
                if same: kind, got = "edges", c + (" (split)" if len(same) > 1 else " (merge/shift)")
                else: kind, got = "leaf+edges", ov[0][2]
            lost.append({"id": rid, "i": i, "j": j, "gold": c, "kind": kind, "got": got})
    return tp, ng, npred, lang, lost


def f1(tp, g, p):
    pr, rc = tp / p if p else 0.0, tp / g if g else 0.0
    return 100 * pr, 100 * rc, 100 * (2 * pr * rc / (pr + rc) if pr + rc else 0.0)


def table(res, classes):
    tp, ng, npred, _lang, _lost = res
    rows = []
    for c in classes + ["MICRO"]:
        a, b, p = (sum(tp.values()), sum(ng.values()), sum(npred.values())) if c == "MICRO" else (tp[c], ng[c], npred[c])
        rows.append((c, b, p, a, *f1(a, b, p)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", nargs="*", default=[f"{k}={v}" for k, v in DEFAULT_PRED.items()], help="NAME=path/to/labels_tagger.json (relative to the repo root)")
    ap.add_argument("--gold-v7", default=str(EVAL_DATA / "labels_v7" / "val.jsonl"))
    ap.add_argument("--out", default=str(HERE / "rescore.md"))
    ap.add_argument("--json", default="", help="also write the numbers here")
    a = ap.parse_args()
    OG, NG14, NG16 = old_gold(), new_gold(a.gold_v7, True), new_gold(a.gold_v7, False)
    ids = sorted(OG)
    assert set(ids) == set(NG16), "old and new gold cover different rows"
    for i in ids: assert len(OG[i][0]) == len(NG16[i][0]), f"{i}: token counts differ between golds"
    og14 = {i: label_spans(OG[i][1], False) for i in ids}
    md, dump = ["# final_v7 rescore: current taggers vs old and new gold (validation)", ""], {}
    summary = []
    for name, p in (x.split("=", 1) for x in a.pred):
        path = Path(p) if Path(p).is_absolute() else ROOT / p
        L = json.loads(path.read_text(encoding="utf-8"))["labels"]
        miss = [i for i in ids if len(L.get(i) or []) != len(OG[i][0])]
        assert not miss, f"{name}: {len(miss)} rows missing or misaligned"
        P14, P16 = {i: label_spans(L[i], True) for i in ids}, {i: label_spans(L[i], False) for i in ids}
        runs = {"old gold (14 tags)": score(og14, P14), "new gold (v7 -> 14 tags)": score({i: NG14[i][1] for i in ids}, P14),
                "new gold (v7 leaves, 16-leaf output)": score({i: NG16[i][1] for i in ids}, P16)}
        md += [f"## {name}", f"`{p}`, {len(ids)} validation rows. Exact span = same start, end and class.", ""]
        classes = sorted({c for r in runs.values() for c in r[1]} | {c for r in runs.values() for c in r[2]})
        T = {k: {r[0]: r for r in table(v, classes)} for k, v in runs.items()}
        a14, n14, n16 = T["old gold (14 tags)"], T["new gold (v7 -> 14 tags)"], T["new gold (v7 leaves, 16-leaf output)"]
        md += ["### Exact-span F1 per class (14-tag space unless noted)", "",
               "| class | old gold n | old F1 | new gold n | new F1 | dF1 | v16 n | v16 F1 |", "|---|---|---|---|---|---|---|---|"]
        shifts = []
        for c in [x for x in classes if x in a14 or x in n14] + ["MICRO"]:
            o, n, s = a14.get(c), n14.get(c), n16.get(c)
            if o is None and n is None and s is None: continue
            of, nf = (o[6] if o else float("nan")), (n[6] if n else float("nan"))
            md.append(f"| {c} | {o[1] if o else 0} | {of:.1f} | {n[1] if n else 0} | {nf:.1f} | {nf - of:+.1f} | {s[1] if s else 0} | {s[6]:.1f} |" if s else
                      f"| {c} | {o[1] if o else 0} | {of:.1f} | {n[1] if n else 0} | {nf:.1f} | {nf - of:+.1f} | 0 | - |")
            if c != "MICRO": shifts.append((c, nf - of))
        md += ["", "Micro P / R / F1:", ""]
        for k in runs: r = T[k]["MICRO"]; md.append(f"- {k}: gold {r[1]}, predicted {r[2]}, exact {r[3]}; P {r[4]:.1f} R {r[5]:.1f} F1 {r[6]:.1f}")
        md += ["", "Span-lang accuracy on exact matches (language of the first token):", ""]
        for k, r in runs.items(): md.append(f"- {k}: {100 * r[3]['ok'] / max(r[3]['n'], 1):.1f}% of {r[3]['n']}")
        md += ["", "### Gold spans lost at the tagger, by class", "", "| class | old gold lost / n | new gold (14) lost / n | v16 lost / n |", "|---|---|---|---|"]
        lo, ln, l6 = (collections.Counter(x["gold"] for x in runs[k][4]) for k in runs)
        for c in classes:
            md.append(f"| {c} | {lo[c]} / {runs['old gold (14 tags)'][1][c]} | {ln[c]} / {runs['new gold (v7 -> 14 tags)'][1][c]} | {l6[c]} / {runs['new gold (v7 leaves, 16-leaf output)'][1][c]} |")
        tot = [sum(x.values()) for x in (lo, ln, l6)]
        md += [f"| all | {tot[0]} | {tot[1]} | {tot[2]} |", ""]
        # the 15 commonest kinds of new-gold miss (v16 leaves), with an example
        lost = runs["new gold (v7 leaves, 16-leaf output)"][4]
        kinds = collections.Counter((x["gold"], x["kind"], x["got"]) for x in lost)
        ex = {}
        for x in lost: ex.setdefault((x["gold"], x["kind"], x["got"]), x)
        md += ["### 15 commonest kinds of new-gold miss (v16 leaves)", "", "| # | gold leaf | kind | predicted | count | example (id, span) |", "|---|---|---|---|---|---|"]
        for n, (k, cnt) in enumerate(kinds.most_common(15), 1):
            e = ex[k]; toks = " ".join(NG16[e["id"]][0][e["i"]:e["j"]])
            md.append(f"| {n} | {k[0]} | {k[1]} | {k[2]} | {cnt} | `{e['id']}` [{e['i']}:{e['j']}] {toks.replace('|', '/')[:60]} |")
        md.append("")
        big = sorted(shifts, key=lambda x: -abs(x[1]))[:5]
        summary.append((name, a14["MICRO"][6], n14["MICRO"][6], n16["MICRO"][6], big))
        dump[name] = {k: [list(r) for r in table(v, classes)] for k, v in runs.items()}
    s = ["## Summary", ""]
    for name, o, n, n6, big in summary:
        s.append(f"- {name}: micro F1 old gold {o:.1f}, new gold in 14 tags {n:.1f} ({n - o:+.1f}), new gold in v16 leaves {n6:.1f}. Biggest per-class shifts (14-tag): "
                 + ", ".join(f"{c} {d:+.1f}" for c, d in big) + ".")
    s += ["- The models emit v16 leaves (TITLE, SHORT, SCORE); the 14-tag rows map them down with TO14 on both sides.",
          "- Old-gold spans: `span_runs` over the runner's gold labels; new-gold spans: the v7 `spans` field (adjacent same-leaf facts stay two spans).", ""]
    md[2:2] = s
    out = Path(a.out); out.write_text("\n".join(md) + "\n", encoding="utf-8")
    if a.json: Path(a.json).write_text(json.dumps(dump, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    print("\n".join(s)); print("->", out)


if __name__ == "__main__":
    main()
