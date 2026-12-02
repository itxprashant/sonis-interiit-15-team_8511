"""Compare bench runs that differ only in the fallback reader (shipped vs retrieval arms), on the replies the fallback touched.

    python -m fallback_retrieval.compare OUT_A OUT_B [OUT_C ...] [--names shipped,hybrid,fuzzy] [--out DIR]

Each OUT is a bench run folder after ``run spans e2e`` and ``score`` (``rows/`` = REVIEWED=1, ``rows_strict/`` = plain
scorer when present). Writes ``DIR/REPORT.md`` (default: the first run's folder, ``fallback_retrieval/``) and ``diff.tsv``
(every fallback span whose reading differs between two arms, with the bank rows the retrieval arm showed).

Terms: a reply is *touched* when, in any arm, the fallback read at least one of its spans. *Reply score* = the bench's
share of a reply's facts and names said right (``rows/replies.csv``). *Fact right* = ``text_ok`` of a gold fact
(``rows/spans.csv``). Arms share the tagger labels and transliteration (copied from the first run), so every difference
comes from the fallback readings.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from shared.rng import rng_for

SYSTEM = "spans@e2e"


def fallback_spans(run: Path) -> dict:
    """{(reply id, i, j): record} of the spans the fallback read (``llm_reason`` in the render records)."""
    out = {}
    with open(run / f"trace_{SYSTEM}.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            for rec in r.get("rendered") or []:
                if rec.get("llm_reason"):
                    out[(r["id"], rec.get("i"), rec.get("j"))] = dict(rec, pair=r["pair"], input=r["input"])
    return out


def rows(run: Path, sub: str, name: str) -> list[dict]:
    p = run / sub / name
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["system"] == SYSTEM]


def truth(x) -> bool:
    return str(x).strip().lower() in ("true", "1", "1.0")


def ci(diffs: list[float], n_boot: int = 2000) -> tuple[float, float]:
    """95% paired bootstrap interval of the mean difference (seeded, shared.rng)."""
    if not diffs:
        return (0.0, 0.0)
    rng = rng_for("fallback_retrieval", "compare")
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def meta(run: Path) -> dict:
    p = run / f"meta_{SYSTEM}.json"
    return (json.loads(p.read_text(encoding="utf-8")).get("fallback") or {}) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--names", default="")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    names = a.names.split(",") if a.names else [p.name for p in a.runs]
    out = a.out or a.runs[0] / "fallback_retrieval"
    out.mkdir(parents=True, exist_ok=True)
    fb = [fallback_spans(r) for r in a.runs]
    touched = sorted({k[0] for f in fb for k in f})
    T = set(touched)
    L = ["# Fallback retrieval A/B", "",
         f"Runs: {', '.join(f'{n} = `{r}`' for n, r in zip(names, a.runs))}. First arm = the reference.", "",
         "## Fallback activity", "", "| arm | reader | spans sent | spans read | ms per span | warm-up s |", "|---|---|---|---|---|---|"]
    for n, r in zip(names, a.runs):
        m = meta(r)
        L.append(f"| {n} | {m.get('reader')} | {m.get('spans_sent')} | {m.get('spans_read')} | {m.get('ms_per_span')} | {m.get('warmup_s')} |")
    L += ["", f"Replies touched by the fallback in any arm: **{len(touched)}**.", ""]
    for sub, label in (("rows", "REVIEWED=1 (the reported score)"), ("rows_strict", "plain scorer")):
        reps = [{r["id"]: r for r in rows(run, sub, "replies.csv")} for run in a.runs]
        facts = [{(r["id"], r["k"]): r for r in rows(run, sub, "spans.csv") if r["group"] == "fact"} for run in a.runs]
        if not reps[0]:
            continue
        L += [f"## Scores, {label}", "",
              "| arm | pair | replies | reply score, all | reply score, touched | facts right, touched | vs first arm: touched reply score diff [95% CI] | facts fixed / broken |",
              "|---|---|---|---|---|---|---|---|"]
        for pair in ("all", "hi-en", "ta-en"):
            ids = [i for i in reps[0] if pair == "all" or reps[0][i]["pair"] == pair]
            tids = [i for i in ids if i in T]
            for n, rep, fa in zip(names, reps, facts):
                allm = statistics.fmean(float(rep[i]["reply"]) for i in ids if i in rep) if ids else 0
                tm = statistics.fmean(float(rep[i]["reply"]) for i in tids if i in rep) if tids else 0
                fk = [k for k in fa if k[0] in T and (pair == "all" or reps[0][k[0]]["pair"] == pair)]
                fr = sum(truth(fa[k]["text_ok"]) for k in fk)
                if rep is reps[0]:
                    d = "reference"
                    fx = ""
                else:
                    diffs = [float(rep[i]["reply"]) - float(reps[0][i]["reply"]) for i in tids if i in rep]
                    lo, hi = ci(diffs)
                    d = f"{100 * statistics.fmean(diffs):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]" if diffs else "-"
                    fixed = sum(truth(fa[k]["text_ok"]) and not truth(facts[0][k]["text_ok"]) for k in fk if k in facts[0])
                    broke = sum(not truth(fa[k]["text_ok"]) and truth(facts[0][k]["text_ok"]) for k in fk if k in facts[0])
                    fx = f"{fixed} / {broke}"
                L.append(f"| {n} | {pair} | {len(ids)} ({len(tids)} touched) | {100 * allm:.2f} | {100 * tm:.2f} | {fr}/{len(fk)} | {d} | {fx} |")
        L.append("")
    shown = {}
    for run in a.runs[1:]:
        p = run / "retrieval_shown.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):  # noqa: SIM115
                x = json.loads(line)
                shown.setdefault((x["pair"], x["span"]), {})[run.name] = " | ".join(f"{s['written']} = {s['reading']}" for s in x["shown"])
    keys = sorted({k for f in fb for k in f}, key=str)
    n_diff = 0
    with open(out / "diff.tsv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["id", "pair", "span", "tag", "lang"] + [f"reading_{n}" for n in names] + [f"shown_{r.name}" for r in a.runs[1:]])
        for k in keys:
            recs = [f.get(k) for f in fb]
            rd = [(x or {}).get("llm_reading", "") for x in recs]
            if len(set(rd)) == 1:
                continue
            n_diff += 1
            x = next(r for r in recs if r)
            span = x.get("written") or x.get("text") or ""
            sh = shown.get((x["pair"], span), {})
            w.writerow([k[0], x["pair"], span, x.get("leaf"), x.get("lang")] + rd + [sh.get(r.name, "") for r in a.runs[1:]])
    L += [f"Fallback spans whose reading differs between arms: {n_diff} (`diff.tsv`).", ""]
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
