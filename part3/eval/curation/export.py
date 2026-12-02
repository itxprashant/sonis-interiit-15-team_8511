"""What a finished set looks like on disk, shared by the Gemma build (run.py export) and the cleaner (clean.py):
stats.md (counts, diversity, classes, flags), review.csv (the human queue) and the mid-term files in the PS layout."""
import collections
import csv

from eval.generator.const import SEED
from shared import jsonl
from shared.rng import rng_for


def stats(final, out):
    splits = sorted({r["split"] for r in final}, key=lambda s: ["midterm", "dev", "validation", "test"].index(s) if s in ("midterm", "dev", "validation", "test") else 9)
    SLICES = [s for s in ("real", "legacy", "grid", "trap", "abbr", "balance", "midterm_eval", "contrast", "dense", "core") if any(r["slice"] == s for r in final)]
    lines = ["# eval set stats", "", "| slice | pair | " + " | ".join(splits) + " | failed | flagged |", "|---|---|" + "---|" * (len(splits) + 2)]
    c = collections.Counter((r["slice"], r["pair"], r["split"]) for r in final)
    for sl in SLICES:
        for pair in ("hi-en", "ta-en"):
            rs = [r for r in final if r["slice"] == sl and r["pair"] == pair]
            lines.append(f"| {sl} | {pair} | " + " | ".join(str(c[(sl, pair, s)]) for s in splits) + " | "
                         f"{sum(r['status'] != 'ok' for r in rs)} | {sum(bool(r['flags']) for r in rs)} |")
    lines += ["", "## diversity (distinct word trigrams / all trigrams; top openers)", ""]
    for sl in SLICES:
        for pair in ("hi-en", "ta-en"):
            texts = [r["text"].lower().split() for r in final if r["slice"] == sl and r["pair"] == pair]
            grams = [tuple(w[i:i + 3]) for w in texts for i in range(len(w) - 2)]
            ops = collections.Counter(" ".join(w[:2]) for w in texts).most_common(3)
            if texts: lines.append(f"- {sl} {pair}: distinct-3 {len(set(grams)) / max(1, len(grams)):.2f}; openers {ops}")
    fc = collections.Counter((r["pair"], f["cls"]) for r in final for f in (r["facts"] or []))
    oc = collections.Counter((r["pair"], o["kind"]) for r in final for o in (r["others"] or []))
    lines += ["", "## facts per class", "", *[f"- {k[0]} {k[1]}: {v}" for k, v in sorted(fc.items())],
              "", "## others per kind", "", *[f"- {k[0]} {k[1]}: {v}" for k, v in sorted(oc.items())],
              "", "## flags", "", *[f"- {k}: {v}" for k, v in collections.Counter(f.split(":")[0] for r in final for f in r["flags"]).most_common()]]
    (out / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8"); print("\n".join(lines[:16]), flush=True)


def review(final, out):
    """human queue: every failed / flagged / midterm row, plus a seeded 20 % of the rest"""
    rng = rng_for("eval_set", "review", seed=SEED)
    pick = [r for r in final if r["status"] != "ok" or r["flags"] or r["split"] == "midterm" or rng.random() < 0.2]
    with open(out / "review.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "slice", "split", "pair", "why", "text", "span", "class", "preferred", "readings",
                                       "forbidden", "dropped", "ok_text(y/n)", "ok_span(y/n)", "readings_wrong", "readings_missing", "comment"])
        for r in pick:
            why = "failed" if r["status"] != "ok" else ("flagged" if r["flags"] else ("midterm" if r["split"] == "midterm" else "sample"))
            spans = (r["facts"] or []) + (r["others"] or [])
            for k, s in enumerate(spans or [{}]):
                w.writerow([r["id"] if k == 0 else "", r["slice"], r["split"], r["pair"], why + (f" {r['flags']}" if r["flags"] and k == 0 else ""),
                            r["text"] if k == 0 else "", s.get("surface", ""), s.get("cls") or s.get("kind", ""), s.get("preferred", ""),
                            " | ".join(s.get("readings", [])), " | ".join(s.get("forbidden", [])),
                            " | ".join(d["reading"] for d in s.get("dropped", [])), "", "", "", "", ""])
    print(f"  wrote review.csv: {len(pick)} rows to check", flush=True)


def midterm(final, out):
    """PS layout for the mid-term candidates: midterm.{pair}.inputs.jsonl = the replies, .answers.jsonl = readings + names"""
    for pair in ("hi-en", "ta-en"):
        rs = [r for r in final if r["split"] == "midterm" and r["pair"] == pair and r["status"] == "ok"]
        jsonl.write(out / f"midterm.{pair}.inputs.jsonl", ({"id": r["id"], "text": r["text"]} for r in rs))
        jsonl.write(out / f"midterm.{pair}.answers.jsonl",
                    ({"id": r["id"], "facts": [{"surface": s["surface"], "cls": s["cls"], "readings": s["readings"]} for s in r["facts"]],
                          "names": r["names"]} for r in rs))
