"""Score the exported listener files: the PS mixed_language_reading measure, Appendix A CI, results.csv rows.

    python -m eval.experiments.mixed_reading_midterm.score [ANSWERS_DIR] [--csv rows.csv]

ANSWERS_DIR defaults to answers/ next to this file. Rules (PS 4.6): a listener passes a clip only if q1, q2 and q3 are all yes.
Reply score = share of its listeners who passed it (only listeners who answered all three count). Measure = mean over replies
with at least one listener for both systems. Paired CI: Appendix A bootstrap, key `mixed_language_reading`, replies sorted by id,
identical draws for both systems, positions 24/974. A listener who exported twice for a pair: the later export wins. Files from
another page version (an older sample) are skipped: their clip codes belong to a different key."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .appendix_a import bootstrap_draws, ci

HERE = Path(__file__).parent
ANSWERS = HERE / "answers"
MEASURE = "mixed_language_reading"


def load_key():
    raw = (HERE / "key.json").read_text(encoding="utf-8")
    return json.loads(raw), hashlib.sha256(raw.encode()).hexdigest()[:8]


def load(answers_dir, key, version):
    """-> (latest export per (pair, listener), votes[(pair, system, item)] = [pass bools], skipped [(file, why)])"""
    by_code = {c["code"]: c for c in key["clips"]}
    latest, skipped = {}, []
    for f in sorted(Path(answers_dir).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("test") != MEASURE: skipped.append((f.name, "not a listener export")); continue
        if d.get("version") != version: skipped.append((f.name, f"page version {d.get('version')}, current {version} (old sample)")); continue
        n = sum(None not in (a["q1"], a["q2"], a["q3"]) for a in d["answers"])
        if not n: skipped.append((f.name, "no complete answers")); continue
        k = (d["pair"], d["listener"].strip().lower())
        if k not in latest or d["exported_at"] > latest[k]["exported_at"]: latest[k] = d
    votes = {}
    for d in latest.values():
        for a in d["answers"]:
            if None in (a["q1"], a["q2"], a["q3"]): continue
            c = by_code[a["code"]]
            votes.setdefault((c["pair"], c["system"], c["item"]), []).append(a["q1"] and a["q2"] and a["q3"])
    return latest, votes, skipped


def compute(answers_dir=ANSWERS):
    """Everything the CSV, the table and the report need, as one JSON-able dict."""
    key, version = load_key()
    latest, votes, skipped = load(answers_dir, key, version)
    by_code = {c["code"]: c for c in key["clips"]}
    pair_of = {c["item"]: c["pair"] for c in key["clips"]}
    res = {"measure": MEASURE, "version": version, "seed": key["seed"], "skipped": [{"file": f, "why": w} for f, w in skipped],
               "listeners": [{"name": d["listener"], "pair": d["pair"], "native": d.get("native", ""), "exported_at": d["exported_at"],
                               "answered": sum(None not in (a["q1"], a["q2"], a["q3"]) for a in d["answers"]),
                               "sped_up": sum(1 for a in d["answers"] if (a.get("rate") or 1) != 1)}
                          for _, d in sorted(latest.items())],
               "pairs": {}}
    for pair in ("hi-en", "ta-en", "all"):
        items = sorted({c["item"] for c in key["clips"] if pair in ("all", c["pair"])
                        and all((c["pair"], s, c["item"]) in votes for s in key["systems"])}, key=lambda i: i.encode())
        if not items: continue
        score = {s: [sum(v) / len(v) for v in (votes[(pair_of[i], s, i)] for i in items)] for s in key["systems"]}
        score["current-baseline"] = [a - b for a, b in zip(score["current"], score["baseline"])]
        draws = bootstrap_draws(key["seed"], MEASURE, len(items))
        per = {}
        for s, x in score.items():
            lo, hi = ci([sum(x[p] for p in d) / len(d) for d in draws])
            per[s] = {"value": sum(x) / len(x), "ci": [lo, hi]}
        q = {}
        for s in key["systems"]:
            ans = [a for d in latest.values() for a in d["answers"] if None not in (a["q1"], a["q2"], a["q3"])
                   and by_code[a["code"]]["system"] == s and by_code[a["code"]]["item"] in items]
            q[s] = {k: sum(a[k] for a in ans) / len(ans) for k in ("q1", "q2", "q3")} | {"n": len(ans)}
        nl = [len(votes[(pair_of[i], "current", i)]) for i in items]
        res["pairs"][pair] = {"n_items": len(items), "listeners_per_reply": [min(nl), max(nl)], "systems": per, "questions": q}
    return res


def rows(res):
    return [f"1,3,{p},{s},{MEASURE},{r['systems'][s]['value']:.4f},{r['n_items']}"
            for p, r in res["pairs"].items() for s in ("baseline", "current")]


def report(res):
    for f in res["skipped"]: print(f"SKIPPED {f['file']}: {f['why']}")
    for l in res["listeners"]: print(f"listener {l['name']!r} {l['pair']}: {l['answered']}/50 answered, {l['sped_up']} clips sped up")
    for pair, r in res["pairs"].items():
        print(f"\n{pair}  ({r['n_items']} replies, {r['listeners_per_reply'][0]}-{r['listeners_per_reply'][1]} listeners per reply)")
        for s, v in r["systems"].items():
            print(f"  {s:17s} {100*v['value']:5.1f}  (95% CI {100*v['ci'][0]:.1f} to {100*v['ci'][1]:.1f})")
        for s, q in r["questions"].items():
            print(f"  yes rate {s:9s} language {100*q['q1']:.0f}  same person {100*q['q2']:.0f}  natural {100*q['q3']:.0f}  ({q['n']} answers)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", nargs="?", default=ANSWERS); ap.add_argument("--csv")
    a = ap.parse_args()
    res = compute(a.answers)
    report(res)
    print("\n" + "\n".join(rows(res)))
    if a.csv: Path(a.csv).write_text("track,part,language,system,measure,value,n_items\n" + "\n".join(rows(res)) + "\n")


if __name__ == "__main__":
    main()
