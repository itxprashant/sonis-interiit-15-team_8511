"""Freeze a dev-R run into eval/data/devr/ (DEVR_PLAN.md §6) and draw the G7 audit sample.

    python -m eval.generator.devr_freeze <run_dir>            # final.jsonl, splits.json, stats.md, catalogue.json, audit sample
    python -m eval.generator.devr_freeze <run_dir> --dry      # print what would be written

Keeps rows with status "ok". Writes `audit_r<n>.jsonl` (G7 round n: 150 rows, stratified by slice x pair x planted family, seeded,
disjoint from earlier rounds; an existing file is never overwritten, it holds the hand verdicts) and
`rare_tokens.md` (Devanagari / Tamil reading words seen once in the whole set: where Gemma's spelling slips hide).
"""
import argparse
import collections
import json
import re

from eval.curation import fact_fixes as FF
from eval.curation.latin_codes import latin_codes
from shared import jsonl
from shared.paths import EVAL_DATA
from shared.rng import rng_for

from . import contrasts as K
from . import devr as DV
from .const import SEED
from .readings import settle_row

OUT = EVAL_DATA / "devr"
N_AUDIT = 150
INDIC = re.compile(r"[ऀ-ॿ஀-௿]+")


def audit_rejects():
    """ids the G7 hand audit found not believable as agent text (verdict defect, 'text' in defects): no code can repair the
    wording, so the row goes. Value / reading defects are never dropped here; they are fixed by a code gate and re-audited."""
    return {d["id"] for p in sorted(OUT.glob("audit_r*.jsonl")) for d in map(json.loads, open(p, encoding="utf-8"))
            if d.get("verdict") == "defect" and "text" in (d.get("defects") or [])}


def load(run_dir):
    """status-ok rows, re-settled by the code reading check (readings.settle_row; a no-op on runs whose check stage had it).
    A row with a fact no reading survives, whose planted ordinal sits before the wrong noun (devr.text_problems), or whose
    text the G7 audit rejected (audit_rejects) is dropped."""
    with open(f"{run_dir}/final.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(l) for l in handle]
    out, lost, rej = [], collections.Counter(), audit_rejects()
    for r in rows:
        if r["status"] != "ok": continue
        if r["id"] in rej: lost[f"{r['slice']}:audit_text"] += 1; continue
        fl = settle_row(r)
        r["flags"] = list(r.get("flags") or []) + [f for f in fl if f not in (r.get("flags") or [])]
        if any(f.startswith("no_reading_left") for f in fl): lost[r["slice"]] += 1; continue
        if (tp := DV.text_problems(r)): lost[f"{r['slice']}:{tp[0].split(':')[0]}"] += 1; continue
        out.append(r)
    print(f"dropped rows (no surviving reading / text problem / audit): {dict(lost)}")
    if (fp := OUT / "fact_fixes.jsonl").exists():               # the v7 relabel's reading fixes (eval.curation.fact_fixes)
        print(f"fact fixes applied: {FF.apply(out, FF.rd(fp))}")
    print(f"rows with Latin-letter / native-digit readings added: {sum(latin_codes(r) for r in out)}")     # eval.curation.latin_codes
    return out


def audit_sample(rows, rnd=1, skip=()):
    """N_AUDIT rows: equal share per (slice, pair), then round-robin over the planted families inside each stratum.
    Round n > 1 draws with its own stream and never repeats a row an earlier round read."""
    rng = rng_for("devr", "audit", seed=SEED) if rnd == 1 else rng_for("devr", "audit", f"r{rnd}", seed=SEED)
    rows = [r for r in rows if r["id"] not in set(skip)]
    strata = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        fam = (r.get("planted") or [{}])[0].get("family") or "none"
        strata[(r["slice"], r["pair"])][fam].append(r)
    per = N_AUDIT // max(1, len(strata)); out = []
    for key in sorted(strata):
        fams = strata[key]
        for f in fams.values(): rng.shuffle(f)
        order = sorted(fams); rng.shuffle(order); got = 0
        while got < per and any(fams[f] for f in order):
            for f in order:
                if fams[f] and got < per: out.append(fams[f].pop()); got += 1
    return out


def rare_tokens(rows):
    """Indic words in readings seen once across the set, with the row and span they come from"""
    seen = collections.Counter(); where = {}
    for r in rows:
        for s in (r.get("facts") or []) + (r.get("others") or []):
            for rd in s.get("readings") or []:
                for w in INDIC.findall(rd):
                    seen[w] += 1; where.setdefault(w, (r["id"], s["surface"], rd))
    return sorted((w, where[w]) for w, n in seen.items() if n == 1)


def stats(rows):
    c = collections.Counter((r["slice"], r["pair"], r["split"]) for r in rows)
    lines = ["# dev-R stats", "", "| slice | pair | tune | hold |", "|---|---|---|---|"]
    for sl in ("contrast", "dense", "core"):
        for pair in ("hi-en", "ta-en"):
            lines.append(f"| {sl} | {pair} | {c[(sl, pair, 'tune')]} | {c[(sl, pair, 'hold')]} |")
    groups = collections.Counter(r["group"] for r in rows if r["slice"] == "contrast")
    lines += ["", (f"contrast pairs with both replies: {sum(1 for n in groups.values() if n == 2)}; single contrast rows: "
              f"{sum(1 for n in groups.values() if n == 1)}"), ""]
    mc = collections.Counter((r["pair"], p["meaning"]) for r in rows for p in r.get("planted") or [])
    dc = collections.Counter((r["pair"], d) for r in rows for p in r.get("planted") or [] for d in p.get("decisions") or {})
    for pair in ("hi-en", "ta-en"):
        lines.append(f"- {pair} planted meanings: " + ", ".join(f"{m} {n}" for (pp, m), n in sorted(mc.items()) if pp == pair))
        lines.append(f"- {pair} decisions on planted spans: " + ", ".join(f"{d} {n}" for (pp, d), n in sorted(dc.items()) if pp == pair))
    lines += ["", "domains: " + ", ".join(f"{d} {n}" for d, n in collections.Counter(r["domain"] for r in rows).most_common()),
              "", "registers: " + ", ".join(f"{d} {n}" for d, n in collections.Counter(r["register"] for r in rows).most_common())]
    return "\n".join(lines) + "\n"


def catalogue():
    strip = lambda d: {k: v for k, v in d.items() if not callable(v)}
    return {"meanings": {k: strip(v) for k, v in K.MEANINGS.items()}, "family_of": K.FAMILY_OF,
            "pairings": [[a, b, f.__name__] for a, b, f in K.PAIRINGS], "singles": [strip(s) for s in K.SINGLES]}


def wj(path, rows):
    jsonl.write(path, rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--audit-round", type=int, default=1, help="G7 round: writes audit_r<n>.jsonl if absent (never overwrites)")
    a = ap.parse_args()
    rows = sorted(load(a.run_dir), key=lambda r: r["id"])
    print(stats(rows))
    earlier = []
    for n in range(1, a.audit_round):
        if (OUT / f"audit_r{n}.jsonl").exists():
            with open(OUT / f"audit_r{n}.jsonl", encoding="utf-8") as handle:
                earlier += [json.loads(l)["id"] for l in handle]
    aud = audit_sample(rows, a.audit_round, earlier); rare = rare_tokens(rows)
    print(f"audit sample {len(aud)}; rare reading words {len(rare)}")
    if a.dry: return
    OUT.mkdir(parents=True, exist_ok=True)
    wj(OUT / "final.jsonl", rows)
    (OUT / "splits.json").write_text(json.dumps({r["id"]: r["split"] for r in rows}, indent=0, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "stats.md").write_text(stats(rows), encoding="utf-8")
    (OUT / "catalogue.json").write_text(json.dumps(catalogue(), ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    if not (OUT / f"audit_r{a.audit_round}.jsonl").exists():
        wj(OUT / f"audit_r{a.audit_round}.jsonl", [{"id": r["id"], "verdict": "", "defects": [], "note": ""} for r in aud])
    (OUT / "rare_tokens.md").write_text("# reading words seen once (check spelling)\n\n" + "\n".join(
        f"- {w}  ({i}, `{s}`: {rd})" for w, (i, s, rd) in rare) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
