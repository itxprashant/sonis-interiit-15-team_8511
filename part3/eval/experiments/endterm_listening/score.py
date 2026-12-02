"""Score the listening: auto-match, blind adjudication, then the two PS measures with Appendix A CIs.

    python -m eval.experiments.endterm_listening.score prepare OUT ANSWERS_DIR     # exports -> OUT/results/adjudicate.html
    python -m eval.experiments.endterm_listening.score finish  OUT ANSWERS_DIR --adjudications FILE...   # -> decisions, scores, REPORT

OUT is the build's out dir (key in OUT/private/key.json, listener exports in OUT/exports/, `--exports` to change). Every step is
recomputed from the exports, so nothing is stored between `prepare` and `finish`.

Facts and names (PS 4.6): a listener's score for a reply = correct / (facts + names), where a fact is correct when auto-matched
(match.py) or adjudicated `correct` / `correct_unlisted`, and a name when the listener answered "same". Reply score = mean over
its listeners; measure = mean over replies; points = 3 x measure. Replies with no fact or name have no score and are left out
of both systems. Mixed-language reading: a listener passes a reply iff q1, q2 and q3 are yes; reply score = share of passing
listeners; points = 2 x measure. CI: Appendix A over replies (`eval.scoring.appendix_a`), keys `facts_and_names` and
`mixed_language_reading`, ours - baseline paired. A clip with a missing answer is dropped for that listener; a listener who
exported twice: the later `exported_at` wins."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.scoring import appendix_a as A

from . import common as C
from .match import auto_match

HERE = Path(__file__).parent


def load_exports(exports_dir, key):
    """-> (latest export per listener id, skipped [(file, why)])"""
    latest, skipped = {}, []
    for f in sorted(Path(exports_dir).glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("test") != "endterm_listening":
            skipped.append((f.name, "not a listener export")); continue
        if d.get("version") != key["version"] or d.get("listener") not in key["listeners"]:
            skipped.append((f.name, f"page version {d.get('version')}, key {key['version']}")); continue
        lid = d["listener"]
        if lid not in latest or d["exported_at"] > latest[lid]["exported_at"]:
            latest[lid] = d
    return latest, skipped


def decide(exports, key, answers, adjudications=None):
    """-> (decisions, clips). One decision per fact and name of every complete clip; `verdict` is None while a fact waits for
    the adjudicator. `adjudications` maps decision id -> (verdict, adjudicator). `clips` has one row per complete clip."""
    adjudications = adjudications or {}
    decisions, clips = [], []
    for lid, d in sorted(exports.items()):
        order = set(key["listeners"][lid]["order"])
        for a in d["answers"]:
            c = key["clips"].get(a["code"])
            if c is None or a["code"] not in order:
                continue
            row = C.row_of(answers[c["pair"]], c["pooled_id"])
            facts, names = {x["n"]: x["text"] for x in a["facts"]}, {x["n"]: x["same"] for x in a["names"]}
            if (set(facts) != set(range(1, len(row["facts"]) + 1)) or set(names) != set(range(1, len(row["names"]) + 1))
                    or any(not isinstance(a[q], bool) for q in ("q1", "q2", "q3"))
                    or any(not isinstance(v, bool) for v in names.values())):
                continue
            base = {"listener": lid, "listener_name": d.get("name", ""), "clip": a["code"], "system": c["system"],
                        "pooled_id": c["pooled_id"], "pair": c["pair"]}
            for n, f in enumerate(row["facts"], 1):
                did = C.sha(lid, a["code"], "f", n, n=12)
                m = auto_match(facts[n], f["readings"])
                rec = dict(base, id=did, kind="fact", fact_id=f"f{n}", written=f["span"], typed=facts[n], _readings=f["readings"])
                if m is not None:
                    rec |= {"verdict": "correct", "how": "auto", "by": "auto-match", "matched_reading": m}
                else:
                    v, who = adjudications.get(did, (None, None))
                    rec |= {"verdict": v, "how": "adjudicated", "by": who, "matched_reading": None}
                decisions.append(rec)
            for n, m in enumerate(row["names"], 1):
                decisions.append(dict(base, id=C.sha(lid, a["code"], "n", n, n=12), kind="name", fact_id=f"n{n}", written=m["span"],
                                      typed="same" if names[n] else "different", verdict="correct" if names[n] else "wrong",
                                      how="listener", by=lid, matched_reading=None))
            clips.append(dict(base, q1=a["q1"], q2=a["q2"], q3=a["q3"], n_items=len(row["facts"]) + len(row["names"])))
    return decisions, clips


def _mean(v):
    return sum(v) / len(v)


def reply_scores(decisions, clips):
    """-> {measure: {system: {pooled_id: (score, n listeners)}}}"""
    got = {}
    for d in decisions:
        got.setdefault((d["listener"], d["clip"]), []).append(d["verdict"] in C.CORRECT)
    per = {C.FACTS: {}, C.MIXED: {}}
    for c in clips:
        if c["n_items"]:
            g = got[(c["listener"], c["clip"])]
            per[C.FACTS].setdefault((c["system"], c["pooled_id"]), []).append(sum(g) / len(g))
        per[C.MIXED].setdefault((c["system"], c["pooled_id"]), []).append(float(c["q1"] and c["q2"] and c["q3"]))
    out = {m: {s: {} for s in C.SYSTEMS} for m in per}
    for m, p in per.items():
        for (s, pid), v in p.items():
            out[m][s][pid] = (_mean(v), len(v))
    return out


def measures(scores, pair_of, seed):
    """-> {pair or 'all': {measure: {system | 'diff': {value, ci, points, points_ci, n_replies, listeners_per_reply}}}}"""
    res = {}
    for pair in [*sorted(set(pair_of.values())), "all"]:
        res[pair] = {}
        for m in (C.FACTS, C.MIXED):
            ids = sorted((set(scores[m]["ours"]) & set(scores[m]["baseline"])) if pair == "all" else
                         {i for i in set(scores[m]["ours"]) & set(scores[m]["baseline"]) if pair_of[i] == pair}, key=A.by_id)
            if not ids:
                continue
            x = {s: {i: scores[m][s][i][0] for i in ids} for s in C.SYSTEMS}
            k, r = C.POINTS[m], {}
            for s in C.SYSTEMS:
                v, lo, hi = A.ci(seed, m, x[s])
                nl = [scores[m][s][i][1] for i in ids]
                r[s] = {"value": v, "ci": [lo, hi], "points": k * v, "points_ci": [k * lo, k * hi], "n_replies": len(ids),
                            "listeners_per_reply": [min(nl), max(nl)]}
            v, lo, hi = A.paired_ci(seed, m, x["ours"], x["baseline"])
            r["diff"] = {"value": v, "ci": [lo, hi], "points": k * v, "points_ci": [k * lo, k * hi], "n_replies": len(ids)}
            res[pair][m] = r
    return res


def adjudication_page(decisions, seed):
    """The blind page: for each unmatched fact, its written form, the accepted readings and the typed answer. Opaque ids only."""
    pend = {d["id"]: d for d in decisions if d["verdict"] is None}
    order = A.select(seed, "adjudication_order", list(pend), len(pend))
    items = [{"id": i, "written": pend[i]["written"], "typed": pend[i]["typed"], "readings": pend[i]["_readings"]} for i in order]
    return (HERE / "adjudicate.tmpl.html").read_text(encoding="utf-8").replace("__DATA__", C.js({"version": seed, "items": items}))


def read_adjudications(files):
    out = {}
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for x in d["decisions"]:
            if x["verdict"] not in C.VERDICTS:
                raise ValueError(f"{f}: verdict {x['verdict']!r}")
            out[x["id"]] = (x["verdict"], d["adjudicator"])
    return out


def report(res, summary, listeners, skipped):
    L = ["# End-term listening rehearsal (PS 4.6)", "",
         (f"Listeners: {len(listeners)}. Replies are the pooled ones; ours - baseline is paired, 95 % CI by the Appendix A bootstrap "
         f"over replies (seed {summary['ci_seed']})."), ""]
    for f, w in skipped:
        L.append(f"- skipped `{f}`: {w}")
    for pair, ms in res.items():
        for m, r in ms.items():
            k = C.POINTS[m]
            L += ["", f"## {pair}: {m} (points = {k} x measure; n = {r['ours']['n_replies']} replies)", "",
                  "| system | measure | 95 % CI | points | listeners per reply |", "|---|---|---|---|---|"]
            for s in (*C.SYSTEMS, "diff"):
                v = r[s]; lpr = v.get("listeners_per_reply")
                L.append(f"| {'ours - baseline' if s == 'diff' else s} | {v['value']:.3f} | {v['ci'][0]:.3f} to {v['ci'][1]:.3f} | "
                         f"{v['points']:.2f} | {'-' if not lpr else f'{lpr[0]} to {lpr[1]}'} |")
    L += ["", "## Match decisions", "", "| how | correct | correct_unlisted | wrong | pending |", "|---|---|---|---|---|"]
    for how, c in summary["decisions"].items():
        L.append(f"| {how} | {c.get('correct', 0)} | {c.get('correct_unlisted', 0)} | {c.get('wrong', 0)} | {c.get(None, 0)} |")
    return "\n".join(L) + "\n"


def run(out, answers_dir, exports=None, adjudications=(), ci_seed=4, finish=True):
    out = Path(out)
    key = json.loads((out / "private" / "key.json").read_text(encoding="utf-8"))
    answers = {p: C.load_answers(answers_dir, p) for p in {c["pair"] for c in key["clips"].values()}}
    latest, skipped = load_exports(exports or out / "exports", key)
    adj = read_adjudications(adjudications)
    decisions, clips = decide(latest, key, answers, adj)
    res_dir = out / "results"; res_dir.mkdir(exist_ok=True)
    pending = sum(d["verdict"] is None for d in decisions)
    if not finish:
        (res_dir / "adjudicate.html").write_text(adjudication_page(decisions, key["seed"]), encoding="utf-8")
        return {"pending": pending, "decisions": len(decisions)}
    if pending:
        raise SystemExit(f"{pending} fact(s) still need adjudication (adjudicate.html from `prepare`)")
    for d in decisions:
        d.pop("_readings", None)
    with (res_dir / "decisions.jsonl").open("w", encoding="utf-8") as f:
        for d in sorted(decisions, key=lambda d: (d["listener"], d["clip"], d["fact_id"])):
            f.write(json.dumps(d, ensure_ascii=False, sort_keys=True) + "\n")
    pair_of = {c["pooled_id"]: c["pair"] for c in key["clips"].values()}
    res = measures(reply_scores(decisions, clips), pair_of, ci_seed)
    counts = {}
    for d in decisions:
        counts.setdefault(d["how"], {}).setdefault(d["verdict"], 0)
        counts[d["how"]][d["verdict"]] += 1
    summary = {"ci_seed": ci_seed, "key_version": key["version"], "decisions": counts}
    C.dump(res_dir / "scores.json", dict(summary, pairs=res, listeners=sorted(latest),
                                         skipped=[{"file": f, "why": w} for f, w in skipped]))
    (res_dir / "REPORT.md").write_text(report(res, summary, latest, skipped), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=("prepare", "finish")); ap.add_argument("out"); ap.add_argument("answers")
    ap.add_argument("--exports"); ap.add_argument("--adjudications", nargs="*", default=[])
    ap.add_argument("--ci-seed", type=int, default=4)
    a = ap.parse_args()
    r = run(a.out, a.answers, a.exports, a.adjudications, a.ci_seed, finish=a.step == "finish")
    print(f"{r['pending']} of {r['decisions']} decisions go to the adjudicator: {a.out}/results/adjudicate.html"
          if a.step == "prepare" else f"wrote {a.out}/results/decisions.jsonl, scores.json, REPORT.md")


if __name__ == "__main__":
    main()
