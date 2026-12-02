"""Analyses of the questionnaire study.

    python -m eval.experiments.questionnaire.analyze formats --run outputs/questionnaire/runs/a1 --models qwen4b,...
    python -m eval.experiments.questionnaire.analyze compile --run ... --models ...
"""
from __future__ import annotations

import argparse
import collections

from eval.experiments.questionnaire import gold as G
from eval.experiments.questionnaire.answers import BASE, as_pack_answers, load
from frontend.questionnaire.pack import Pack
from shared.rng import rng_for

GROUPS = [("hi-en", "time"), ("hi-en", "amount"), ("ta-en", "time"), ("ta-en", "amount")]


def boot(diffs, n=2000, seed="questionnaire.boot"):
    rng = rng_for(seed)
    m = sum(diffs) / len(diffs)
    xs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return m, xs[int(0.025 * n)], xs[int(0.975 * n)]


FMTS = ("I0", "I1", "I2", "I3", "I4", "I5")


def formats(a):
    from eval.experiments.questionnaire.items import seed_answers
    gold = {g["id"]: g for g in G.load("devr_tune")}
    seeds = seed_answers()
    seeded = {(k[0], k[1], k[2], s.lower()) for k, v in seeds.items() for _, s, _ in v}
    for model in a.models.split(","):
        ans = load(a.run, model, sets={"gold"})
        if not ans:
            continue
        acc = {}
        for x in ans:
            x["accepted"] = G.correct(x["spoken"], gold[x["item"]]) if x["parsed"] else False
            acc[(x["fmt"], x["item"])] = x
        # items whose surface equals a seed surface of their group: excluded from every format's table (fair to I5)
        excl = {x["item"] for x in ans if (x["pair"], x["family"], x["lang"], x["surface"].lower()) in seeded}
        have = [f for f in FMTS if any(x["fmt"] == f for x in ans)]
        print(f"\n## {model}: answers to the devr_tune gold spans ({len(excl)} seed-surface items excluded)")
        print(f"{'group':16s} {'fmt':4s} {'n':>4s} {'parsed':>7s} {'kind':>6s} {'digits':>7s} {'aligned':>8s} {'script':>7s} {'accepted':>9s}")
        for pair, fam in GROUPS:
            for fmt in have:
                xs = [x for x in ans if (x["pair"], x["family"], x["fmt"]) == (pair, fam, fmt) and x["item"] not in excl]
                n = len(xs)
                if not n:
                    continue
                f = lambda c: 100 * sum(x[c] for x in xs) / n  # noqa: B023 - closure left as written (frozen study)
                print(f"{pair + ' ' + fam:16s} {fmt:4s} {n:4d} {f('parsed'):6.1f}% {f('kind_ok'):5.1f}% {f('digits_ok'):6.1f}% "
                      f"{f('aligned'):7.1f}% {f('script_ok'):6.1f}% {f('accepted'):8.1f}%")
        items = sorted({x["item"] for x in ans} - excl)
        tot = {f: 100 * sum(acc[(f, i)]["accepted"] for i in items if (f, i) in acc) / len(items) for f in have}
        print("  overall accepted: " + "  ".join(f"{f} {v:.1f}%" for f, v in tot.items()))
        for f1, f2 in (("I1", "I0"), ("I2", "I1"), ("I3", "I2"), ("I4", "I1"), ("I5", "I4"), ("I5", "I0")):
            if f1 not in have or f2 not in have:
                continue
            d = [acc[(f1, i)]["accepted"] - acc[(f2, i)]["accepted"] for i in items if (f1, i) in acc and (f2, i) in acc]
            m, lo, hi = boot(d)
            print(f"  accepted {f1} - {f2}: {100*m:+.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}] (n={len(d)})")


def score_pack(pack, spans, fallback=None):
    """-> dict n, committed, correct (pack only), correct_fb (pack, else the fallback reading), reasons."""
    res = collections.Counter()
    for g in spans:
        r = pack.read(g["surface"], g["family"], g["lang"] if g["lang"] in ("hi", "ta", "en") else "en")
        res["n"] += 1
        if r.text is not None:
            res["committed"] += 1
            ok = G.correct(r.text, g)
            res["correct"] += ok
            res["correct_fb"] += ok
            res["commit_ok"] += ok
        else:
            res["why_" + r.reason] += 1
            if fallback is not None:
                res["correct_fb"] += G.correct(fallback(g), g)
    return res


def held_readings(run, model, fmt="I2"):
    """The model's reading of each held-out span in one format (its run-time fallback), keyed by gold id."""
    out = {}
    for x in load(run, model, sets={"held"}):
        if x["fmt"] == fmt:
            out[x["item"]] = x["spoken"] if x["parsed"] else None
    return out


def compile_cmd(a):
    sets = {s: G.load(s) for s in ("devr_hold", "validation")}
    reg = {g["id"]: G.regex_reading(g) for gs in sets.values() for g in gs}
    models = a.models.split(",")
    fb_model = a.fallback or models[0]
    llm = {m: held_readings(a.run, m, a.fallback_fmt) for m in set(models) | {fb_model}}
    sources = a.sources.split(",")
    allans = []
    for model in models:
        allans += load(a.run, model, sets={p for s in sources for p in s.split("+")})
    for model in models + (["all"] if len(models) > 1 else []):
        for src in (sources if len(sources) == 1 else sources + ["+".join(sources)]):
            use = [x for x in allans if (model == "all" or x["model"] == model) and x["set"] in src.split("+")
                   and (x["set"] not in ("gold", "pool") or x["fmt"] == a.fmt)]
            req = tuple(a.require.split(",")) if a.require else BASE
            packs = {pair: Pack.build(as_pack_answers([x for x in use if x["pair"] == pair], require=req,
                                                      self_min=a.self_min),
                                      min_precision=a.min_precision, min_support=a.min_support)
                     for pair in ("hi-en", "ta-en")}
            packs["hi-en"]
            st = {p: pk.stats for p, pk in packs.items()}
            print(f"\n## packs from {model} / {src}: {len(use)} answers, {st}; fallback LLM = {fb_model}")
            for s, gs in ((s, gs) for s, gs in sets.items() if s not in a.quiet_sets.split(",")):
                for pair, fam in GROUPS:
                    sp = [g for g in gs if (g["pair"], g["family"]) == (pair, fam)]
                    r = score_pack(packs[pair], sp, fallback=lambda g: llm[fb_model].get(g["id"]))
                    n = r["n"]
                    rg = sum(G.correct(reg[g["id"]], g) for g in sp)
                    ll = sum(G.correct(llm[fb_model].get(g["id"]), g) for g in sp)
                    print(f"  {s:10s} {pair} {fam:6s} n={n:3d} commit {100*r['committed']/n:5.1f}% "
                          f"prec {100*r['commit_ok']/max(1,r['committed']):5.1f}% | pack {100*r['correct']/n:5.1f}% "
                          f"pack>LLM {100*r['correct_fb']/n:5.1f}% LLM {100*ll/n:5.1f}% regex {100*rg/n:5.1f}% | "
                          f"miss {r['why_miss']} amb {r['why_ambiguous']} gap {r['why_reader_gap']}")
            if a.describe:
                for pk in packs.values():
                    print(pk.describe())


def rules_cmd(a):
    """Spoken side from rule questions (templates) vs from instance answers; written side from pool+probe answers in
    both arms, so the comparison isolates the kind of question asked about readings."""
    import json as _json

    from eval.experiments.questionnaire import rules as RQ
    from eval.experiments.questionnaire.answers import BASE
    sets = {s: G.load(s) for s in ("validation",)}
    {g["id"]: G.regex_reading(g) for gs in sets.values() for g in gs}
    req = BASE + ("aligned", "script_ok")
    for model in a.models.split(","):
        inst = load(a.run, model, sets={"pool", "probe"})
        raw = {}
        with open(f"{a.run}/{model}/answers.jsonl", encoding="utf-8") as _fh:
            for line in _fh:
                x = _json.loads(line)
                if x["key"].startswith("rule|"):
                    raw[x["key"].split("|")[2]] = x["texts"][0]
        for pair in ("hi-en", "ta-en"):
            base = Pack.build(as_pack_answers([x for x in inst if x["pair"] == pair], require=req), min_precision=0.7,
                              min_support=2)
            rule = Pack(base.written, {}, [], {})
            for fam in ("time", "amount"):
                for lang in (pair[:2], "en"):
                    cs, _exc = RQ.cases(fam, lang, pair, raw)
                    rule.cases[(fam, lang)] = cs
            for s, gs in sets.items():
                for fam in ("time", "amount"):
                    sp = [g for g in gs if (g["pair"], g["family"]) == (pair, fam)]
                    n = len(sp)
                    for name, pk in (("instance", base), ("rule", rule)):
                        r = score_pack(pk, sp)
                        print(f"  {model:10s} {s} {pair} {fam:6s} {name:8s} n={n:3d} commit {100*r['committed']/n:5.1f}% "
                              f"prec {100*r['commit_ok']/max(1,r['committed']):5.1f}% acc {100*r['correct']/n:5.1f}% | "
                              f"gap {r['why_reader_gap']} miss {r['why_miss']}")
            if a.describe:
                print(rule.describe())


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("formats")
    f.add_argument("--run", required=True)
    f.add_argument("--models", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--run", required=True)
    c.add_argument("--models", required=True)
    c.add_argument("--sources", default="pool,probe")
    c.add_argument("--describe", action="store_true")
    c.add_argument("--fmt", default="I2", help="which format's gold/pool answers to compile")
    c.add_argument("--require", default="", help="answer checks to require (default the base checks)")
    c.add_argument("--self-min", type=float, default=None)
    c.add_argument("--min-precision", type=float, default=1.0)
    c.add_argument("--min-support", type=int, default=1)
    c.add_argument("--quiet-sets", default="devr_hold")
    c.add_argument("--fallback-fmt", default="I2")
    c.add_argument("--fallback", default=None, help="model whose held-out readings are the fallback (default: first)")
    r = sub.add_parser("rules")
    r.add_argument("--run", required=True)
    r.add_argument("--models", required=True)
    r.add_argument("--describe", action="store_true")
    a = p.parse_args()
    {"formats": formats, "compile": compile_cmd, "rules": rules_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
