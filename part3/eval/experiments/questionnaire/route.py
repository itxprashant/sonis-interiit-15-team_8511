"""Rules or model, per family, chosen without gold. On corpus pool forms (gemma_v1 train), compare how often the
compiled rules and the fallback model agree with an independent referee model (same seeded format); route each
(pair, family) to whichever agrees more. Then score the routed system on held-out gold.

    python -m eval.experiments.questionnaire.route --loop <loop dir> --fallback gemma4_e4b --referee sarvam --fmt I5
"""
from __future__ import annotations

import argparse

from eval.experiments.questionnaire import gold as G
from eval.experiments.questionnaire.analyze import held_readings
from eval.experiments.questionnaire.answers import as_pack_answers, load
from eval.experiments.questionnaire.loop import REQUIRE
from eval.experiments.questionnaire.loop_eval import read_loop
from frontend.questionnaire.pack import Pack
from frontend.questionnaire.spoken import words

GROUPS = [("hi-en", "time"), ("hi-en", "amount"), ("ta-en", "time"), ("ta-en", "amount")]


def same(a, b):
    return bool(a) and bool(b) and words(a) == words(b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--loop", required=True)
    p.add_argument("--run", default="outputs/questionnaire/answers")
    p.add_argument("--fallback", default="gemma4_e4b")
    p.add_argument("--referee", default="sarvam")
    p.add_argument("--fmt", default="I5")
    p.add_argument("--sets", default="validation")
    a = p.parse_args()
    qs = read_loop(a.loop)
    packs = {pair: Pack.build(as_pack_answers([q for q in qs if q["pair"] == pair and q["approved"]], require=REQUIRE),
                              min_precision=0.7, min_support=2) for pair in ("hi-en", "ta-en")}
    fb_pool = {x["item"]: x["spoken"] for x in load(a.run, a.fallback, sets={"pool"}) if x["fmt"] == a.fmt and x["parsed"]}
    ref = {x["item"]: x for x in load(a.run, a.referee, sets={"pool"}) if x["fmt"] == a.fmt and x["parsed"]}
    fb_held = held_readings(a.run, a.fallback, a.fmt)
    held = [g for s in a.sets.split(",") for g in G.load(s)]
    print(f"loop {a.loop.rstrip('/').split('/')[-1]}; fallback {a.fallback} {a.fmt}; referee {a.referee} {a.fmt}")
    for pair, fam in GROUPS:
        items = [x for x in ref.values() if (x["pair"], x["family"]) == (pair, fam) and x["kind_ok"]]
        n = ra = la = 0
        for x in items:
            r = packs[pair].read(x["surface"], fam, x["lang"])
            if r.text is None or x["item"] not in fb_pool:
                continue
            n += 1
            ra += same(r.text, x["spoken"])
            la += same(fb_pool[x["item"]], x["spoken"])
        route = "rules" if n and ra >= la else "model"
        sp = [g for g in held if (g["pair"], g["family"]) == (pair, fam)]
        acc = {"rules": 0, "model": 0}
        for g in sp:
            r = packs[pair].read(g["surface"], fam, g["lang"] if g["lang"] in ("hi", "ta", "en") else "en")
            llm = fb_held.get(g["id"])
            acc["rules"] += G.correct(r.text if r.text is not None else llm, g)
            acc["model"] += G.correct(llm, g)
        k = len(sp)
        print(f"  {pair} {fam:6s} pool forms the rules read {n:3d}: rules=referee {100*ra/max(1,n):5.1f}%  "
              f"model=referee {100*la/max(1,n):5.1f}%  -> route {route:5s} | held: rules-first {100*acc['rules']/k:5.1f}%  "
              f"model {100*acc['model']/k:5.1f}%  routed {100*acc[route]/k:5.1f}%")


if __name__ == "__main__":
    main()
