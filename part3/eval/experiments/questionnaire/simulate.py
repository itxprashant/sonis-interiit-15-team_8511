"""Exp B: which follow-up questions to ask. Pool-based simulation with cached answers.

For one model, pair and family: the core is the designed probes; follow-ups are pool questions added in batches by a
strategy. After each batch the answered set is compiled and scored on held-out gold spans (devr_hold + validation) and
for coverage of the corpus dev spans.

Strategies:
    freq     pool questions by descending corpus frequency of their written shape (a static list)
    resid    residual: the shape with the most train spans no current recogniser matches (one question per shape)
    gap      first questions whose surface the pack matches but cannot read (reader_gap / ambiguous), then resid
    random   random order (seeded)
"""
from __future__ import annotations

import argparse
import collections
import json

from eval.experiments.questionnaire import gold as G
from eval.experiments.questionnaire.answers import as_pack_answers, load
from frontend.questionnaire.pack import Pack
from shared.paths import OUTPUTS
from shared.rng import rng_for

STRATS = ("freq", "resid", "gap", "random")
REQUIRE = ("parsed", "kind_ok", "fact_ok", "digits_ok", "aligned", "script_ok")   # the compile settings of 28 Nov


def corpus(pair, family, split):
    out = collections.Counter()
    with open(OUTPUTS / "questionnaire" / "corpus_spans.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            s = json.loads(line)
            if s["split"] == split and s["pair"] == pair and s["family"] == family:
                out[(s["surface"], s["lang"], s["shape"])] += 1
    return out


def matched(pack, family, surface):
    m = pack.written.get(family)
    return bool(m and m.match(surface))


def evaluate(pack, spans, regex):
    n = len(spans)
    com = ok = okfb = 0
    for g in spans:
        r = pack.read(g["surface"], g["family"], g["lang"] if g["lang"] in ("hi", "ta", "en") else "en")
        if r.text is not None:
            com += 1
            c = G.correct(r.text, g)
            ok += c
            okfb += c
        else:
            okfb += G.correct(regex[g["id"]], g)
    return {"n": n, "commit": com / n, "acc": ok / n, "prec": ok / max(1, com), "acc_fb": okfb / n}


def run(answers, pair, family, strat, batch, budget, held, regex, train, dev, fmt="I2"):
    probes = [a for a in answers if a["set"] == "probe" and a["pair"] == pair and a["family"] == family]
    pool = [a for a in answers if a["set"] == "pool" and a["pair"] == pair and a["family"] == family and a["fmt"] == fmt]
    with open(G.EVAL / "experiments" / "questionnaire" / "inputs" / "pool.jsonl") as _fh:
        meta = {json.loads(l)["qid"]: json.loads(l) for l in _fh}
    for a in pool:
        a["shape"] = meta[a["item"]]["shape"]
        a["shape_count"] = meta[a["item"]]["shape_count"]
    rng = rng_for(f"questionnaire.sim.{pair}.{family}")
    order_random = pool[:]
    rng.shuffle(order_random)
    asked = []
    curve = []
    while True:
        pack = Pack.build(as_pack_answers(probes + asked, require=REQUIRE), min_precision=0.7, min_support=2)
        e = evaluate(pack, held, regex)
        dev_n = sum(dev.values())
        e["dev_cov"] = sum(c for (s, l, sh), c in dev.items() if matched(pack, family, s)) / max(1, dev_n)
        e["asked"] = len(asked)
        curve.append(e)
        if len(asked) >= budget:
            break
        left = [a for a in pool if a not in asked]
        if not left:
            break
        if strat == "freq":
            pick = sorted(left, key=lambda a: (-a["shape_count"], a["item"]))[:batch]
        elif strat == "random":
            pick = [a for a in order_random if a not in asked][:batch]
        else:
            resid = collections.Counter()
            for (s, _l, sh), c in train.items():
                if not matched(pack, family, s):
                    resid[sh] += c
            gaps = []
            if strat == "gap":
                for a in left:
                    r = pack.read(a["surface"], family, a["lang"])
                    if r.text is None and r.reason in ("reader_gap", "ambiguous"):
                        gaps.append(a)
            pick, shapes = gaps[:batch], set()
            for a in sorted(left, key=lambda a: (-resid[a["shape"]], -a["shape_count"], a["item"])):
                if len(pick) >= batch:
                    break
                if a in pick or a["shape"] in shapes:
                    continue
                shapes.add(a["shape"])
                pick.append(a)
            if len(pick) < batch:
                pick += [a for a in sorted(left, key=lambda a: -a["shape_count"]) if a not in pick][:batch - len(pick)]
        asked += pick
    return curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--budget", type=int, default=200)
    p.add_argument("--groups", default="hi-en:time,hi-en:amount,ta-en:time,ta-en:amount")
    p.add_argument("--out", default=None)
    p.add_argument("--fmt", default="I2")
    a = p.parse_args()
    answers = load(a.run, a.model, sets={"pool", "probe"})
    held_all = G.load("devr_hold") + G.load("validation")
    regex = {g["id"]: G.regex_reading(g) for g in held_all}
    res = {}
    for grp in a.groups.split(","):
        pair, family = grp.split(":")
        held = [g for g in held_all if (g["pair"], g["family"]) == (pair, family)]
        train, dev = corpus(pair, family, "train"), corpus(pair, family, "dev")
        for strat in STRATS:
            curve = run(answers, pair, family, strat, a.batch, a.budget, held, regex, train, dev, a.fmt)
            res[f"{grp}:{strat}"] = curve
            pts = " ".join(f"{c['asked']}:{100*c['acc']:.0f}/{100*c['commit']:.0f}/{100*c['dev_cov']:.0f}" for c in curve)
            print(f"{grp:15s} {strat:6s} asked:acc/commit/devcov  {pts}", flush=True)
    if a.out:
        with open(a.out, "w") as _fh:
            json.dump(res, _fh, indent=1)


if __name__ == "__main__":
    main()
