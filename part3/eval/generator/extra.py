"""The `extra` slice: a small test-only addition to the eval set (BALANCE_PLAN.md, "extra slice").

  english   replies written entirely in English (brief field english_only; prompts.write_messages swaps the language
            rule). The pair still names the speaker's TTS voice. Facts are planted like a grid reply.
  thin      replies planting 2-3 items of the classes thin in test: score / ratio shapes (planted as CARDINAL), ORDINAL
            (Hindi feminine and oblique contexts, Tamil case-suffixed), FRACTION, CARDINAL, plus one official fact.

Surfaces come from code (samplers.py, rare.py); Gemma writes the words around them. Ids: extra:{pair}:{i:04d}.
Briefs are overprovisioned by 1 / EXTRA_YIELD for check losses. clean.py sends every `extra:` row to the test split.

    python -m eval.generator.extra            # print the plan (no model)
"""
import collections
import math
import os

from shared.rng import rng_for

from .briefs import Variety, _brief
from .const import PAIRS, SEED
from .rare import sample, thin_ordinal
from .samplers import CLASS_OF, DOMAINS, REGISTERS, names
from .samplers import sample as sample_fact

ENGLISH_PER_PAIR = int(os.environ.get("EXTRA_ENGLISH", "20"))     # surviving English-only replies per pair
THIN_PER_PAIR = int(os.environ.get("EXTRA_THIN", "30"))           # surviving thin-class replies per pair
YIELD = float(os.environ.get("EXTRA_YIELD", "0.8"))               # share of briefs expected to survive: 25 % overprovision
THIN_CLASSES = ("SCORE", "ORDINAL", "FRACTION", "CARDINAL")       # SCORE is planted with cls CARDINAL (the gold folds it in)
THIN_WEIGHT = {"SCORE": 1.3, "ORDINAL": 1.3, "FRACTION": 1.0, "CARDINAL": 0.8}
SCORE_DOMAINS = ("telecom", "upi_payments", "cards_emi", "government")
NAME_SHARE = 0.25


def n_briefs(per_pair):
    return math.ceil(per_pair / YIELD)


def english_briefs(pair, n):
    """a normal grid-style brief (1-3 official facts, in English-neutral written forms), the reply all English"""
    rng = rng_for("eval_set", "extra", "english", pair, seed=SEED)
    cells = [(d, r) for d in sorted(DOMAINS) for r in REGISTERS]; rng.shuffle(cells)
    used, out, var = collections.Counter(), [], Variety("extra_english", pair)
    for i in range(n):
        dom, reg = cells[i % len(cells)]
        kinds = sorted(DOMAINS[dom], key=lambda x: (used[x], rng.random()))[:rng.choices([1, 2, 3], weights=[20, 50, 30])[0]]
        used.update(kinds)
        facts = [{"key": f"F{j + 1}", "kind": k, "cls": CLASS_OF.get(k, "ID"), "surface": sample_fact(k, rng, "en", dom)} for j, k in enumerate(kinds)]
        nm = names(rng, pair, 1) if rng.random() < NAME_SHARE else []
        for x in nm: x["shown"] = x["latin"]                    # an English reply shows Latin names
        b = _brief(f"extra:{pair}:{i:04d}", "extra", pair, dom, reg, rng.choice([12, 18, 25, 32]), facts=facts, nm=nm,
                   trap="E_english_only", variety=var)
        b["english_only"] = True
        out.append(b)
    return out


def thin_briefs(pair, n, start):
    rng = rng_for("eval_set", "extra", "thin", pair, seed=SEED)
    cells = [(d, r) for d in sorted(DOMAINS) for r in REGISTERS[:6]]; rng.shuffle(cells)
    used, out, var = collections.Counter(), [], Variety("extra_thin", pair)
    for i in range(n):
        dom, reg = cells[i % len(cells)]
        k = rng.choice([2, 2, 3])
        score = i % 3 == 0                                       # every third reply is a score reply, in a domain that has scores
        if score: dom = SCORE_DOMAINS[(i // 3) % len(SCORE_DOMAINS)]
        picked = ["SCORE"] if score else []
        pool = [c for c in THIN_CLASSES if c != "SCORE"]
        while len(picked) < k:                                   # least-used, weighted; a class once per reply
            c = max((c for c in pool if c not in picked), key=lambda c: (-used[c] / THIN_WEIGHT[c], rng.random())); picked.append(c)
        used.update(picked)
        extras = []
        for j, c in enumerate(picked):
            x = thin_ordinal(rng, pair, dom) if c == "ORDINAL" else sample(c, rng, pair, dom)
            extra = {"key": f"X{j + 1}", "surface": x["surface"], "cls": "CARDINAL" if c == "SCORE" else c, "how": x["how"]}
            if c == "SCORE": extra["shape"] = x["shape"]
            extras.append(extra)
        kind = rng.choice(DOMAINS[dom])
        fact = {"key": "F1", "kind": kind, "cls": CLASS_OF.get(kind, "ID"), "surface": sample_fact(kind, rng, pair, dom)}
        place = " ".join(f"{{{x['key']}}} is {x['how']}." for x in extras)
        out.append(_brief(f"extra:{pair}:{start + i:04d}", "extra", pair, dom, reg, rng.choice([18, 25, 32]), facts=[fact], extras=extras,
                          nm=names(rng, pair, 1) if rng.random() < NAME_SHARE else [], trap="E_thin",
                          what="the special items below, each used naturally for what it means", place=place, variety=var))
    return out


def build():
    """briefs for both pairs: English-only first, then thin-class (ids continue, so they never clash)"""
    ne, nt = n_briefs(ENGLISH_PER_PAIR), n_briefs(THIN_PER_PAIR)
    return [b for pair in PAIRS for b in english_briefs(pair, ne) + thin_briefs(pair, nt, ne)]


def plan():
    b = build(); sh = collections.Counter(x.get("shape") for r in b for x in r["extras"] if x.get("shape"))
    cl = collections.Counter(x["cls"] for r in b for x in r["extras"])
    print(f"extra slice: {len(b)} briefs (surviving target {ENGLISH_PER_PAIR} English + {THIN_PER_PAIR} thin per pair, yield {YIELD})")
    print("per pair and kind:", dict(collections.Counter((x["pair"], x["trap"]) for x in b)), "\nclasses planted:", dict(cl), "\nscore shapes:", dict(sh))


if __name__ == "__main__":
    plan()
