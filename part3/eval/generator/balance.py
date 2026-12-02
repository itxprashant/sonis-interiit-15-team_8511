"""The `balance` slice: replies built to carry the classes the eval set is short of (BALANCE_PLAN.md).

Each brief plants one scarce official fact (RANGE, EMAIL, PHONE: every reply keeps a PS fact) and two scarce others
(FRACTION, ORDINAL, PLAIN, MEASURE, CARDINAL, LETTERS), always the classes furthest below TARGET_SPANS, and nothing from the
classes that are already large (ID, MONEY, DATETIME). Gemma writes the words around them with the normal WRITE prompt.

    python -m eval.generator.balance            # the plan: current counts, deficits, briefs needed (reads data/clean; no model)
"""
import collections
import math
import os

from shared import jsonl
from shared.paths import EVAL_DATA
from shared.rng import rng_for

from .briefs import Variety, _brief
from .const import SEED
from .rare import FACT_KIND, HARD, sample
from .samplers import CLASS_OF, DOMAINS, REGISTERS, names

TARGET_SPANS = int(os.environ.get("BALANCE_TARGET", "300"))       # every class reaches about this many spans in clean
OVERRIDES = {k: int(v) for k, v in (x.split("=") for x in os.environ.get("BALANCE_OVERRIDES", "").split(",") if x)}   # "PLAIN=200"
YIELD = float(os.environ.get("BALANCE_YIELD", "0.9"))             # share of briefs expected to survive the checks
FACT_CLASSES, OTHER_CLASSES = ("RANGE", "EMAIL", "PHONE"), ("FRACTION", "ORDINAL", "PLAIN", "MEASURE", "CARDINAL", "LETTERS")
OTHERS_PER_REPLY = 2
HARD_SHARE = 0.3                                                  # share of replies built from the hard cases in rare.HARD
NAME_SHARE = 0.25                                                 # names are plentiful: only a quarter of the replies get one


def current_counts():
    rows = jsonl.read(EVAL_DATA / "clean" / "final.jsonl")
    c = collections.Counter()
    for r in rows:
        for f in r["facts"] or []: c[f["cls"]] += 1
        for o in r["others"] or []: c[o["kind"]] += 1
        c["NAME"] += len(r["names"] or [])
    return c


def deficits(counts=None):
    counts = counts or current_counts()
    return {c: max(0, OVERRIDES.get(c, TARGET_SPANS) - counts[c]) for c in FACT_CLASSES + OTHER_CLASSES}


def n_replies(need):
    """replies that must SURVIVE: enough slots for the facts and for the others"""
    return max(sum(need[c] for c in FACT_CLASSES), math.ceil(sum(need[c] for c in OTHER_CLASSES) / OTHERS_PER_REPLY))


def _take(left, classes, rng, avoid=()):
    """the class furthest below target (ties random), not already in this reply"""
    pool = [c for c in classes if c not in avoid]
    return max(pool, key=lambda c: (left[c], rng.random()))


def _scarce_fact(left, rng, pair, dom, key):
    c = _take(left, FACT_CLASSES, rng); left[c] -= 1
    f = sample(c, rng, pair, dom)
    return {"key": key, "kind": f["kind"], "cls": CLASS_OF[f["kind"]], "surface": f["surface"]}


def hard_brief(i, h, k, pair, left, rng, var):
    """a reply built on hard case h, variant k: its items, plus a scarce fact if none of them is an official fact"""
    items = (h["items"] if pair == "hi-en" else h["items_ta"])[k % len(h["items"])]
    dom, facts, extras, slot = rng.choice(h["domains"]), [], [], {}
    for name, (surface, cls) in zip("ab", items):
        if cls in left: left[cls] -= 1
        if cls in FACT_KIND:
            key = f"F{len(facts) + 1}"; facts.append({"key": key, "kind": FACT_KIND[cls], "cls": cls, "surface": surface})
        else:
            key = f"X{len(extras) + 1}"; extras.append({"key": key, "surface": surface, "cls": cls})
        slot[name] = "{" + key + "}"
    if not facts: facts.append(_scarce_fact(left, rng, pair, dom, "F1"))
    place = h["place"].replace("{a}", slot["a"]).replace("{b}", slot.get("b", ""))
    return _brief(f"balance:{pair}:{i:04d}", "balance", pair, dom, rng.choice(REGISTERS[:6]), rng.choice([18, 25, 32]), facts=facts, extras=extras,
                  nm=names(rng, pair, 1) if rng.random() < NAME_SHARE else [], trap=h["id"], what=h["what"], place=place, note=h["note"], variety=var)


def briefs_for(pair, need, n):
    rng = rng_for("eval_set", "balance", pair, seed=SEED)
    left, var, out, hard = dict(need), Variety("balance", pair), [], 0
    cells = [(d, r) for d in sorted(DOMAINS) for r in REGISTERS]; rng.shuffle(cells)
    for i in range(n):
        if hard < HARD_SHARE * (i + 1):                           # a steady 30 %, cycling through every hard case
            out.append(hard_brief(i, HARD[hard % len(HARD)], hard // len(HARD), pair, left, rng, var)); hard += 1; continue
        dom, reg = cells[i % len(cells)]
        fact = _scarce_fact(left, rng, pair, dom, "F1")
        extras, used = [], []
        for k in range(OTHERS_PER_REPLY):
            c = _take(left, OTHER_CLASSES, rng, avoid=used); left[c] -= 1; used.append(c)
            x = sample(c, rng, pair, dom)
            extras.append({"key": f"X{k + 1}", "surface": x["surface"], "cls": c, "how": x["how"]})
        place = " ".join(f"{{{x['key']}}} is {x['how']}." for x in extras)
        out.append(_brief(f"balance:{pair}:{i:04d}", "balance", pair, dom, reg, rng.choice([18, 25, 32]), facts=[fact], extras=extras,
                          nm=names(rng, pair, 1) if rng.random() < NAME_SHARE else [],
                          what="the special items below, each used naturally for what it means", place=place, variety=var))
    return out


def build():
    """briefs for both pairs, deficits split evenly, oversampled by 1 / YIELD"""
    need = deficits(); per_pair = {c: math.ceil(v / 2 / YIELD) for c, v in need.items()}
    n = math.ceil(n_replies(per_pair) * 1.1)                       # hard cases plant fewer scarce spans than plain replies
    return briefs_for("hi-en", per_pair, n) + briefs_for("ta-en", per_pair, n)


def plan():
    c = current_counts(); need = deficits(c)
    print(f"target {TARGET_SPANS} spans per class, yield {YIELD}\n\n| class | now | planted (surviving) | after |\n|---|---|---|---|")
    for k, v in c.most_common(): print(f"| {k} | {v} | {need.get(k, 0)} | {v + need.get(k, 0)} |")
    for k in need:
        if k not in c: print(f"| {k} | 0 | {need[k]} | {need[k]} |")
    b = build(); got = collections.Counter(x.get("cls") for r in b for x in r["extras"]) + collections.Counter(f["cls"] for r in b for f in r["facts"])
    print(f"\nbriefs: {len(b)} ({len(b) // 2} per pair); slots planted before losses: {dict(got)}")


if __name__ == "__main__":
    plan()
