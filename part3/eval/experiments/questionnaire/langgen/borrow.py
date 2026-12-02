"""Borrowing from related languages: a structural decision a language's own answers split on takes a prior from the
same decision in the languages related to it.

Rules (fixed before any measurement, 30 Nov):
- A structural decision is a choice between named options with vote counts (the part of the day before or after the
  hour, a 24-hour time kept or converted, a scaled amount's scale word kept or the whole number said, the attributive
  hour one, the combining number before the currency word, numbers in names in the language's words or English).
- A language's own decision stands when its own counts are decided by the study's margin (shapes.decided: >= 2 votes
  and 1.5 times the runner-up). Nothing is borrowed then.
- Otherwise the counts take a prior worth ALPHA votes: the related languages' own vote shares on the same decision,
  from those languages where that decision is itself decided, each weighted by relatedness. The pooled counts must be
  decided by the same margin; else the language's own rule stands (its value-preserving default).
- Related = the same top-level language family (spec.Lang.family, Glottolog metadata, never a rule). The weight of a
  relative is learned from the data: how often the two languages' own decided decisions agree, (agree + 1) / (both + 2).
- Borrowing reads only the relatives' OWN counts (pass 1, no borrowing), so nothing circulates between languages.
"""
from __future__ import annotations

import collections
import json

from eval.experiments.questionnaire.langgen.spec import LANGS

ALPHA = 4.0
OWN = {}            # code -> {key: {"counts": {...}, "own": option, "decided": bool}}: recorded while learning
SAVED = {}          # pass 1's OWN of every language (what relatives lend)
ACTIVE = [False]
REPORT = collections.defaultdict(list)   # code -> borrowed decisions
CHOSEN = {}         # (code, key) -> the option decide returned (for borrow_eval)


def margin_ok(c):
    top = sorted(c.values(), reverse=True)
    return bool(top) and top[0] >= 2 and top[0] >= 1.5 * (top[1] if len(top) > 1 else 0)


def relatedness(code, saved=None):
    """{relative: weight} for the languages of the same family: (agree + 1) / (both + 2) over the decisions both decide
    on their own"""
    saved = SAVED if saved is None else saved
    out = {}
    for m in saved:
        if m == code or LANGS[m].family != LANGS[code].family or not LANGS[code].family:
            continue
        out[m] = similarity(code, m, saved)
    return out


def similarity(a, b, saved=None):
    saved = SAVED if saved is None else saved
    both = agree = 0
    for key, ra in saved.get(a, {}).items():
        if key.startswith("num."):          # number words: readings in another script never agree; structural only
            continue
        rb = saved.get(b, {}).get(key)
        if rb and ra["decided"] and rb["decided"]:
            both += 1
            agree += _best(ra["counts"]) == _best(rb["counts"])
    return (agree + 1) / (both + 2)


def _best(c):
    return max(sorted(c), key=lambda k: c[k]) if c else None


def decide(code, key, counts, own):
    """the option a structural decision takes: ``counts`` {option: votes}, ``own`` the language's own rule's choice"""
    choice = _decide(code, key, {k: float(v) for k, v in counts.items()}, own)
    CHOSEN[(code, key)] = choice
    return choice


def _decide(code, key, counts, own):
    OWN.setdefault(code, {})[key] = {"counts": counts, "own": own, "decided": margin_ok(counts)}
    if not ACTIVE[0] or margin_ok(counts):
        return own
    prior, wsum = collections.Counter(), 0.0
    for m, w in relatedness(code).items():
        rec = SAVED.get(m, {}).get(key)
        if not rec or not rec["decided"]:
            continue
        tot = sum(rec["counts"].values())
        for k, v in rec["counts"].items():
            prior[k] += w * v / tot
        wsum += w
    if not wsum:
        return own
    pooled = collections.Counter(counts)
    for k, v in prior.items():
        pooled[k] += ALPHA * v / wsum
    if not margin_ok(pooled):
        return own
    best = _best(pooled)
    if best != own:
        REPORT[code].append({"key": key, "own_counts": counts, "own": own, "pooled": dict(pooled), "chosen": best,
                             "lenders": {m: round(w, 2) for m, w in relatedness(code).items()
                                         if SAVED.get(m, {}).get(key, {}).get("decided")}})
    return best


def save(path):
    with open(path, "w") as _fh:
        json.dump(OWN, _fh, ensure_ascii=False, indent=1)


def load(path):
    SAVED.clear()
    with open(path) as _fh:
        SAVED.update(json.load(_fh))


def number_prior(code, n, counts, offered):
    """A number's reading is a decision too (lexical, recorded as num.<n>, kept out of relatedness): where the language's
    own answers do not decide it (counts: reading -> models that gave it as their answer), a related language's decided
    reading of the same number lends ALPHA votes, weighted by relatedness, to that reading when the language's own
    models offered it (offered: its candidates; never a word no model of the language said). {reading: prior}."""
    key = f"num.{n}"
    OWN.setdefault(code, {})[key] = {"counts": counts, "own": _best(counts), "decided": margin_ok(counts)}
    if not ACTIVE[0] or margin_ok(counts):
        return {}
    prior, wsum = collections.Counter(), 0.0
    for m, w in relatedness(code).items():
        rec = SAVED.get(m, {}).get(key)
        if not rec or not rec["decided"]:
            continue
        wsum += w
        if rec["own"] in offered:
            prior[rec["own"]] += w
    out = {k: ALPHA * v / wsum for k, v in prior.items()} if wsum else {}
    for k, v in out.items():
        REPORT[code].append({"key": key, "own_counts": counts, "borrowed": k, "prior": round(v, 2)})
    return out
