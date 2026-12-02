"""Briefs for the generated slices (grid, trap, abbr). A brief fixes every fact, trap surface and abbreviation; Gemma
only writes the words around them.

Placeholders: {F1}.. official facts (code-sampled), {X1}.. trap surfaces (traps.py), {A1}.. abbreviations
(abbreviations.py), {N1}.. names (held-out pool).
"""
import collections

from shared.rng import rng_for

from .abbreviations import for_pair
from .const import SEED, SLICES, TARGET, scaled
from .samplers import CLASS_OF, DOMAINS, REGISTERS, names, official_kind, sample
from .traps import TRAPS, check_totals


def _fact(key, kind, rng, pair, domain=None):
    return {"key": key, "kind": kind, "cls": CLASS_OF.get(kind, "ID"), "surface": sample(kind, rng, pair, domain)}


ACTS = ["confirm that something is done", "give a status update", "remind about something that is due",
        "warn about a problem or a risk", "apologise and explain a delay", "ask the customer to verify details",
        "give step-by-step instructions", "explain a charge or a deduction", "offer two options and ask which one",
        "answer the customer's question", "close the call with a summary", "escalate and set an expectation"]
OPENINGS = ["start directly with the most important fact", "start with the customer's name", ("start mid-conversation "
            "(like 'Haan ji,' / 'Ji bilkul,' / 'சரி,' / 'ஓகே,')"), "start with a short apology", "start with a short question",
            "start with what the customer must do", "start with the reason or the context", ("start with a time word "
            "(aaj, kal, abhi, இன்னைக்கு, நாளைக்கு)"), "start with 'Sir' or 'Madam' and go straight to the point",
            "start with good news or bad news"]


class Variety:
    """even, seeded cycling of speech acts and openings per (slice, pair) so no shape dominates"""
    def __init__(self, *key):
        rng = rng_for("eval_set", "variety", *key, seed=SEED)
        self.acts, self.opens = ACTS[:], OPENINGS[:]; rng.shuffle(self.acts); rng.shuffle(self.opens); self.i = 0

    def next(self, has_name):
        act = self.acts[self.i % len(self.acts)]
        opens = [o for o in self.opens if has_name or "name" not in o]
        op = opens[(self.i * 7) % len(opens)]; self.i += 1
        return act, op


def _brief(id, slice, pair, domain, register, n_words, facts=(), extras=(), abbrs=(), nm=(), trap=None, what=None,
           place=None, note=None, variety=None):
    act, opening = variety.next(bool(nm)) if variety else (None, None)
    return {"id": id, "slice": slice, "pair": pair, "domain": domain, "register": register, "n_words": n_words, "facts": list(facts),
                "extras": list(extras), "abbrs": list(abbrs), "names": list(nm), "trap": trap, "what": what, "place": place, "note": note,
                "act": act, "opening": opening}


def grid_briefs(pair, n):
    rng = rng_for("eval_set", "grid", pair, seed=SEED)
    cells = [(d, r) for d in sorted(DOMAINS) for r in REGISTERS]; rng.shuffle(cells)
    used, out, var = collections.Counter(), [], Variety("grid", pair)
    for i in range(n):
        dom, reg = cells[i % len(cells)]
        k = rng.choices([1, 2, 3, 4], weights=[10, 30, 40, 20])[0]
        kinds = sorted(DOMAINS[dom], key=lambda x: (used[x], rng.random()))[:k]          # least-used kinds first
        used.update(kinds)
        out.append(_brief(f"grid:{pair}:{i:03d}", "grid", pair, dom, reg, rng.choice([12, 18, 25, 32, 40]),
                          facts=[_fact(f"F{j + 1}", x, rng, pair, dom) for j, x in enumerate(kinds)],
                          nm=names(rng, pair, rng.choice([0, 1, 1, 2])), variety=var))
    return out


def trap_briefs(pair):
    col, out, var = (0 if pair == "hi-en" else 1), [], Variety("trap", pair)
    for t in TRAPS:
        rng = rng_for("eval_set", "trap", t["id"], pair, seed=SEED)
        for j in range(scaled(t["n"][col]) if t["n"][col] else 0):
            dom = rng.choice(t["domains"])
            extras = [{"key": f"X{k + 1}", "surface": s} for k, s in enumerate(t["surfaces"][j % len(t["surfaces"])])]
            facts = [] if t["has_fact"] else [_fact("F1", official_kind(dom, rng), rng, pair, dom)]
            out.append(_brief(f"trap:{pair}:{t['id']}:{j}", "trap", pair, dom, rng.choice(REGISTERS[:6]),
                              40 if t["id"].startswith("C26") else rng.choice([18, 25, 32]), facts=facts, extras=extras,
                              nm=names(rng, pair, rng.choice([0, 0, 1])), trap=t["id"], what=t["what"], place=t["place"],
                              note=t["note"], variety=var))
    return out


def abbr_briefs(pair, n):
    """2-3 abbreviations per reply, least-used first so every catalogue entry appears; plus 1-2 official facts"""
    rng = rng_for("eval_set", "abbr", pair, seed=SEED)
    pool = for_pair(pair); used, out, var = collections.Counter(), [], Variety("abbr", pair)
    for i in range(n):
        first = min(pool, key=lambda a: (used[a["abbr"]], rng.random()))
        dom = rng.choice(first["dom"])
        same = [a for a in pool if dom in a["dom"] and a["abbr"] != first["abbr"]]
        rest = sorted(same, key=lambda a: (used[a["abbr"]], rng.random()))[:rng.choice([1, 2])]
        chosen = [first] + rest; used.update(a["abbr"] for a in chosen)
        kinds = rng.sample(DOMAINS[dom], rng.choice([1, 2]))
        clash = [a for a in chosen if a["clash"]]
        out.append(_brief(f"abbr:{pair}:{i:03d}", "abbr", pair, dom, rng.choice(REGISTERS[:6]), rng.choice([18, 25, 32]),
                          facts=[_fact(f"F{j + 1}", x, rng, pair, dom) for j, x in enumerate(kinds)],
                          abbrs=[{"key": f"A{k + 1}", "abbr": a["abbr"], "exp": a["exp"], "spell": a["spell"], "clash": a["clash"]}
                                 for k, a in enumerate(chosen)],
                          nm=names(rng, pair, rng.choice([0, 1])),
                          note=("; ".join(f"{a['abbr']} here means {a['exp'][0]} (elsewhere it can mean {a['clash']}): the "
                                          "sentence must make the intended meaning clear" for a in clash) or None),
                          variety=var))
    return out, used


def build():
    check_totals(TARGET)
    out = []
    for col, pair in enumerate(("hi-en", "ta-en")):
        out += grid_briefs(pair, SLICES["grid"][col]) + trap_briefs(pair)
        ab, used = abbr_briefs(pair, SLICES["abbr"][col]); out += ab
        missing = [a["abbr"] for a in for_pair(pair) if a["abbr"] not in used]
        print(f"{pair}: abbreviations used {len(used)}/{len(for_pair(pair))}" + (f", unused: {missing}" if missing else ""), flush=True)
    return out
