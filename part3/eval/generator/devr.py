"""dev-R briefs, splits and gold checks (DEVR_PLAN.md). Values and surfaces come from contrasts.py and samplers.py through
rng_for("devr", ...) streams; Gemma only writes the words around them.

  contrast  two replies per sampled surface, one per meaning (both in the same split)
  dense     2-3 planted hard items + 2-3 official facts, 28-40 words
  core      1 planted hard item + 1-3 official facts, in the harder registers

    python -m eval.generator.devr          # print the brief plan (counts per slice, family, meaning); no model
"""
import collections
import inspect
import os
import re

from shared.rng import rng_for

from . import contrasts as K
from .briefs import Variety, _brief
from .const import SEED
from .samplers import CLASS_OF, DOMAINS, REGISTERS, names, sample

NS = "devr"
PER_PAIR = {"contrast_pairs": int(os.environ.get("DEVR_PAIRS", "200")), "dense": int(os.environ.get("DEVR_DENSE", "400")),
            "core": int(os.environ.get("DEVR_CORE", "320"))}
NAME_SHARE = 0.45
HOLD_SHARE = 0.30

DEVR_DOMAINS = dict(DOMAINS, ecommerce=["order", "amount", "date", "phone", "upi"], food_delivery=["order", "amount", "time", "phone"], real_estate=["amount_scale", "date", "phone", "amount"], education=["application", "amount", "date", "time"], legal=["date", "time", "application", "amount"], sports_fantasy=["amount", "upi", "time", "date"], markets_investing=["amount", "amount_scale", "date", "account"], hr_payroll=["amount", "account", "date", "amount_scale"], agri_mandi=["amount", "date", "phone"], logistics=["order", "date", "time", "phone", "vehicle"])
ALL = sorted(DEVR_DOMAINS)
REG = REGISTERS + ["formal government notice", "terse status sms"]
FORMAL = {"all caps notice", "formal government notice", "ivr prompt", "terse status sms"}
HARD_REG = ["sms shorthand", "lowercase no punctuation", "ivr prompt", "all caps notice", "formal government notice", "terse status sms",
            "whatsapp", "llm assistant"]

DOM = {   # meaning -> domains where it is real
    "bp": ["healthcare"], "address": ["pharmacy_delivery", "ecommerce", "government", "utilities", "logistics", "real_estate"],
    "date_dm": ALL, "fraction": ["real_estate", "legal", "healthcare", "insurance", "pharmacy_delivery"],
    "cricket": ["sports_fantasy", "telecom"], "marks": ["education", "government", "sports_fantasy"],
    "clock": ALL, "decimal_amount": ["loans", "real_estate", "hr_payroll", "markets_investing", "banking", "insurance"],
    "duration": ["air_travel", "rail_bus_travel", "healthcare", "education", "telecom"],
    "ord_fem": ["loans", "cards_emi", "insurance", "education", "telecom", "healthcare"],
    "ord_masc": ["healthcare", "government", "real_estate", "banking", "education"],
    "ord_ta": ["healthcare", "government", "real_estate", "loans", "education", "insurance"],
    "ord_date": ["loans", "cards_emi", "utilities", "hr_payroll", "insurance", "education", "telecom"],
    "year": ["government", "insurance", "vehicle_services", "education", "legal", "real_estate"],
    "helpline": ["banking", "government", "telecom", "utilities", "upi_payments"],
    "count4": ["government", "education", "agri_mandi", "logistics", "ecommerce"],
    "range_count": ALL, "range_dates": ["utilities", "government", "education", "healthcare", "banking"],
    "range_time": ["banking", "government", "healthcare", "utilities", "education", "ecommerce"],
    "otp": ["banking", "ecommerce", "telecom", "upi_payments"], "pincode": ["logistics", "ecommerce", "pharmacy_delivery", "government"],
    "count_big": ["government", "markets_investing", "ecommerce", "education", "agri_mandi"],
    "k_count": ["healthcare", "sports_fantasy", "ecommerce"], "k_run": ["sports_fantasy", "healthcare", "insurance"],
    "L_lakh": ["loans", "real_estate", "hr_payroll", "insurance"],
    "L_litre": ["food_delivery", "utilities", "vehicle_services", "ecommerce", "agri_mandi"],
    "m_min": ["food_delivery", "logistics", "vehicle_services"], "m_metre": ["utilities", "real_estate", "banking", "logistics"],
    "m_million": ["markets_investing", "telecom", "ecommerce"],
    "ab_doctor": ["healthcare"], "ab_drive": ["real_estate", "logistics", "ecommerce"], "ab_debit": ["banking", "cards_emi"],
    "ab_saint": ["education", "healthcare"], "ab_street": ["logistics", "ecommerce", "real_estate"],
    "ab_minutes": ["telecom", "food_delivery", "healthcare"], "ab_minimum": ["banking", "ecommerce", "food_delivery"],
    "ab_dated": ["legal", "government", "banking"], "ab_district": ["government", "agri_mandi", "logistics"],
    "ab_cc_card": ["cards_emi", "banking"], "ab_cc_chair": ["rail_bus_travel"],
    # singles
    "ta_glued": ALL, "foreign": ["air_travel", "ecommerce", "banking", "markets_investing", "logistics"],
    "paise": ["banking", "cards_emi", "utilities", "upi_payments", "hr_payroll"], "date_fmt": ALL,
    "weekday": ["banking", "government", "healthcare", "education", "utilities"], "time_conv": ALL,
    "symbol": ["banking", "ecommerce", "telecom", "food_delivery", "loans", "insurance", "healthcare"],
    "unit": ["healthcare", "real_estate", "vehicle_services", "agri_mandi", "ecommerce", "utilities", "logistics"],
    "sports": ["sports_fantasy"], "finance": ["markets_investing", "banking", "hr_payroll", "loans"],
    "codes": ["legal", "rail_bus_travel", "air_travel", "real_estate", "logistics", "telecom", "vehicle_services"],
    "letters_word": ALL, "correction": ALL,
}
CUE_DOM = {   # (meaning, domain) -> a sharper cue than the meaning's own, so the value fits the business
    ("count4", "government"): "applicants, beneficiaries or seats in a scheme", ("count4", "education"): "students who applied, or seats in a course",
    ("count4", "agri_mandi"): "kg or bags of a crop that arrived at the mandi", ("count4", "logistics"): "parcels in a consignment or at a hub",
    ("count4", "ecommerce"): "units left in stock in a sale, or orders placed",
    ("k_count", "healthcare"): "steps walked in a day (a health app or the doctor's advice)", ("k_count", "sports_fantasy"): "players who have joined a contest",
    ("k_count", "ecommerce"): "ratings or reviews a product has",
    ("k_run", "healthcare"): "a hospital's health run the customer registered for", ("k_run", "insurance"): "a wellness reward for finishing a run",
}
OLD_YEAR_CUE = ("a year long ago: the year an institution, school, bank, temple trust or shop was established (estd., since, sthapit, "
                "நிறுவப்பட்டது), or of an old land or property record; never the year of something recent")
OLD_YEAR_DOM = ["government", "education", "legal", "real_estate"]


def _old_year(mkey, surface):
    return mkey == "year" and surface[:4].isdigit() and int(surface[:4]) < 1985


def _doms(mkey, surface):
    return OLD_YEAR_DOM if _old_year(mkey, surface) else DOM[mkey]


FACT_CLS = {"date": "DATETIME", "date_day": "DATETIME", "year": "DATETIME", "time": "DATETIME", "amount_free": "MONEY",
            "phone_short": "PHONE", "id": "ID", "range": "RANGE"}
SAMPLER_OF = {}                                   # meaning -> a sampler from some pairing it is in (for single use)
for _a, _b, _f in K.PAIRINGS: SAMPLER_OF.setdefault(_a, _f); SAMPLER_OF.setdefault(_b, _f)
SAMPLER_OF["year"] = K.s_year_count                 # alone, a year is mostly recent (the helpline sampler is all old years)


def _fact(key, kind, rng, pair, domain):
    return {"key": key, "kind": kind, "cls": CLASS_OF.get(kind, "ID"), "surface": sample(kind, rng, pair, domain)}


def _plant(key_no, mkey, surface, want, facts, extras):
    """put a planted surface in the brief as {F..} (official fact) or {X..}; -> the planted record"""
    m = K.meaning(mkey)
    if m.get("fact"):
        key = f"F{len(facts) + 1}"; facts.append({"key": key, "kind": m["fact"], "cls": FACT_CLS[m["fact"]], "surface": surface})
    else:
        key = f"X{len(extras) + 1}"; extras.append({"key": key, "surface": surface})
    fam = K.FAMILY_OF.get(mkey) or m.get("family")
    return {"key": key, "surface": surface, "meaning": mkey, "family": fam, "decisions": m["decisions"],
                "want": (want.get(mkey) if mkey in K.MEANINGS else want) or {}}


def _cue(p, dom):
    if _old_year(p["meaning"], p["surface"]): return OLD_YEAR_CUE
    return CUE_DOM.get((p["meaning"], dom)) or K.meaning(p["meaning"]).get("cue")


def _instruction(planted, dom):
    what = " ".join(f"{{{p['key']}}} is {K.meaning(p['meaning'])['what']}." for p in planted)
    cues = [f"{{{p['key']}}}: {_cue(p, dom)}" for p in planted if _cue(p, dom)]
    place = ("Make what each one is clear the way a real agent's message would, through the topic and the words around it"
             + (" (" + "; ".join(cues) + ")" if cues else "") + ". Never explain the notation, never add a gloss in brackets, never "
             "spell the item out in words next to it.")
    return what, place


def _official(rng, pair, dom, facts, k):
    kinds = rng.sample(DEVR_DOMAINS[dom], min(k, len(DEVR_DOMAINS[dom])))
    for x in kinds: facts.append(_fact(f"F{len(facts) + 1}", x, rng, pair, dom))


def _mk(id, slice, pair, dom, reg, n_words, facts, extras, planted, rng, var, group=None):
    what, place = _instruction(planted, dom)
    note = " ".join(K.meaning(p["meaning"])["note"].format(s=p["surface"]) + "." for p in planted)
    b = _brief(id, slice, pair, dom, reg, n_words, facts=facts, extras=extras,
               nm=names(rng, pair, 1) if rng.random() < NAME_SHARE else [], trap=None, what=what, place=place, note=note, variety=var)
    if reg in FORMAL and b.get("opening") and any(w in b["opening"] for w in ("mid-conversation", "apology", "question")):
        b["opening"] = "start directly with the most important fact"     # a notice or IVR prompt does not open with 'Haan ji'
    b.update(planted=planted, group=group or id)
    return b


def contrast_briefs(pair, n_pairs):
    rng = rng_for(NS, "contrast", pair, seed=SEED); var = Variety(NS, "contrast", pair)
    pool = K.pairings_for(pair); out = []
    order = []
    while len(order) < n_pairs:
        chunk = pool[:]; rng.shuffle(chunk); order += chunk
    for i, (a, b, f) in enumerate(order[:n_pairs]):
        surface, want = f(rng); g = f"devr:{pair}:K{i:03d}"
        for side, mk in (("a", a), ("b", b)):
            dom = rng.choice(_doms(mk, surface)); facts, extras = [], []
            planted = [_plant(1, mk, surface, want, facts, extras)]
            if not facts: _official(rng, pair, dom, facts, 1)
            out.append(_mk(f"{g}{side}", "contrast", pair, dom, rng.choice(REG), rng.choice([18, 22, 26, 30, 34]), facts, extras, planted,
                           rng, var, group=g))
    return out


def _single(rng, pair, mkey, dom):
    """(surface, want) for a meaning used alone, real in this domain"""
    for _ in range(20):
        f = K.SINGLE_BY_ID[mkey]["sampler"] if mkey in K.SINGLE_BY_ID else SAMPLER_OF[mkey]
        s, want = f(rng, pair=pair, dom=dom) if "dom" in inspect.signature(f).parameters else f(rng)
        if dom in _doms(mkey, s): break                       # an old year only where old years are real
    return s, want


def _pick_items(rng, pair, k, used, dom):
    """k planted meanings real in this domain, from different families, least-used first (singles and paired meanings both)"""
    cands = [s["id"] for s in K.singles_for(pair)] + [m for m, x in K.MEANINGS.items() if pair in x["pairs"] and m in SAMPLER_OF]
    cands = [m for m in cands if dom in DOM[m]]
    cands.sort(key=lambda m: (used[m], rng.random()))
    out, fams = [], set()
    for m in cands:
        fam = K.FAMILY_OF.get(m) or K.SINGLE_BY_ID[m]["family"]
        if fam in fams: continue
        out.append(m); fams.add(fam)
        if len(out) == k: break
    used.update(out)
    return out


def mixed_briefs(pair, slice, n):
    rng = rng_for(NS, slice, pair, seed=SEED); var = Variety(NS, slice, pair); used = collections.Counter(); out = []
    dom_used = collections.Counter()
    for i in range(n):
        k = rng.choice([2, 3]) if slice == "dense" else 1
        dom = min(ALL, key=lambda d: (dom_used[d], rng.random())); dom_used[dom] += 1     # domain first: every item must be real in it
        items = _pick_items(rng, pair, k, used, dom)
        facts, extras, planted = [], [], []
        for m in items:
            s, want = _single(rng, pair, m, dom); planted.append(_plant(0, m, s, want, facts, extras))
        _official(rng, pair, dom, facts, (rng.choice([1, 2]) if slice == "dense" else rng.choice([1, 1, 2])))
        reg = rng.choice(HARD_REG if slice == "core" else REG)
        nw = rng.choice([30, 34, 38]) if slice == "dense" else rng.choice([14, 18, 24, 30])
        out.append(_mk(f"devr:{pair}:{slice[0].upper()}{i:03d}", slice, pair, dom, reg, nw, facts, extras, planted, rng, var))
    return out


def build():
    out = []
    for pair in ("hi-en", "ta-en"):
        out += contrast_briefs(pair, PER_PAIR["contrast_pairs"]) + mixed_briefs(pair, "dense", PER_PAIR["dense"]) + \
            mixed_briefs(pair, "core", PER_PAIR["core"])
    return out


def assign_splits(rows):
    """tune / hold, 70 / 30 by contrast group within (slice, pair); both replies of a group share the split"""
    out, strata = {}, collections.defaultdict(list)
    for r in rows: strata[(r["slice"], r["pair"])].append(r)
    for (sl, pair), rs in sorted(strata.items()):
        groups = sorted({(r.get("brief") or {}).get("group") or r["id"] for r in rs})
        rng_for(NS, "split", sl, pair, seed=SEED).shuffle(groups)
        hold = set(groups[:round(HOLD_SHARE * len(groups))])
        for r in rs: out[r["id"]] = "hold" if ((r.get("brief") or {}).get("group") or r["id"]) in hold else "tune"
    return out


def _bare(s):
    return re.sub(r"-?[஀-௿]+(\s+[஀-௿]+)?$", "", s.strip()).strip(" .,")


NOUN_AFTER = {"ord_masc": {"floor", "maala", "mala", "din", "saal", "number", "round", "mahina", "mahine", "मंज़िल", "दिन", "साल", "महीना"},
              "ord_fem": {"kisht", "kist", "baar", "class", "sitting", "payment", "dose", "khuraak", "meeting", "किस्त", "बार", "क्लास"}}


def text_problems(row):
    """-> problems of the written text for a planted item whose reading hangs on the next word: a gendered Hindi ordinal must
    sit before a noun of that gender ('7th tareekh' planted as masculine makes the gold सातवें तारीख)"""
    out = []
    for p in row.get("planted") or []:
        nouns = NOUN_AFTER.get(p.get("meaning"))
        if not nouns: continue
        i = row["text"].find(p["surface"])
        nxt = re.findall(r"[\w\u0900-\u097f]+", row["text"][i + len(p["surface"]):].lower())[:1] if i >= 0 else []
        if not nxt or nxt[0] not in nouns: out.append(f"noun_after:{p['meaning']}:{p['surface']} {nxt[0] if nxt else ''}")
    return out


def gold_problems(brief, ans):
    """-> problems of the gold for the planted items (value fields, expected reading forms). Sent back in a FIX turn; a row whose
    only remaining problems are these is kept with a flag (our regexes are checks, not the definition of right)."""
    out = []
    spans = [s for s in (ans.get("facts") or []) + (ans.get("others") or []) if s.get("surface")]
    for p in brief.get("planted") or []:
        sur, core = p["surface"], _bare(p["surface"])
        hit = [s for s in spans if s["surface"] == sur] or [s for s in spans if core and (core in s["surface"] or s["surface"] in sur)]
        if not hit: out.append(f'"{sur}" must be annotated as one span'); continue
        m = K.meaning(p["meaning"]); s = max(hit, key=lambda x: len(x["surface"]))
        out += K.check_reading(m, sur, s)
        if m.get("fact") and p.get("want"): out += K.check_value(m, sur, s, p["want"])
    return out


def plan():
    b = build(); c = collections.Counter((x["pair"], x["slice"]) for x in b)
    print(f"briefs: {len(b)}  " + ", ".join(f"{k[0]} {k[1]} {v}" for k, v in sorted(c.items())))
    mc = collections.Counter((x["pair"], p["meaning"]) for x in b for p in x["planted"])
    for pair in ("hi-en", "ta-en"):
        print(f"\n{pair} planted meanings:", ", ".join(f"{m} {n}" for (pp, m), n in sorted(mc.items()) if pp == pair))
    for x in b[:3] + b[-2:]: print("\n", x["id"], x["domain"], x["register"], x["facts"], x["extras"], "\n  ", x["what"], "\n  ", x["note"])


if __name__ == "__main__":
    plan()
