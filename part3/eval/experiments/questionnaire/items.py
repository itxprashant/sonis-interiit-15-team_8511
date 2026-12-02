"""Every question of the first answer run, as prompt records.

    gold    devr tune TIME/MONEY spans x formats I0-I3 (reading language = gold span language); I2 also sampled n=5
    pool    corpus instance questions (inputs/pool.jsonl) in format I2; also sampled n=5
    probe   designed probes x pairs x reading languages (the pair's native language and English), format P
    rule    rule questions (format R, ``rules.py``): one per case of a family, answered as templates
    held    devr_hold + validation spans in format I2: the fallback model's reading of a span at run time (scored as
            the fallback of a compiled pack and as "LLM alone"; never used to build rules)
"""
from __future__ import annotations

import json
from pathlib import Path

from eval.experiments.questionnaire import gold as G
from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire.probes import PROBES

POOL = Path(__file__).with_name("inputs") / "pool.jsonl"
SAMPLES = 5


def seed_answers():
    """Four approved answers per (pair, family, lang) for I5, from devr_tune gold spans (their preferred reading and
    gold value): the stand-in for native-approved seed answers. A question never sees its own reply as a seed."""
    import collections

    from shared.rng import rng_for
    by = collections.defaultdict(list)
    for g in G.load("devr_tune"):
        lang = g["lang"] if g["lang"] in ("hi", "ta", "en") else "en"
        pref = next((r for r in g["readings"] if P.SCRIPT[lang] and _in_script(r, lang)), None)
        if pref and isinstance(g["value"], dict):
            by[(g["pair"], g["family"], lang)].append((g, pref))
    out = {}
    for k, xs in sorted(by.items()):
        rng = rng_for("questionnaire.seeds." + "|".join(k))
        xs = sorted(xs, key=lambda x: x[0]["id"])
        rng.shuffle(xs)
        chosen, seen = [], set()
        for g, pref in xs:
            if g["surface"].lower() in seen:
                continue
            seen.add(g["surface"].lower())
            chosen.append((g["id"].split("#")[0], g["surface"], _seed_json(g, pref)))
            if len(chosen) == 6:
                break
        out[k] = chosen
    return out


def _in_script(r, lang):
    import re
    pat = {"hi": r"[ऀ-ॿ]", "ta": r"[஀-௿]", "en": r"[A-Za-z]"}[lang]
    letters = [c for c in r if c.isalpha()]
    return letters and sum(bool(re.match(pat, c)) for c in letters) / len(letters) >= 0.9


def _seed_json(g, pref):
    import json as _j
    v = g["value"]
    if g["family"] == "time":
        h = v.get("hour")
        return _j.dumps({"kind": "time", "hour": h, "minute": v.get("minute") or 0, "period": v.get("period"),
                         "spoken": pref}, ensure_ascii=False)
    return _j.dumps({"kind": "money", "value": v.get("amount"), "scale": v.get("scale") or "none",
                     "currency": v.get("currency") or "none", "spoken": pref}, ensure_ascii=False)


def seeds_for(seeds, pair, family, lang, reply_id):
    return [(s, a) for rid, s, a in seeds.get((pair, family, lang), []) if rid != reply_id][:4]


def records():
    out = []
    seeds = seed_answers()
    for g in G.load("devr_tune"):
        lang = g["lang"] if g["lang"] in ("hi", "ta", "en") else "en"
        for fmt in ("I0", "I1", "I2", "I3"):
            base = {"set": "gold", "fmt": fmt, "family": g["family"], "pair": g["pair"], "lang": lang, "item": g["id"],
                        "surface": g["surface"],
                        "prompt": P.instance(fmt, g["family"], g["pair"], lang, g["surface"], g["text"])}
            out.append(dict(base, key=f"gold|{fmt}|{g['id']}", n=1, temperature=0.0))
            if fmt == "I2":
                out.append(dict(base, key=f"gold|{fmt}|{g['id']}|s", n=SAMPLES, temperature=0.8))
        rid = g["id"].split("#")[0]
        for fmt in ("I4", "I5"):
            sd = seeds_for(seeds, g["pair"], g["family"], lang, rid) if fmt == "I5" else None
            base = {"set": "gold", "fmt": fmt, "family": g["family"], "pair": g["pair"], "lang": lang, "item": g["id"],
                        "surface": g["surface"],
                        "prompt": P.instance(fmt, g["family"], g["pair"], lang, g["surface"], g["text"], seeds=sd)}
            out.append(dict(base, key=f"gold|{fmt}|{g['id']}", n=1, temperature=0.0))
            if fmt == "I5":
                out.append(dict(base, key=f"gold|{fmt}|{g['id']}|s", n=SAMPLES, temperature=0.8))
    with open(POOL, encoding="utf-8") as _fh:
        for q in (json.loads(l) for l in _fh):
            lang = q["lang"] if q["lang"] in ("hi", "ta", "en") else "en"
            base = {"set": "pool", "fmt": "I2", "family": q["family"], "pair": q["pair"], "lang": lang, "item": q["qid"],
                        "surface": q["surface"], "prompt": P.instance("I2", q["family"], q["pair"], lang, q["surface"], q["text"])}
            out.append(dict(base, key=f"pool|I2|{q['qid']}", n=1, temperature=0.0))
            out.append(dict(base, key=f"pool|I2|{q['qid']}|s", n=SAMPLES, temperature=0.8))
            for fmt in ("I4", "I5"):
                sd = seeds_for(seeds, q["pair"], q["family"], lang, None) if fmt == "I5" else None
                b2 = dict(base, fmt=fmt, prompt=P.instance(fmt, q["family"], q["pair"], lang, q["surface"], q["text"],
                                                            seeds=sd))
                out.append(dict(b2, key=f"pool|{fmt}|{q['qid']}", n=1, temperature=0.0))
                if fmt == "I5":
                    out.append(dict(b2, key=f"pool|{fmt}|{q['qid']}|s", n=SAMPLES, temperature=0.8))
    for pair, native in (("hi-en", "hi"), ("ta-en", "ta")):
        for fam, fn in PROBES.items():
            for k, s in enumerate(fn()):
                for lang in (native, "en"):
                    item = f"{pair}.{fam}.p{k:02d}.{lang}"
                    out.append({"set": "probe", "fmt": "P", "family": fam, "pair": pair, "lang": lang, "item": item, "surface": s,
                                    "prompt": P.instance("P", fam, pair, lang, s), "key": f"probe|P|{item}", "n": 1,
                                    "temperature": 0.0})
    for which in ("devr_hold", "validation"):
        for g in G.load(which):
            lang = g["lang"] if g["lang"] in ("hi", "ta", "en") else "en"
            for fmt in ("I2", "I0", "I4", "I5"):
                sd = seeds_for(seeds, g["pair"], g["family"], lang, g["id"].split("#")[0]) if fmt == "I5" else None
                out.append({"set": "held", "fmt": fmt, "family": g["family"], "pair": g["pair"], "lang": lang, "item": g["id"],
                                "surface": g["surface"], "key": f"held|{fmt}|{which}|{g['id']}" if fmt != "I2"
                                else f"held|I2|{which}|{g['id']}", "n": 1, "temperature": 0.0,
                                "prompt": P.instance(fmt, g["family"], g["pair"], lang, g["surface"], g["text"], seeds=sd)})
    from eval.experiments.questionnaire.rulebook_gaps import records as gap_records
    from eval.experiments.questionnaire.rules import records as rule_records
    from eval.experiments.questionnaire.sheet import records as sheet_records
    out += rule_records()
    out += sheet_records()
    out += gap_records()
    from eval.experiments.questionnaire.telugu import records as te_records
    out += te_records()
    from eval.experiments.questionnaire.langgen.ask import records as lg_records
    out += lg_records()                                  # the language builder's questions (inputs/lg_<code>.jsonl)
    for r in out:
        r["max_tokens"] = 256
    keys = [r["key"] for r in out]
    assert len(keys) == len(set(keys))
    return out


if __name__ == "__main__":
    import collections
    rs = records()
    print(len(rs), collections.Counter((r["set"], r["fmt"], r["n"]) for r in rs))
