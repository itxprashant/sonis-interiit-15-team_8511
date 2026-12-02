"""Telugu (te-en): a language neither the hand rules nor the study has seen, added through the questionnaire alone.

    records()        the Telugu questions (set "te") for job.py
    python -m eval.experiments.questionnaire.telugu numbers --models ...   agreement on number words; the induced core

Questions (all concrete, written-only wording, answer as JSON with "spoken"; greedy + 3 samples):
    num     every number 0-100, and composites that show how hundred / thousand / lakh / crore combine
    qty     idiomatic quantities x.5 (1.5 ... 12.5) and a few decimals
    sheet   the 23 lexical rows of the decision sheet (sheet.QUESTIONS)
    probe   the designed time and amount probes (probes.PROBES), read in Telugu
    forms   the model proposes written forms Telugu-English replies use for times and amounts

No Telugu gold exists here: answers are judged by agreement across models and samples, by checks that do not need a
reference, and by a native review sheet.
"""
from __future__ import annotations

import argparse
import collections
import json
import re

from eval.experiments.questionnaire import prompts as P
from eval.experiments.questionnaire.probes import PROBES
from eval.experiments.questionnaire.sheet import QUESTIONS as SHEET

PAIR, LANG = "te-en", "te"
COMPOSITES = [100, 101, 110, 125, 200, 250, 300, 500, 999, 1000, 1001, 1100, 1250, 2000, 2500, 5000, 10000, 12500, 25000,
              99999, 100000, 125000, 150000, 250000, 1000000, 2500000, 10000000, 15000000, 25000000, 100000000]
QTY = ["1.5", "2.5", "3.5", "4.5", "5.5", "6.5", "7.5", "8.5", "9.5", "10.5", "11.5", "12.5", "0.5", "3.25", "7.75", "2.4"]
SCRIPT = "Telugu, written in Telugu script"
JSON1 = 'Answer with one JSON object only: {"spoken": "<the words>", "alternatives": ["..."]}'


def _num_prompt(n):
    return (f"You are helping build the speech front end of a {P.PAIR_NAME[PAIR]} voice agent.\n"
            f"How is the number {n:,} said aloud in Telugu, as a voice agent reading it out? Write every number as words "
            f"in {SCRIPT.split(', written in ')[1]}, never digits. If several forms are common, give the most common as "
            f"spoken and the others as alternatives.\n{JSON1}")


def _qty_prompt(x):
    return (f"You are helping build the speech front end of a {P.PAIR_NAME[PAIR]} voice agent.\n"
            f"How is the quantity {x} said aloud in Telugu, the natural way (for example before 'lakh' or 'hours')? "
            f"Write it as words in Telugu script. If there is a single idiomatic word for it, give that as spoken and the "
            f"plain decimal reading as an alternative.\n{JSON1}")


def _forms_prompt(family):
    what = {"time": "clock times (with the Telugu word for o'clock, 'at', am/pm, parts of the day)",
            "amount": "amounts of money (rupees, lakh, crore, k, symbols, Telugu words)"}[family]
    return (f"You are helping build the speech front end of a {P.PAIR_NAME[PAIR]} voice agent.\n"
            f"List 15 different written forms of {what} exactly as they appear in Telugu-English chat messages or agent "
            "replies (mixing Telugu script and English, as people really type). Each must contain digits.\n"
            'Answer with one JSON object only: {"forms": ["...", "..."]}')


ROUND2 = __import__("pathlib").Path(__file__).with_name("inputs") / "telugu_round2.jsonl"
ROUND3 = __import__("pathlib").Path(__file__).with_name("inputs") / "telugu_round3.jsonl"
ROUND4 = __import__("pathlib").Path(__file__).with_name("inputs") / "telugu_round4.jsonl"


def records():
    out = []
    from eval.experiments.questionnaire.telugu_classes import (
        ROUND6,
        ROUND7,
        ROUND10,
        ROUND11,
        ROUND12,
        ROUND14,
    )
    from eval.experiments.questionnaire.telugu_gaps import ROUND17
    for path, sname in ((ROUND2, "te2"), (ROUND3, "te3"), (ROUND4, "te4"), (ROUND6, "te6"), (ROUND7, "te7"),
                        (ROUND10, "te10"), (ROUND11, "te11"), (ROUND12, "te12"), (ROUND14, "te14"), (ROUND17, "te17")):
        if not path.exists():                 # rounds 2 and 3: prompts built locally (round2 / round3 commands)
            continue
        with open(path, encoding="utf-8") as _fh:
            for q in (json.loads(l) for l in _fh):
                base = {"set": sname, "fmt": q["fmt"], "family": q["family"], "pair": PAIR, "lang": LANG, "item": q["item"],
                            "surface": q["surface"], "prompt": q["prompt"], "max_tokens": 256}
                out.append(dict(base, key=f"{sname}|{q['fmt']}|{q['item']}", n=1, temperature=0.0))
                out.append(dict(base, key=f"{sname}|{q['fmt']}|{q['item']}|s", n=3, temperature=0.8))

    def add(kind, item, surface, prompt, family="sheet", n=3, max_tokens=200):
        base = {"set": "te", "fmt": kind, "family": family, "pair": PAIR, "lang": LANG, "item": item, "surface": surface, "prompt": prompt,
                    "max_tokens": max_tokens}
        out.append(dict(base, key=f"te|{kind}|{item}", n=1, temperature=0.0))
        if n > 1:
            out.append(dict(base, key=f"te|{kind}|{item}|s", n=n, temperature=0.8))

    for x in list(range(101)) + [c for c in COMPOSITES if c > 100]:
        add("num", f"te.num.{x}", str(x), _num_prompt(x), family="number")
    for x in QTY:
        add("qty", f"te.qty.{x}", x, _qty_prompt(x), family="number")
    for key, _row, q in SHEET:
        prompt = (f"You are helping build the speech front end of a {P.PAIR_NAME[PAIR]} voice agent.\n"
                  f"In Telugu, what is {q}, as an agent would say it aloud?\nWrite it in Telugu script. If several are "
                  "common, give the most common as the answer and the others as alternatives.\n"
                  'Answer with one JSON object only: {"answer": "<word or words>", "alternatives": ["..."]}')
        add("sheet", f"te.sheet.{key}", key, prompt, n=1)
    for fam, fn in PROBES.items():
        for k, s in enumerate(fn()):
            add("P", f"te.{fam}.p{k:02d}", s, P.instance("I4", fam, PAIR, LANG, s), family=fam)
    for fam in ("time", "amount"):
        add("forms", f"te.forms.{fam}", fam, _forms_prompt(fam), family=fam, n=1, max_tokens=600)
    from eval.experiments.questionnaire.telugu_classes import ROUND8, ROUND13
    for path, sname in ((ROUND8, "te8"), (ROUND13, "te13")):   # evaluation only (silver): greedy, read by no compiler
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as _fh:
            for q in (json.loads(l) for l in _fh):
                out.append({"set": sname, "fmt": q["fmt"], "family": q["family"], "pair": PAIR, "lang": LANG, "item": q["item"],
                                "surface": q["surface"], "prompt": q["prompt"], "max_tokens": 256, "key": f"{sname}|E|{q['item']}", "n": 1,
                                "temperature": 0.0})
    keys = [r["key"] for r in out]
    assert len(keys) == len(set(keys))
    return out


# ------------------------------------------------------------------------------------------------- answers
def te_answers(run, model):
    """key -> (greedy text, [sample texts]) for the Telugu questions of one model."""
    g, s = {}, collections.defaultdict(list)
    with open(f"{run}/{model}/answers.jsonl", encoding="utf-8") as _fh:
        for line in _fh:
            x = json.loads(line)
            if not x["key"].startswith("te|"):
                continue
            if x["key"].endswith("|s"):
                s[x["key"][:-2]] = x["texts"]
            else:
                g[x["key"]] = x["texts"][0]
    return g, s


def spoken_of(text):
    obj = P.parse(text or "") or {}
    sp = obj.get("spoken") or obj.get("answer")
    alts = [a for a in (obj.get("alternatives") or []) if isinstance(a, str)]
    return (sp.strip() if isinstance(sp, str) else None), alts


def norm(s):
    return " ".join((s or "").split())


def numbers(a):
    """Agreement on number words across models and samples; the majority word per number."""
    models = a.models.split(",")
    table = collections.defaultdict(dict)
    selfc = collections.defaultdict(dict)
    for m in models:
        g, s = te_answers(a.run, m)
        for key, text in g.items():
            kind = key.split("|")[1]
            if kind not in ("num", "qty"):
                continue
            sp, _ = spoken_of(text)
            item = key.split("|")[2]
            table[item][m] = norm(sp)
            ss = [norm(spoken_of(t)[0]) for t in s.get(key, [])]
            selfc[item][m] = sum(x == norm(sp) for x in ss) / len(ss) if ss else None
    agree_all = agree2 = n = 0
    rows = []
    for item in sorted(table, key=lambda k: (k.split(".")[1], float(k.split(".")[2]))):
        vals = table[item]
        c = collections.Counter(v for v in vals.values() if v)
        top, k = c.most_common(1)[0] if c else (None, 0)
        n += 1
        agree_all += k == len(models)
        agree2 += k >= 2
        rows.append((item, top, k, vals, selfc[item]))
    print(f"number questions {n}: all {len(models)} models agree {agree_all} ({100*agree_all/n:.0f}%), "
          f">= 2 agree {agree2} ({100*agree2/n:.0f}%)")
    for item, _top, k, vals, sc in rows:
        if k < len(models):
            print(f"   {item:14s} " + " | ".join(f"{m[:6]}: {vals.get(m)} (self {sc.get(m)})" for m in models))
    return rows


def round2(a):
    """Round-2 questions: (a) the Telugu-English forms the models proposed, asked written-only (I4); (b) every designed
    probe again, seeded (I5) with four approved round-1 Telugu answers of its family (diverse written shapes)."""
    from eval.experiments.questionnaire.answers import BASE, check
    models = a.models.split(",")
    probe_surface = {r["item"]: r["surface"] for r in records() if r["fmt"] == "P"}
    approved = collections.defaultdict(list)
    forms = {}
    for m in models:
        g, s = te_answers(a.run, m)
        for key, text in g.items():
            if key.startswith("te|P|"):
                item = key.split("|")[2]
                fam = item.split(".")[1]
                c = check(fam, LANG, probe_surface[item], text)
                ss = [check(fam, LANG, probe_surface[item], t)["spoken"] for t in s.get(key, [])]
                sc = sum(bool(x) and norm(x) == norm(c["spoken"] or "") for x in ss) / len(ss) if ss else 0
                if all(c[k] for k in BASE + ("aligned", "script_ok")) and sc >= 2 / 3:
                    approved[fam].append((probe_surface[item], c))
            if key.startswith("te|forms|"):
                fam = key.split(".")[-1]
                for f in (P.parse(text) or {}).get("forms") or []:
                    if isinstance(f, str) and re.search(r"\d", f) and len(f) <= 40:
                        forms.setdefault(f.strip().lower(), (fam, f.strip()))
    seeds = {}
    for fam, xs in approved.items():
        out, shapes = [], set()
        for surf, c in xs:
            k = re.sub(r"\d+", "D", surf.lower())
            if k in shapes:
                continue
            shapes.add(k)
            m = c["meaning"]
            js = ({"kind": "time", "hour": m["h"], "minute": m["m"], "period": m["ap"], "spoken": c["spoken"]}
                  if fam == "time" else
                  {"kind": "money", "value": str(m["v"]), "scale": m["scale"] or "none", "currency": m["cur"] or "none",
                   "spoken": c["spoken"]})
            out.append((surf, json.dumps(js, ensure_ascii=False)))
            if len(out) == 4:
                break
        seeds[fam] = out
    qs = []
    for i, (fam, f) in enumerate(sorted(forms.values())):
        qs.append({"fmt": "I4", "family": fam, "item": f"te2.form.{i:03d}", "surface": f,
                       "prompt": P.instance("I4", fam, PAIR, LANG, f)})
    for fam, fn in PROBES.items():
        for k, s in enumerate(fn()):
            qs.append({"fmt": "I5", "family": fam, "item": f"te2.{fam}.p{k:02d}", "surface": s,
                           "prompt": P.instance("I5", fam, PAIR, LANG, s, seeds=seeds.get(fam))})
    ROUND2.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    print(f"{len(qs)} round-2 questions ({len(forms)} proposed forms, {len(qs) - len(forms)} seeded probes) -> {ROUND2}")
    print("seeds:", {f: [x for x, _ in v] for f, v in seeds.items()})


def round3(a):
    """Round-3 questions from real Telugu text (Naamapadam te news sentences, CC0; mined forms with a digit and Telugu
    script). Forms are kept when they hold a word sharing a stem with the round-1 sheet answers for rupees, lakh,
    crore, thousand or the clock word (the models' agreed words, not a hand list); every other mined form stays unasked
    (the held-out set). Half the selected forms are asked (alternate by frequency rank), half held out."""
    from eval.experiments.questionnaire.telugu_rules import sheet_answers
    sh = sheet_answers(a.models.split(","), a.run)
    keys = {"currency_major": "amount", "lakh": "amount", "crore": "amount", "thousand": "amount", "clock_word": "time"}
    stems = {}
    for k, fam in keys.items():
        for w in [sh.get(k, (None, []))[0]] + sh.get(k, (None, []))[1]:
            if w and len(w) >= 3:
                stems[w[:3]] = fam
    print("stems from the sheet answers:", stems)
    with open(a.forms, encoding="utf-8") as _fh:
        forms = [json.loads(l) for l in _fh]
    picked = []
    for f in forms:
        fams = {fam for st, fam in stems.items() for w in f["surface"].split() if w.startswith(st)}
        if len(fams) == 1:
            picked.append(dict(f, family=fams.pop()))
    asked, held = [], []
    for i, f in enumerate(picked):
        (asked if i % 2 == 0 else held).append(f)
    asked = [f for f in asked if f["count"] >= 2][:a.n]
    # selected by keyword, not by a tagger: the question must not assert the kind (10 లక్షల మంది is a head-count)
    neutral = {"time": ("is a time or date. How is it said aloud?",
                        ("may be a clock time or something else (a duration, a date, a count). Give its kind, and say "
                        "how it is said aloud.")),
               "amount": ("is an amount of money. How is it said aloud?",
                          ("may be an amount of money or something else (a count of people or things). Give its kind, "
                          "and say how it is said aloud."))}
    qs = []
    for i, f in enumerate(asked):
        pr = P.instance("I4", f["family"], PAIR, LANG, f["surface"], f["text"])
        old_t, new_t = neutral[f["family"]]
        assert old_t in pr
        pr = pr.replace(old_t, new_t).replace(P.WRITTEN_ONLY["amount"],
                                              "Read only what the written form shows; if it is money, say its currency.")
        qs.append({"fmt": "I4", "family": f["family"], "item": f"te3.{f['family']}.{i:03d}", "surface": f["surface"], "prompt": pr})
    ROUND3.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    held_path = ROUND3.with_name("telugu_heldout_forms.jsonl")
    held_path.write_text("".join(json.dumps({"surface": f["surface"], "family": f["family"], "count": f["count"]},
                                            ensure_ascii=False, sort_keys=True) + "\n" for f in held), encoding="utf-8")
    c = collections.Counter(f["family"] for f in picked)
    print(f"selected {len(picked)} forms ({dict(c)}); asked {len(qs)}, held out {len(held)}")
    print("asked e.g.", [q["surface"] for q in qs[:20]])


def asked_half(models, run, forms_path):
    """Round 3's selection and split, recomputed: (asked half, unit stems by family, the agreed unit word stems)."""
    from eval.experiments.questionnaire.telugu_rules import sheet_answers
    sh = sheet_answers(models, run)
    keys = {"currency_major": "amount", "lakh": "amount", "crore": "amount", "thousand": "amount", "clock_word": "time"}
    stems = {}
    for k, fam in keys.items():
        for w in [sh.get(k, (None, []))[0]] + sh.get(k, (None, []))[1]:
            if w and len(w) >= 3:
                stems[w[:3]] = fam
    picked = []
    with open(forms_path, encoding="utf-8") as _fh:
        for f in (json.loads(l) for l in _fh):
            fams = {fam for st, fam in stems.items() for w in f["surface"].split() if w.startswith(st)}
            if len(fams) == 1:
                picked.append(dict(f, family=fams.pop()))
    return [f for i, f in enumerate(picked) if i % 2 == 0]


def dev_forms(models, run, forms_path, n=300, cur=None):
    """Dev set for diagnosis: forms of round 3's asked half that no round asked, most frequent first, amount forms only
    when they write a rupee word (as the held-out sample). The held-out half is never read here."""
    from eval.experiments.questionnaire.telugu_rules import sheet_answers
    asked = set()
    for path in (ROUND3, ROUND4):
        if path.exists():
            with open(path, encoding="utf-8") as _fh:
                asked |= {json.loads(l)["surface"] for l in _fh}
    cur = cur or (sheet_answers(models, run).get("currency_major", (None,))[0] or "")[:3]
    rest = [f for f in asked_half(models, run, forms_path) if f["surface"] not in asked]
    rest = [f for f in sorted(rest, key=lambda r: -r["count"]) if f["family"] == "time" or (cur and cur in f["surface"])]
    return rest[:n]


def round4(a):
    """Round-4 questions from the residual of the current rules on unlabelled text (the loop's residual trigger).

    The forms of round 3's asked half that round 3 did not ask (the held-out half is never read) are rendered through the
    current Telugu rules; a form is a residual when the reading is not clean (it repeats a unit word the written form has:
    the parse stopped before a written word) or a reader handed it to English. Residual forms are asked, most frequent
    first, with round 3's kind-neutral wording."""
    from eval.experiments.questionnaire import te_render as R
    from eval.experiments.questionnaire.telugu_rules import sheet_answers
    models = a.models.split(",")
    sh = sheet_answers(models, a.run)
    keys = {"currency_major": "amount", "lakh": "amount", "crore": "amount", "thousand": "amount", "clock_word": "time"}
    stems = {}
    for k, fam in keys.items():
        for w in [sh.get(k, (None, []))[0]] + sh.get(k, (None, []))[1]:
            if w and len(w) >= 3:
                stems[w[:3]] = fam
    unit = {"amount": (sh.get("currency_major", (None,))[0] or "")[:3], "time": (sh.get("clock_word", (None,))[0] or "")[:3]}
    with open(a.forms, encoding="utf-8") as _fh:
        forms = [json.loads(l) for l in _fh]
    picked = []
    for f in forms:                                   # the same selection and split as round 3
        fams = {fam for st, fam in stems.items() for w in f["surface"].split() if w.startswith(st)}
        if len(fams) == 1:
            picked.append(dict(f, family=fams.pop()))
    asked_half = [f for i, f in enumerate(picked) if i % 2 == 0]
    with open(ROUND3, encoding="utf-8") as _fh:
        done = {json.loads(l)["surface"] for l in _fh}
    rest = [f for f in asked_half if f["surface"] not in done]

    def n_unit(text, fam):
        return sum(1 for w in text.split() if unit[fam] and w.startswith(unit[fam]))

    residual, why = [], collections.Counter()
    for f in rest:
        if len(residual) >= a.n:
            break
        tag = "DATETIME" if f["family"] == "time" else "MONEY"
        labels = [f"{'B' if i == 0 else 'I'}-{tag}.te" for i in range(len(f["surface"].split()))]
        t = {}
        try:
            out = R.render(f["surface"], labels, "te-en", trace=t)
        except Exception:  # noqa: BLE001, S112 - broad catch kept as in the run; error skipped as in the run
            continue
        ids = [i for x in t.get("rendered", []) for i in (x.get("rules") or [])]
        eng = any(i.startswith("en.") for i in ids)
        dirty = n_unit(out, f["family"]) > max(1, n_unit(f["surface"], f["family"]))
        if eng or dirty:
            why["english" if eng else "repeats a unit word"] += 1
            residual.append(f)
    neutral = {"time": ("is a time or date. How is it said aloud?",
                        ("may be a clock time or something else (a duration, a date, a count). Give its kind, and say "
                        "how it is said aloud.")),
               "amount": ("is an amount of money. How is it said aloud?",
                          ("may be an amount of money or something else (a count of people or things). Give its kind, "
                          "and say how it is said aloud."))}
    qs = []
    for i, f in enumerate(residual):
        pr = P.instance("I4", f["family"], PAIR, LANG, f["surface"], f["text"])
        old_t, new_t = neutral[f["family"]]
        assert old_t in pr
        pr = pr.replace(old_t, new_t).replace(P.WRITTEN_ONLY["amount"],
                                              "Read only what the written form shows; if it is money, say its currency.")
        qs.append({"fmt": "I4", "family": f["family"], "item": f"te4.{f['family']}.{i:03d}", "surface": f["surface"], "prompt": pr})
    ROUND4.write_text("".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in qs), encoding="utf-8")
    print(f"asked half {len(asked_half)}, not yet asked {len(rest)}; residual questions {len(qs)} {dict(why)}; "
          f"families {dict(collections.Counter(q['family'] for q in qs))}")
    print("e.g.", [q["surface"] for q in qs[:25]])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r3 = sub.add_parser("round3")
    r3.add_argument("--run", default="outputs/questionnaire/answers")
    r3.add_argument("--models", required=True)
    r3.add_argument("--forms", default="outputs/questionnaire/telugu_naamapadam_forms.jsonl")
    r3.add_argument("--n", type=int, default=120)
    r4 = sub.add_parser("round4")
    r4.add_argument("--run", default="outputs/questionnaire/answers")
    r4.add_argument("--models", required=True)
    r4.add_argument("--forms", default="outputs/questionnaire/telugu_naamapadam_forms.jsonl")
    r4.add_argument("--n", type=int, default=120)
    r2 = sub.add_parser("round2")
    r2.add_argument("--run", default="outputs/questionnaire/answers")
    r2.add_argument("--models", required=True)
    n = sub.add_parser("numbers")
    n.add_argument("--run", default="outputs/questionnaire/answers")
    n.add_argument("--models", required=True)
    a = p.parse_args()
    {"numbers": numbers, "round2": round2, "round3": round3, "round4": round4}[a.cmd](a)


if __name__ == "__main__":
    main()
