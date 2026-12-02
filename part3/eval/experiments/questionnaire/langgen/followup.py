"""The dynamic questionnaire: the next round's questions come from the current generated language's failures and from
the answers' own uncertainty, the same way for every language. Ported from the first study's agentic loop
(``eval/experiments/questionnaire/loop.py``: residual, gap, exception, audit) into langgen: several models vote on
every question, so no model approves its own answers, and the decisions keep langgen's evidence rules.

  residual  real-text forms of the language (corpus.py, the ASKED half) that the current generated language reads with a
            fault: a digit left, an English hand-off, a repeated word, nothing said, or a number of the form not said.
            The form itself is asked, its meaning parsed from the writing.
  split     decisions the answers split on (a template condition with no decided template, or a structural decision
            borrow.py records as split): new seeded forms of the same shape.
  audit     decided template conditions with the fewest votes: new seeded forms, so a rule that over-generalises meets
            fresh answers.
  word      written words inside the fact spans of the language's tagged real text (asked half) that the generated
            language leaves unread (the span falls back, the word survives verbatim): the models say what each word is
            (the rupee word, a scale word, the clock word, a range word, a unit, a letter, an ordinary word; the first
            study's gaps.py), and a decided word joins that written lexicon (what is said does not change).

Real text is halved by sha256 of the surface; the held-out half is never asked (``held_out``), so realtext-style checks
on it stay reference-free and unseen. A form that occurs in any eval text (validation, test, dev-R, hand-written, hard)
is skipped; eval text is read only for that. A round writes ``inputs/lg_dyn<R>_<code>.jsonl`` (set ``lgd<R>.<code>``,
items ``Y<R><nnn>``); ``shapes.later_forms`` reads the asked forms back. A split decision is asked in at most
MAX_SPLIT_ROUNDS dynamic rounds (then it is genuinely divided and keeps its value-preserving default), a condition is
audited once, a form or a word is never asked twice; the rounds stop when no trigger yields a question.

    RIME_RENDERER_RULES=$PWD/outputs/questionnaire/langgen/rules_ta \\
        python -m eval.experiments.questionnaire.langgen.followup --lang ta --round A
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import itertools
import json
import random
import re
from functools import cache, lru_cache
from pathlib import Path

from eval.experiments.questionnaire.langgen import realtext
from eval.experiments.questionnaire.langgen.ask import (
    INPUTS,
    MONTHS,
    PART_NUDGE,
    form_prompt,
)
from eval.experiments.questionnaire.langgen.spec import LANGS

QUOTA = {"residual": 30, "split": 24, "audit": 6, "word": 15}
OPTIONS = "ABCDEFGHIJ"
WORD_KEY = {"A": "range_to", "B": "range_close", "C": "rupees", "D": "thousand", "E": "lakh", "F": "crore",
            "G": "clock_word"}                       # H unit, I letter, J ordinary word: no written word added
FACT_TAGS = ("MONEY", "DATETIME", "RANGE", "MEASURE")
KEY_TAGS = {"clock_word": ("DATETIME", "RANGE"), "rupees": ("MONEY", "RANGE"), "thousand": ("MONEY", "RANGE"),
            "lakh": ("MONEY", "RANGE"), "crore": ("MONEY", "RANGE"), "range_to": ("RANGE",),
            "range_close": ("RANGE",)}       # the span classes a word of each written lexicon is tagged in
PER_DECISION = 4
MAX_SPLIT_ROUNDS = 2
AUDIT_MAX_VOTES = 10      # an audit is for a thinly supported decided condition; one with 10+ votes is not thin
MON3 = [m[:3] for m in MONTHS]
PART_RANGE = {"morning": (6, 11), "afternoon": (12, 16), "evening": (17, 20), "night": (21, 23)}


# ------------------------------------------------------------------------------------------------- real text
def held_out(surface: str) -> bool:
    """the real-text half that is never asked: by the surface's hash, the same split in every round"""
    return int(hashlib.sha256(surface.encode("utf-8")).hexdigest(), 16) % 2 == 1


def num(x: str) -> float:
    v = float(x.replace(",", ""))
    return int(v) if v.is_integer() else v


GROUPED = r"(?:\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+|\d+)"          # 12,500 / 1,20,000 / 2500: one number


def clean(s: str) -> bool:
    """a whole form, not a fragment of a list (6-3,6), a sentence's comma (₹7055, k) or two numbers run together"""
    return not re.search(r",\s|,$|^,|\d,\d{1}(?!\d)|\d,\d{4,}", s)


def meaning(cls: str, s: str):
    """(langgen class, meaning, written tag) of a real-text surface, from its writing alone; None if not parsed"""
    t = s.strip()
    if not clean(t):
        return None
    if cls == "DATETIME":
        m = re.fullmatch(r"(\d{1,2}):(\d{2})\s?(am|pm|AM|PM|hrs)?", t)
        if m:
            h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
            if h > 23 or mi > 59:
                return None
            mm = {"h": h, "m": mi}
            if ap in ("am", "pm"):
                mm["ap"] = ap
            return "time", mm, "ap" if ap in ("am", "pm") else "h24" if h > 12 else "plain"
        m = re.fullmatch(r"(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})", t)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            y = y + 2000 if y < 100 else y
            return ("date", {"d": d, "mo": mo, "y": y}, "a") if 1 <= d <= 31 and 1 <= mo <= 12 else None
        m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s([A-Z][a-z]{2})[a-z]*(?:\s(\d{4}))?", t)
        if m and m.group(2) in MON3:
            mm = {"d": int(m.group(1)), "mo": MON3.index(m.group(2)) + 1}
            if m.group(3):
                mm["y"] = int(m.group(3))
            return "date", mm, "a"
        return None
    if cls == "MONEY":
        m = re.fullmatch(rf"(?:₹|Rs\.?)?\s?({GROUPED}(?:\.\d+)?)\s?(lakh|crore|L|cr|k)?", t)
        if not m:
            return None
        v = num(m.group(1))
        sc = {"lakh": "lakh", "L": "lakh", "crore": "crore", "cr": "crore"}.get(m.group(2) or "")
        if m.group(2) == "k":
            return "amount", {"v": v * 1000, "cur": "INR"}, "real"
        return "amount", dict({"v": v, "cur": "INR"}, **({"scale": sc} if sc else {})), "real"
    if cls == "RANGE":
        m = re.fullmatch(rf"(₹\s?)?({GROUPED}(?:\.\d+)?)\s?(?:-|–|to)\s?(?:₹\s?)?({GROUPED}(?:\.\d+)?)(?:\s?(lakh|crore|L|cr|%|am|pm|AM|PM))?", t)
        if not m:
            return None
        lo, hi, u = num(m.group(2)), num(m.group(3)), (m.group(4) or "")
        if u.lower() in ("am", "pm"):
            if not (1 <= lo <= 12 and 1 <= hi <= 12):
                return None
            return "range", {"lo": {"h": lo, "ap": u.lower()}, "hi": {"h": hi, "ap": u.lower()}}, "real"
        mm = {"lo": {"v": lo}, "hi": {"v": hi}}
        if m.group(1):
            mm["cur"] = "INR"
        sc = {"lakh": "lakh", "L": "lakh", "crore": "crore", "cr": "crore"}.get(u)
        if sc:
            mm["scale"], mm["cur"] = sc, "INR"
        if u == "%":
            mm["unit"] = "percent"
        if not lo < hi:                                   # 30-3: not a range of values
            return None
        return "range", mm, "real"
    if cls == "ID":
        return "code", {"s": t}, "real"
    return None


def value_said(core, fns, cls, m, said):
    """every number of the form is said: its cardinal, ordinal or day form; an hour also as written on the 24-hour
    clock (17:10 said seventeen ten keeps the value) or as the attributive one (ஒரு மணி)"""
    def forms_of(v):
        out = {core.cardinal(v), core.ordinal(v)}
        if hasattr(fns, "lg_dayform"):
            out.add(fns.lg_dayform(v))
        if v == 1 and hasattr(fns, "lg_attr"):
            out.add(fns.lg_attr(core.cardinal(1)))
        return {x for x in out if x}
    nums = numbers_of(cls, m)
    if cls == "time" and m["h"] > 12:
        nums = [m["h"]] + nums[1:] if not any(x in said for x in forms_of(nums[0])) else nums
    return all(any(x in said for x in forms_of(v)) for v in nums)


def numbers_of(cls, m):
    if cls == "time":
        return [m["h"] % 12 or 12] + ([m["m"]] if m.get("m") else [])
    if cls == "date":
        return [m["d"]]
    if cls == "amount":
        return [int(m["v"])] if float(m["v"]).is_integer() and not m.get("scale") else []
    if cls == "range":
        return [int(x) for x in (m["lo"].get("v", m["lo"].get("h")), m["hi"].get("v", m["hi"].get("h")))
                if x is not None and float(x).is_integer() and not m.get("scale")]
    return []


# ------------------------------------------------------------------------------------------------- eval texts
EXTRA_EVAL = []     # more eval files (--eval-file: a language's gold kept outside the repo, e.g. the Bhojpuri set)


@lru_cache(maxsize=1)
def eval_texts():
    """every eval text, read only to keep the asked forms disjoint from it"""
    root = Path(__file__).resolve().parents[4] / "eval" / "data"
    out = []
    for f in [root / p for p in ("clean/final.jsonl", "devr/final.jsonl", "handwritten/final.jsonl", "hard/final.jsonl")] \
            + [Path(p) for p in EXTRA_EVAL]:
        if f.exists():
            with open(f, encoding="utf-8") as _fh:
                out += [json.loads(l).get("text", "") for l in _fh if l.strip()]
    return out


def in_eval(surface):
    return any(surface in t for t in eval_texts())


# ------------------------------------------------------------------------------------------------- triggers
def residual(code, core, fns, n):
    """real-text forms (asked half) the current generated language reads with a fault"""
    from frontend.planner import render
    from frontend.renderer.render import detag
    digit_words = {core.NUM[d] for d in range(10)}
    out = []
    for cls, s, cnt in realtext.spans(code, per_shape=2):
        if held_out(s):
            continue
        parsed = meaning(cls, s)
        if not parsed:
            continue
        labels = [f"{'B' if i == 0 else 'I'}-{cls}.{code}" for i in range(len(s.split()))]
        said = detag(render(s, labels, f"{code}-en", v14=True))
        faults = realtext.faults(s, said, digit_words)
        ws = said.split()
        if "repeat" in faults and all(a != b or re.fullmatch(r"[A-Za-z]", a) for a, b in itertools.pairwise(ws)
                                      if a not in digit_words):
            faults.remove("repeat")                       # a code spells a letter twice (K K B K): not a fault
        lcls, m, tag = parsed
        if not value_said(core, fns, lcls, m, said):
            faults.append("value")
        if faults:
            out.append({"cls": lcls, "surface": s, "meaning": m, "tag": tag, "why": "residual:" + ",".join(faults), "seen": cnt})
        if len(out) >= n:
            break
    return out


def _time(r, mc, apc):
    m = r.choice([5, 10, 20, 25, 35, 40, 50, 55]) if mc == "x" else int(mc)
    if apc == "h24":
        h = r.randint(13, 23)
        return ("time", f"{h:02d}:{m:02d}", {"h": h, "m": m}, "h24")
    h = r.randint(1, 12)
    if apc == "ap":
        ap = r.choice(["am", "pm"])
        return ("time", f"{h}:{m:02d} {ap}", {"h": h, "m": m, "ap": ap}, "ap")
    return ("time", f"{h}:{m:02d}", {"h": h, "m": m}, "plain")


def _date(r, key):
    d, mo, y = r.randint(1, 28), r.randint(1, 12), r.choice([2025, 2026, 2027])
    ordinal = key.endswith("_ord")
    k = key.replace("_ord", "")
    sfx = {1: "st", 2: "nd", 3: "rd"}.get(d % 10 if d % 100 not in (11, 12, 13) else 0, "th") if ordinal else ""
    if k == "dmo":
        return r.choice([("date", f"{d}{sfx} {MONTHS[mo - 1]}", {"d": d, "mo": mo}, "a"),
                         ("date", f"{MON3[mo - 1]} {d}{sfx}", {"d": d, "mo": mo}, "b")])
    if k == "dmoy":
        return r.choice([("date", f"{d}{sfx} {MONTHS[mo - 1]} {y}", {"d": d, "mo": mo, "y": y}, "a"),
                         ("date", f"{MON3[mo - 1]} {d}{sfx}, {y}", {"d": d, "mo": mo, "y": y}, "b")])
    if k == "moy":
        return ("date", f"{MONTHS[mo - 1]} {y}", {"mo": mo, "y": y}, "a")
    if k == "d":
        s = {1: "st", 2: "nd", 3: "rd"}.get(d % 10 if d % 100 not in (11, 12, 13) else 0, "th")
        return ("date", f"{d}{s}", {"d": d}, "day")
    return None


def _amount(r, key):
    if key == "int":
        v = r.choice([r.randint(11, 999), r.randint(1001, 99999), r.randint(100001, 9999999)])
        return ("amount", f"₹{v:,}", {"v": v, "cur": "INR"}, "int")
    if key == "decimal":
        v = round(r.randint(2, 9999) + r.randint(1, 99) / 100, 2)
        return ("amount", f"₹{v:,.2f}", {"v": v, "cur": "INR"}, "decimal")
    if key == "paise":
        v = r.randint(1, 99) / 100
        return ("amount", f"₹{v:.2f}", {"v": v, "cur": "INR"}, "paise")
    if key in ("scaled", "scaled2", "scaled_int"):
        a, sc = r.randint(1, 19), r.choice(["lakh", "crore"])
        if key == "scaled_int":
            return ("amount", f"₹{a} {sc}", {"v": a, "scale": sc, "cur": "INR"}, "scaled")
        if key == "scaled":
            d = r.randint(1, 9)
            return ("amount", f"₹{a}.{d} {sc}", {"v": round(a + d / 10, 1), "scale": sc, "cur": "INR"}, "scaled")
        d = r.choice([5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 10, 20, 30, 40, 60, 70, 80, 90])
        return ("amount", f"₹{a}.{d:02d} {sc}", {"v": round(a + d / 100, 2), "scale": sc, "cur": "INR"}, "scaled2")
    if key == "foreign":
        sym, cur = r.choice([("$", "USD"), ("€", "EUR"), ("£", "GBP")])
        v = r.randint(2, 999)
        return ("amount", f"{sym}{v}", {"v": v, "cur": cur}, "foreign")
    return None


def form_for(r, kind, key):
    """a new seeded form of a decision's shape; None when the shape has no generator"""
    if kind == "time" and isinstance(key, (tuple, list)) and key[1] in ("ap", "none", "h24"):
        return _time(r, key[0], key[1])
    if kind == "date":
        return _date(r, key)
    if kind == "amount":
        return _amount(r, key)
    if kind == "struct":
        if key.startswith("part."):
            lo, hi = PART_RANGE[key.split(".", 1)[1]]
            h, m = r.randint(lo, hi), r.choice([0, 15, 30, 45])
            return ("time", f"{h:02d}:{m:02d}", {"h": h, "m": m}, "part")
        if key == "h24":
            return _time(r, r.choice(["0", "15", "30", "45", "x"]), "h24")
        if key.startswith("scaled."):
            return _amount(r, key.split(".", 1)[1])
        if key == "hour_attr":
            ap = r.choice(["am", "pm"])
            return ("time", f"1:00 {ap}", {"h": 1, "m": 0, "ap": ap}, "ap")
        if key == "cur_comb":
            v = r.randint(2, 99) * 1000 + r.choice([0, 0, r.randint(1, 999)])
            return ("amount", f"₹{v:,}", {"v": v, "cur": "INR"}, "int")
    return None


def decisions(code, models):
    """template conditions and structural decisions of the language, with their votes (no files written)"""
    from eval.experiments.questionnaire.langgen import borrow as B
    from eval.experiments.questionnaire.langgen import shapes as S
    from eval.experiments.questionnaire.langgen.answers import load
    votes = load(code, models)
    core = importlib.import_module(f"frontend.questionnaire.generated.{code}_core")
    words, _ = S.words(code, votes)
    B.ACTIVE[0] = False
    B.OWN.pop(code, None)
    dec, _, _ = S.learn(code, votes, core, words)
    return dec, dict(B.OWN.get(code, {}))


def split_and_audit(code, models, round_):
    dec, own = decisions(code, models)
    split, thin = [], []
    for kind in ("time", "date", "amount"):
        for key, val in (dec.get(kind) or {}).items():
            if not (isinstance(val, tuple) and len(val) == 2):
                continue
            t, c = val
            n = sum(c.values()) if c else 0
            if t is None and n:
                split.append((kind, key, n))
            elif t is not None:
                thin.append((kind, key, n))
    for key, rec in own.items():
        n = sum(rec["counts"].values())
        if rec["decided"] or key.startswith("names.") or (key in ("cur_comb", "hour_attr") and not n):
            continue                                      # no votes either way: the language has no such choice
        split.append(("struct", key, n))
    split.sort(key=lambda x: (-x[2], str(x[1])))                 # the most-asked splits first: they need the margin
    thin.sort(key=lambda x: (x[2], str(x[1])))                   # audit: the thinnest decided conditions first
    return split, thin


def build_round(code, models, round_, skip_rendering=False):
    lg = LANGS[code]
    core = importlib.import_module(f"frontend.questionnaire.generated.{code}_core")
    fns = importlib.import_module(f"frontend.questionnaire.generated.{code}_functions")
    asked = {json.loads(l)["surface"] for p in INPUTS.glob(f"lg_*{code}.jsonl") for l in open(p, encoding="utf-8")  # noqa: SIM115 - handle kept open or lazy (frozen study)
             if l.strip()}
    picked, seen = [], set(asked)

    def take(f, why):
        if f and f[1] not in seen and not in_eval(f[1]):
            seen.add(f[1])
            picked.append({"cls": f[0], "surface": f[1], "meaning": f[2], "tag": f[3], "why": why})
            return True
        return False
    if not skip_rendering:
        for x in residual(code, core, fns, QUOTA["residual"] * 2):
            if sum(p["why"].startswith("residual") for p in picked) >= QUOTA["residual"]:
                break
            take((x["cls"], x["surface"], x["meaning"], x["tag"]), x["why"])
    split, thin = split_and_audit(code, models, round_)
    history = collections.Counter()                       # (trigger, decision) -> dynamic rounds that asked it
    for p in INPUTS.glob(f"lg_dyn*_{code}.jsonl"):
        with open(p, encoding="utf-8") as _fh:
            whys = {json.loads(l).get("why", "").split(" (")[0] for l in _fh if l.strip()}
        history.update(whys)
    n_split = 0
    for kind, key, n in split:
        if history[f"split:{kind}:{key}"] >= MAX_SPLIT_ROUNDS:
            continue
        r = random.Random(f"{round_}:{code}:{kind}:{key}")
        k = 0
        for _ in range(PER_DECISION * 5):
            if k >= PER_DECISION or n_split >= QUOTA["split"]:
                break
            if take(form_for(r, kind, key), f"split:{kind}:{key} ({n:g} votes)"):
                k += 1
                n_split += 1
    n_audit = 0
    for kind, key, n in thin:
        if n_audit >= QUOTA["audit"]:
            break
        if history[f"audit:{kind}:{key}"] or n >= AUDIT_MAX_VOTES:
            continue
        r = random.Random(f"{round_}:{code}:audit:{kind}:{key}")
        for _ in range(10):
            if take(form_for(r, kind, key), f"audit:{kind}:{key} ({n:g} votes)"):
                n_audit += 1
                break
    words_asked = []
    if not skip_rendering:
        from eval.experiments.questionnaire.langgen import shapes as S
        from eval.experiments.questionnaire.langgen.answers import load
        d, _ = S.words(code, load(code, models))
        known = {json.loads(l)["surface"] for p in INPUTS.glob(f"lg_dyn*_{code}.jsonl") for l in open(p, encoding="utf-8")  # noqa: SIM115 - handle kept open or lazy (frozen study)
                 if l.strip() and json.loads(l).get("family") == "word"}
        cand = word_candidates(code, core)
        for w, ex in sorted(cand.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            if len(words_asked) >= QUOTA["word"]:
                break
            if w in known:
                continue
            words_asked.append({"word": w, "spans": len(ex), "prompt": word_prompt(lg, w, ex[0][0], ex[0][1], d)})
    records = []
    for k, x in enumerate(words_asked):
        q = {"fmt": f"D{round_}", "family": "word", "item": f"Y{round_}W{k:02d}", "surface": x["word"], "spans": x["spans"],
                 "why": f"word ({x['spans']} spans)", "prompt": x["prompt"], "max_tokens": 256}
        base = dict(q, set=f"lgd{round_}.{code}", pair=lg.pair, lang=code)
        records.append(dict(base, key=f"lg.{code}|D{round_}|{q['item']}", n=1, temperature=0.0))
        records.append(dict(base, key=f"lg.{code}|D{round_}|{q['item']}|s", n=3, temperature=0.8))
    picked += [{"cls": "word", "surface": x["word"], "why": f"word ({x['spans']} spans)"} for x in words_asked]
    for i, p in enumerate([p for p in picked if p["cls"] != "word"]):
        prompt = form_prompt(lg, p["cls"], p["surface"])
        if p["tag"] == "part":
            prompt = prompt.replace("?\n", "?" + PART_NUDGE.format(name=lg.name) + "\n", 1)
        q = {"fmt": f"D{round_}", "family": p["cls"], "item": f"Y{round_}{i:03d}", "surface": p["surface"], "meaning": p["meaning"],
                 "written": p["tag"], "why": p["why"], "prompt": prompt}
        base = dict(q, set=f"lgd{round_}.{code}", pair=lg.pair, lang=code)
        records.append(dict(base, key=f"lg.{code}|D{round_}|{q['item']}", n=1, temperature=0.0))
        records.append(dict(base, key=f"lg.{code}|D{round_}|{q['item']}|s", n=3, temperature=0.8))
    return picked, records


def _tagged_rows(code):
    """the language's tagged real text (gemma_v1 train: tokens, tags, langs), where it has any"""
    import gzip

    from shared.paths import GEMMA_V1
    if not Path(GEMMA_V1).exists():
        return
    with gzip.open(GEMMA_V1, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("pair") == f"{code}-en" and any(t in FACT_TAGS for t in r["tags"]):
                yield r


def _labels(r, code):
    out, prev = [], None
    for t, lg in zip(r["tags"], r.get("langs") or [code] * len(r["tags"])):
        lg = lg if lg in (code, "en") else code
        if t in FACT_TAGS:
            out.append(("I-" if prev == t else "B-") + f"{t}.{lg}")
            prev = t
        else:
            out.append(lg.upper())
            prev = None
    return out


def word_candidates(code, core, rows_max=6000, min_spans=2):
    """{word: [(span, sentence)]}: words the generated language leaves unread inside fact spans (asked half)"""
    from frontend.renderer.render import render
    lg = LANGS[code]
    numwords = {x for k in range(101) for x in core.cardinal(k).split()}
    seen = collections.defaultdict(list)
    for k, r in enumerate(_tagged_rows(code)):
        if k >= rows_max:
            break
        text = " ".join(r["tokens"])
        if held_out(text) or in_eval(text):
            continue
        tr = {}
        try:
            said = render(text, _labels(r, code), f"{code}-en", trace=tr)
        except Exception:  # noqa: BLE001, S112 - broad catch kept as in the run; error skipped as in the run
            continue
        toks = r["tokens"]
        for rec in tr.get("rendered", []):
            if rec.get("link") not in ("trim", "baseline"):
                continue
            span = " ".join(toks[rec["i"]:rec["j"]])
            for w in toks[rec["i"]:rec["j"]]:
                core_w = w.strip(".,!?;:()\"'“”‘’-")
                if (len(core_w) < 2 or re.search(r"\d", core_w) or core_w in numwords or core_w not in said
                        or not (lg.letters.search(core_w) or re.fullmatch(r"[a-z][a-z.']+", core_w))):
                    continue
                seen[core_w].append((span, text))
    from frontend.renderer.engine import engine
    E = engine()
    known = lambda w: any(E.lexicon_has(name, w) for name in E.lexicons)     # the rule book reads it somewhere already
    return {w: v for w, v in seen.items() if len({s for s, _ in v}) >= min_spans and not known(w)}


def word_prompt(lg, word, span, sentence, d):
    window = sentence if len(sentence) <= 220 else sentence[max(0, sentence.find(span) - 80):][:220]
    say = lambda k: d.get(k) or "(none)"
    return (f"You are helping build the speech front end of a {lg.pair_name} voice agent.\n"
            f'In a {lg.pair_name} message, the word "{word}" appears inside a written number expression, for example '
            f'"{span}" in: "{window}"\n'
            f'What is "{word}" there? Choose the best option:\n'
            f'A. the word for "from" in a range, the same as {say("sheet.range_to")}\n'
            f'B. the word that closes a range ("up to"), the same as {say("sheet.range_close")}\n'
            f'C. a spelling or form of the word for rupees, the same as {say("sheet.currency_major")}\n'
            f'D. a form of the word for thousand, the same as {say("sheet.thousand")}\n'
            f'E. a form of the word for lakh, the same as {say("sheet.lakh")}\n'
            f'F. a form of the word for crore, the same as {say("sheet.crore")}\n'
            f'G. a spelling or form of the word for o\'clock or hours, the same as {say("sheet.clock_word")}\n'
            "H. a unit of measurement or percent (litre, metre, kilogram, minutes, per cent ...)\n"
            "I. the name of a Latin letter (as in an abbreviation or a code)\n"
            "J. none of these (an ordinary word of the message)\n"
            'Answer with one JSON object only: {"answer": "<letter>"}')


def letter(text):
    m = re.search(r'"answer"\s*:\s*"?\s*([A-J])\b', text or "")
    if m:
        return m.group(1)
    m = re.fullmatch(r"\s*([A-J])[.)]?\s*", text or "")
    return m.group(1) if m else None


def word_decisions(code, models, run=None):
    """{written key: [words]} decided from the word questions of every dynamic round: one vote per model (its most
    common option over the greedy answer and the samples), decided at >= 2 models and twice the runner-up"""
    from shared.paths import OUTPUTS
    run = Path(run) if run else OUTPUTS / "questionnaire" / "answers"
    items = {}
    for p in sorted(INPUTS.glob(f"lg_dyn*_{code}.jsonl")):
        with open(p, encoding="utf-8") as _fh:
            for l in _fh:
                q = json.loads(l)
                if q.get("family") == "word" and q.get("n") == 1:
                    items[q["item"]] = q["surface"]
    votes = collections.defaultdict(collections.Counter)
    for m in models:
        f = run / m / "answers.jsonl"
        if not f.exists() or not items:
            continue
        per = collections.defaultdict(collections.Counter)
        with open(f, encoding="utf-8") as _fh:
            for l in _fh:
                x = json.loads(l)
                parts = x["key"].split("|")
                if len(parts) >= 3 and parts[0] == f"lg.{code}" and parts[2] in items:
                    for t in x["texts"]:
                        if (c := letter(t)):
                            per[parts[2]][c] += 1
        for item, c in per.items():
            votes[items[item]][c.most_common(1)[0][0]] += 1
    tags = word_tags(code, tuple(sorted(votes)))
    out = collections.defaultdict(list)
    for w, c in sorted(votes.items()):
        top = c.most_common(2)
        first, n = top[0]
        if not (n >= 2 and n >= 2 * (top[1][1] if len(top) > 1 else 0) and first in WORD_KEY):
            continue
        key, t = WORD_KEY[first], tags.get(w, collections.Counter())
        # the models' answer and the real text's tags must agree: a clock word mostly sits in time spans, a rupee word
        # in money spans (naal, 'day', answered as a clock word, is tagged a measure and is not added)
        if sum(t.values()) and sum(t[x] for x in KEY_TAGS[key]) * 2 > sum(t.values()):
            out[key].append(w)
    return dict(out)


@cache
def word_tags(code, words, rows_max=20000):
    """{word: Counter(tag)}: the tags the words carry inside fact spans of the language's tagged real text"""
    want, out = set(words), collections.defaultdict(collections.Counter)
    for k, r in enumerate(_tagged_rows(code)):
        if k >= rows_max:
            break
        for tok, tag in zip(r["tokens"], r["tags"]):
            w = tok.strip(".,!?;:()\"'“”‘’-")
            if w in want and tag != "PLAIN":
                out[w][tag] += 1
    return dict(out)


def dynamic_forms(code):
    """(prefix, forms) of every dynamic round asked for the language, for shapes.later_forms"""
    out = []
    for p in sorted(INPUTS.glob(f"lg_dyn*_{code}.jsonl")):
        with open(p, encoding="utf-8") as _fh:
            rows = [json.loads(l) for l in _fh if l.strip()]
        rows = [r for r in rows if r.get("n") == 1 and r.get("family") != "word"]
        if not rows:
            continue
        prefix = rows[0]["item"][:2]
        rows.sort(key=lambda r: r["item"])
        out.append((prefix, [(r["family"], r["surface"], r["meaning"], r["written"]) for r in rows]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--round", required=True, help="a letter: A, B, ...")
    ap.add_argument("--models", default=None, help="whose answers the decisions are read from (default: the build's)")
    ap.add_argument("--no-render", action="store_true", help="skip the residual trigger (a language with no real text)")
    ap.add_argument("--eval-file", action="append", default=[], help="another eval set's final.jsonl whose texts no "
                    "asked form may occur in (repeatable)")
    a = ap.parse_args()
    EXTRA_EVAL.extend(a.eval_file)
    eval_texts.cache_clear()
    from eval.experiments.questionnaire.langgen.answers import MODELS
    picked, records = build_round(a.lang, a.models.split(",") if a.models else MODELS, a.round, a.no_render)
    out = INPUTS / f"lg_dyn{a.round}_{a.lang}.jsonl"
    if not picked:
        print(f"{a.lang}: no trigger yields a form; the rounds stop")
        return
    out.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    why = collections.Counter(p["why"].split(":")[0] for p in picked)
    print(f"{a.lang}: {len(picked)} forms {dict(why)} -> {out}")
    for p in picked:
        print(f"   {p['why']:40} {p['surface']!r}")


if __name__ == "__main__":
    main()
