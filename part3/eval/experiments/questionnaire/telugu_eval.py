"""Telugu without a gold set: render forms through the generated Telugu rules and check what can be checked without a
reference; write a native review sheet for the rest.

    python -m eval.experiments.questionnaire.telugu_eval --models sarvam,gemma4_e4b,qwen27b

Inputs: the 65 designed probes and the Telugu-English written forms the models proposed (the "forms" answers, union).
Per form: the rendered reading, whether a generated Telugu case read it or a reader fell back to English, and checks:
    script     no digit left; share of letters in Telugu script
    value      the Telugu number words of the reading, parsed back with the generated number table (its inverse),
               give the written value(s): the hour and minutes of a time, the amount (x scale) of money
    agree      the reading equals the approved answer of at least one model (probes only)
Writes outputs/questionnaire/telugu_review.csv for a native speaker: form, reading, each model's answer, verdict.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
from decimal import Decimal

from eval.experiments.questionnaire.probes import PROBES
from eval.experiments.questionnaire.prompts import parse
from eval.experiments.questionnaire.telugu import norm, spoken_of, te_answers
from shared.paths import OUTPUTS

TE_LETTER = re.compile(r"[ఀ-౿]")


def inverse():
    """Telugu word -> value (0-100, scale forms -> multiplier, x.5 idioms)."""
    from frontend.common.reading.verbalisers import telugu as T
    words = {}
    for n, w in T.NUM.items():
        if len(w.split()) == 1:
            words[w] = ("n", n)
    size = {"hundred": 100, "thousand": 1000, "lakh": 10 ** 5, "crore": 10 ** 7}
    for (name, _count, _pos), w in T.FORMS.items():
        toks = w.split()
        words[toks[-1]] = ("scale", size[name])
    for x, w in T.HALF.items():
        words[w] = ("n", Decimal(x) + Decimal("0.5"))
    if getattr(T, "HUNDRED_FOLLOWED", None):     # 100 before a scale or rupee word (వంద కోట్ల)
        words.setdefault(T.HUNDRED_FOLLOWED, ("scale", 100))
    for n in range(1, 101):                       # one-word ordinals of the core (రెండవ): their number
        o = T.ordinal(n) if hasattr(T, "ordinal") else None
        if o and o != T.cardinal(n) and len(o.split()) == 1:
            words.setdefault(o, ("n", n))
        w = T.cardinal(n)                         # the ending-rule form too (ఒకటవ, used inside 21st)
        for end, new in getattr(T, "ORD", {}).items():
            if len(w.split()) == 1 and w.endswith(end):
                words.setdefault(w[:len(w) - len(end)] + new, ("n", n))
    # the Telugu scale words the answers added to the rulebook's scale table (కోట్ల, లక్షలు ...): a reader template says
    # them, the generated number core may not have that form
    from pathlib import Path
    data = Path(__file__).resolve().parents[3] / "frontend" / "data" / "scale_words.tsv"
    with open(data, encoding="utf-8") as _fh:
        for line in _fh:
            f = line.rstrip("\n").split("\t")
            if len(f) >= 2 and f[1].isdigit() and TE_LETTER.match(f[0]) and f[0] not in words:
                words[f[0]] = ("scale", int(f[1]))
    return words, T.POINT


def read_value(text, inv, point):
    """Indian-system parse of a Telugu reading: numbers in the order they are said (a list of values)."""
    vals, cur, group, top = [], Decimal(0), Decimal(0), 0
    started = False
    toks = text.split()
    i = 0
    while i < len(toks):
        w = toks[i]
        if w == point and started and i + 1 < len(toks):
            frac = ""
            j = i + 1
            while j < len(toks) and inv.get(toks[j], ("x",))[0] == "n" and isinstance(inv[toks[j]][1], int) \
                    and inv[toks[j]][1] < 10:
                frac += str(inv[toks[j]][1])
                j += 1
            if frac:
                group += Decimal("0." + frac)
                i = j
                continue
        hit = inv.get(w)
        if hit is None:
            if started:
                vals.append(cur + group)
                cur, group, started, top = Decimal(0), Decimal(0), False, 0
            i += 1
            continue
        kind, v = hit
        if kind == "n" and started and group and group % 10 != 0 and isinstance(v, int) and v < 10:
            vals.append(cur + group)            # two unit words in a row are two numbers (4-1 said four one; a code's digits)
            cur, group, top = Decimal(0), Decimal(0), 0
        elif kind == "n" and started and group and group % 100 != 0 and v >= 10:
            vals.append(cur + group)            # a tens word after a number that is not a round hundred starts a new
            cur, group, top = Decimal(0), Decimal(0), 0     # number: 2:45 two forty-five, 12:30 twelve thirty
        started = True
        if kind == "n":
            group += v
        else:
            if v == 100:
                group = (group or 1) * 100
            elif cur and v > top:               # a larger scale multiplies all said so far (1,500 crore: one thousand
                cur = (cur + group) * v         # five hundred crore), a smaller one adds (one lakh twenty thousand)
                group = Decimal(0)
            else:
                cur += (group or 1) * v
                group = Decimal(0)
            top = max(top, v) if v != 100 else top
        i += 1
    if started:
        vals.append(cur + group)
    return vals


def telugu_scales():
    """Stems of the generated scale words -> multiplier (లక్ష / లక్షల / లక్షలు -> 10^5 ...)."""
    from frontend.common.reading.verbalisers import telugu as T
    size = {"hundred": 100, "thousand": 1000, "lakh": 10 ** 5, "crore": 10 ** 7}
    out = {}
    for (name, _count, _pos), w in T.FORMS.items():
        if name in ("lakh", "crore", "thousand"):
            out[w.split()[-1][:3]] = size[name]
    return out


def written_values(family, surface):
    s = surface.lower().replace(",", "")
    if family == "amount":
        m = re.search(r"(\d+(?:\.\d+)?)\s*([ఀ-౿]+)", s)
        if m:
            mult = telugu_scales().get(m.group(2)[:3])
            if mult:
                return [Decimal(m.group(1)) * mult]
    if family == "time":
        dur = re.match(r"^\s*([\d,]+(?:\.\d)?)\s*[ఀ-౿]", s)      # one decimal digit at most (2.43 is a clock time)
        if dur:                                          # a duration (200 గంటలు, 1.5 గంటలు): the number itself
            n = Decimal(dur.group(1).replace(",", ""))
            if n > 24 or n != int(n):
                return [n]
        m = re.search(r"(\d{1,2})(?:[:.](\d{2}))?", s)
        if not m:
            return []
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        return [Decimal(h % 12 or 12) if "pm" in s or "am" in s else Decimal(h)] + ([Decimal(mi)] if mi else [])
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if not m:
        return []
    v = Decimal(m.group(1))
    for word, mult in (("crore", 10 ** 7), ("cr", 10 ** 7), ("lakh", 10 ** 5), ("lac", 10 ** 5), ("l", 10 ** 5),
                       ("k", 1000), ("million", 10 ** 6)):
        if re.search(rf"\d\s*{word}s?\b", s):           # lakhs, crores
            return [v * mult]
    return [v]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="outputs/questionnaire/answers")
    p.add_argument("--models", required=True)
    p.add_argument("--heldout", type=int, default=300, help="held-out (and dev) Naamapadam forms to render (most frequent)")
    p.add_argument("--set", default="all", choices=("dev", "heldout", "all"), help="real-text forms: dev, held-out or both")
    p.add_argument("--forms", default="outputs/questionnaire/telugu_naamapadam_forms.jsonl")
    p.add_argument("--out", default=None, help="review sheet path (default outputs/questionnaire/telugu_review.csv)")
    a = p.parse_args()
    from eval.experiments.questionnaire import te_render as R
    models = a.models.split(",")
    inv, point = inverse()
    forms = []
    for fam, fn in PROBES.items():
        for k, s in enumerate(fn()):
            forms.append({"src": "probe", "family": fam, "surface": s, "item": f"te.{fam}.p{k:02d}"})
    seen = set()
    for m in models:
        g, _ = te_answers(a.run, m)
        for fam in ("time", "amount"):
            obj = parse(g.get(f"te|forms|te.forms.{fam}", "")) or {}
            for s in obj.get("forms") or []:
                if isinstance(s, str) and re.search(r"\d", s) and len(s) <= 40 and s.lower() not in seen:
                    seen.add(s.lower())
                    forms.append({"src": "proposed:" + m, "family": fam, "surface": s.strip(), "item": None})
    # amount forms count only when they write a rupee word: the common prefix of the agreed rupee words (రూపాయ); three
    # letters (రూప) also take design, form and made, which no money reading can be right for
    from eval.experiments.questionnaire.telugu_realtext import (
        common_prefix,
        currency_words,
    )
    cur_stem = common_prefix(currency_words(models, a.run))
    # dev: unasked forms of round 3's asked half (for diagnosis); held-out: the other half, never asked (for scoring)
    if a.set in ("dev", "all"):
        from eval.experiments.questionnaire.telugu import dev_forms
        for r in dev_forms(models, a.run, a.forms, a.heldout, cur_stem):
            forms.append({"src": "dev", "family": r["family"], "surface": r["surface"], "item": None})
    from eval.experiments.questionnaire.telugu import ROUND3
    held = ROUND3.with_name("telugu_heldout_forms.jsonl")
    if held.exists() and a.set in ("heldout", "all"):
        with open(held, encoding="utf-8") as _fh:
            hs = sorted((json.loads(l) for l in _fh), key=lambda r: -r["count"])
        # money only when the form writes a currency word (stem of the models' agreed word for rupees); without a
        # Telugu tagger a scaled number may be a head-count (10 లక్షల మంది), which a MONEY reading would misread
        from eval.experiments.questionnaire.telugu_rules import sheet_answers
        hs = [r for r in hs if r["family"] == "time" or (cur_stem and cur_stem in r["surface"])]
        for r in hs[:a.heldout]:
            forms.append({"src": "heldout", "family": r["family"], "surface": r["surface"], "item": None})
    # unseen values: every form again with other numbers (same written shape), never asked about
    def vary(surface, family):
        def rep(m):
            d = m.group()                      # the first number only (the hour of a time; a minute stays)
            v = int(d)
            if family == "time":
                nv = v % 12 + 1 if v <= 12 else (v + 3 if v + 3 < 24 else v - 5)   # stay a valid hour
                return str(nv).zfill(len(d))
            nv = (v * 7 + 3) % (10 ** len(d)) if len(d) > 1 else (v % 9) + 1
            return str(nv).zfill(len(d)) if d.startswith("0") else str(max(nv, 1))
        out = re.sub(r"\d+", rep, surface, count=1)
        return out if out != surface else None
    for f in [f for f in forms if f["src"] not in ("heldout", "dev")]:
        v = vary(f["surface"], f["family"])
        if v:
            forms.append({"src": "unseen:" + f["src"].split(":")[0], "family": f["family"], "surface": v, "item": None})
    answers = {m: te_answers(a.run, m)[0] for m in models}
    # clean: the reading does not repeat the unit word (the stem of the models' agreed word for rupees / for the clock
    # word) more often than the written form has it, or more than once when the form has none: a parse that stops at
    # the digits leaves the written word after a reading that already says it (400 rupees + crore rupees)
    from eval.experiments.questionnaire.telugu_rules import sheet_answers
    sh = sheet_answers(models, a.run)
    stem = {"amount": (sh.get("currency_major", (None,))[0] or "")[:3], "time": (sh.get("clock_word", (None,))[0] or "")[:3]}

    def n_stem(text, fam):
        return sum(1 for w in text.split() if stem[fam] and w.startswith(stem[fam]))

    rows, stats = [], collections.defaultdict(collections.Counter)
    for f in forms:
        tag = "DATETIME" if f["family"] == "time" else "MONEY"
        labels = [f"{'B' if i == 0 else 'I'}-{tag}.te" for i in range(len(f["surface"].split()))]
        t = {}
        try:
            out = R.render(f["surface"], labels, "te-en", trace=t)
        except Exception as e:  # noqa: BLE001 - broad catch kept as in the run
            out = f"ERROR {type(e).__name__}"
        ids = [i for x in t.get("rendered", []) for i in (x.get("rules") or [])]
        eng = any(i.startswith("en.") for i in ids)      # the generated reader's last case hands the value to English
        gen = any(re.match(r"te\.(?:[A-Z]+\.)?(time|time_core|clock|amount|number)#\d+$", i) for i in ids) and not eng
        letters = [c for c in out if c.isalpha()]
        te_share = sum(bool(TE_LETTER.match(c)) for c in letters) / len(letters) if letters else 0
        want = written_values(f["family"], f["surface"])
        got = read_value(out, inv, point)
        value_ok = bool(want) and got[:len(want)] == want
        if not value_ok and len(want) == 1 and want[0] != int(want[0]) and f["family"] == "amount":   # rupees and paise
            r_, p_ = divmod(want[0] * 100, 100)
            value_ok = got[:2] == [Decimal(int(r_)), Decimal(int(p_))] or (not r_ and got[:1] == [Decimal(int(p_))])
        clean = n_stem(out, f["family"]) <= max(1, n_stem(f["surface"], f["family"]))
        model_ans = {}
        if f["item"]:
            for m in models:
                model_ans[m] = norm(spoken_of(answers[m].get(f"te|P|{f['item']}", ""))[0] or "")
        agree = any(norm(out) == v for v in model_ans.values() if v)
        key = f["src"].split(":")[0]
        st = stats[(key, f["family"])]
        st["n"] += 1
        st["telugu case"] += gen
        st["english fallback"] += eng and not gen
        st["no digit"] += not re.search(r"\d", out)
        st["telugu script >= 0.8"] += te_share >= 0.8
        st["value kept"] += value_ok
        st["value kept | te"] += value_ok and gen
        st["clean"] += clean
        st["value kept & clean"] += value_ok and clean
        st["kept & clean | te"] += value_ok and clean and gen
        st["agrees with a model"] += agree
        rows.append(dict(src=f["src"], family=f["family"], written=f["surface"], reading=out, read_by="te" if gen else
                         ("en" if eng else "other"), value_ok=value_ok, clean=clean, **{f"answer_{m}": model_ans.get(m, "") for m in models},
                         verdict="", better_reading=""))
    for (src, fam), st in sorted(stats.items()):
        n = st["n"]
        te = st["telugu case"]
        print(f"{src:9s} {fam:6s} n={n:3d} " + "  ".join(f"{k} {100*v/n:.0f}%" for k, v in st.items()
                                                       if k not in ("n", "value kept | te", "kept & clean | te"))
              + f"  value kept among Telugu-read {st['value kept | te']}/{te}, kept & clean {st['kept & clean | te']}/{te}")
    path = a.out or OUTPUTS / "questionnaire" / "telugu_review.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("review sheet:", path, len(rows), "rows")
    for r in rows[:6] + [r for r in rows if r["src"] != "probe"][:10]:
        print(f"   {r['written']!r:22} -> {r['reading']!r:50} [{r['read_by']}, value {'ok' if r['value_ok'] else 'X'}]")


if __name__ == "__main__":
    main()
