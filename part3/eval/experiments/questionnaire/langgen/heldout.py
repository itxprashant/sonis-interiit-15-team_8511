"""Reference-free held-out check of a generated language: designed forms with values never asked (seeded), each
rendered as one tagged span by the generated language (run with RIME_RENDERER_RULES=<its rules root>). Counts: no digit
left, >= 80% of the letters in the language's script, not handed to English, the currency kept (rupees for ₹, never for
$ € £) and the value said (the generated core's
reading of each number in the form appears in the reading: its cardinal, or for a day its ordinal or day form).

    RIME_RENDERER_RULES=outputs/questionnaire/langgen/rules_kn python -m eval.experiments.questionnaire.langgen.heldout --lang kn
"""
from __future__ import annotations

import argparse
import collections
import importlib
import random
import re

from eval.experiments.questionnaire.langgen.spec import LANGS

DIGIT = re.compile(r"[0-9]")


def forms(seed=7):
    r = random.Random(seed)
    out = []
    for _ in range(12):
        h, m = r.randint(1, 12), r.choice([0, 5, 10, 20, 25, 35, 40, 50, 55])
        out.append(("DATETIME", f"{h}:{m:02d} {r.choice(['am', 'pm'])}", [h, m] if m else [h]))
        v = r.choice([r.randint(11, 999), r.randint(1001, 99999), r.randint(100001, 9999999)])
        out.append(("MONEY", f"₹{v:,}", [v]))
        d, mo = r.randint(2, 28), r.randint(1, 12)
        out.append(("DATETIME", f"{d} {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][mo - 1]}", [d]))
        a = r.randint(2, 40)
        out.append(("RANGE", f"{a}-{a + r.randint(2, 9)} days", [a]))
        out.append(("MEASURE", f"{r.randint(2, 95)}%", []))
        out.append(("PHONE", " ".join(str(r.randint(10000, 99999)) for _ in range(2)), []))
    for v, sc in ((3.5, "lakh"), (12, "lakh"), (1.5, "crore")):  # scaled rupee amounts: the rupees said too
        out.append(("MONEY", f"₹{v:g} {sc}", [int(v)] if float(v).is_integer() else []))
    for sym in ("$", "€", "£"):                                   # foreign amounts: never said as rupees
        v = r.randint(2, 999)
        out.append(("MONEY", f"{sym}{v}", [v]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    a = ap.parse_args()
    from frontend.planner import render
    from frontend.renderer.render import detag
    lg = LANGS[a.lang]
    core = importlib.import_module(f"frontend.questionnaire.generated.{a.lang}_core")
    fns = importlib.import_module(f"frontend.questionnaire.generated.{a.lang}_functions")

    def forms_of(v):                 # a day may be said as the cardinal, the ordinal or the language's day form
        return {core.cardinal(v), core.ordinal(v), *([fns.lg_dayform(v)] if hasattr(fns, "lg_dayform") else [])}
    st = collections.Counter()
    ex = []
    for cls, s, values in forms():
        labels = [f"{'B' if i == 0 else 'I'}-{cls}.{a.lang}" for i in range(len(s.split()))]
        said = detag(render(s, labels, f"{a.lang}-en", v14=True))
        st["n"] += 1
        st["no digit"] += not DIGIT.search(said)
        st["script"] += lg.share(said) >= 0.8
        st["value"] += all(any(x in said for x in forms_of(v)) for v in values)
        if cls == "MONEY":                                        # the currency kept: rupees for ₹, never for $ € £
            rupee = (fns.WORDS.get("sheet.currency_major") or "")[:4]
            st["money"] += 1
            st["currency"] += bool(rupee) and ((rupee in said) == s.startswith("₹"))
        if len(ex) < 6 and cls in ("MONEY", "DATETIME"):
            ex.append((s, said))
    # marks: a marked value is not said as the plain value (the mark's words are added, the value kept)
    rng = random.Random(11)
    for sym in (">", "<", "~", "±"):
        v = rng.randint(2, 999)
        plain = f"₹{v * 10:,}" if sym != "±" else f"{v % 50 + 1}%"
        marked = f"{sym}{plain}"
        cls = "MONEY" if sym != "±" else "MEASURE"
        p_ = detag(render(plain, [f"B-{cls}.{a.lang}"], f"{a.lang}-en", v14=True))
        m_ = detag(render(marked, [f"B-{cls}.{a.lang}"], f"{a.lang}-en", v14=True))
        st["marks"] += 1
        st["mark kept"] += m_ != p_ and p_ in m_
    n = st["n"]
    print(f"{a.lang}: {n} held-out forms: no digit left {100 * st['no digit'] / n:.0f}%, script >= 0.8 "
          f"{100 * st['script'] / n:.0f}%, value said {100 * st['value'] / n:.0f}%, currency kept "
          f"{100 * st['currency'] / max(1, st['money']):.0f}%, mark kept {st['mark kept']}/{st['marks']}")
    for s, said in ex:
        print(f"   {s!r:18} -> {said}")


if __name__ == "__main__":
    main()
