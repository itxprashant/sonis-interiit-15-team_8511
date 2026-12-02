"""Round 12's new classes, learned the same way for every language (ask.FORMS12D, ask.FORMS12M).

Durations written like a clock (3:45 hrs): each reading (answers and samples) as a template over the slots H (the
hours), M (the minutes) and Q (the hours as a quantity, 3:30 -> three and a half, where the core says it), the other
words literal. A template must say both values (H and M, or Q) and be mostly in the language's script. Decided per
minute class (15, 30, 45, any other) where >= 2 readings and 1.5 times the runner-up give one, else the template of
every form pooled, else (every counted template says both values) the pooled plurality. A duration is said with the
language's hour word (round 1's unit.hour: घंटे, மணிநேரம், గంటలు), not its clock word: a template with no word of the
hour unit's stem is a clock time read into the form (4:40 hrs as 'चार बजकर चालीस मिनट') and does not count.

Numbers in names (Pixel 7, Boeing 787, Augmentin 625): the number part of each reading is the language's own number
words (said as a whole number, in pairs, or digit by digit) or not (English number words, written in the script). Decided
apart for short numbers (one or two digits) and long ones (three or four): the language's words win only with >= 2
readings and 1.5 times the English ones (the margin every template decision takes, shapes.decided); else English,
the renderer's own convention.
"""
from __future__ import annotations

import collections

from eval.experiments.questionnaire.langgen import borrow as B
from eval.experiments.questionnaire.langgen import shapes as S
from eval.experiments.questionnaire.langgen.ask import FORMS12D, FORMS12M
from eval.experiments.questionnaire.langgen.spec import LANGS


def _mc(m):
    return str(m) if m in (15, 30, 45) else "x"


def durations(code, votes, core, w):
    """-> ({minute class or 'all': template}, report)"""
    lg = LANGS[code]
    unit = (w.get("unit.hour") or "").replace(" ", "")
    stem = unit[:max(2, len(unit) - 3)]

    def hour_word(t):
        return not unit or any(not x.startswith("{") and len(x) >= 2 and (x.startswith(stem) or unit.startswith(x))
                               for x in t)
    by, pooled = collections.defaultdict(collections.Counter), collections.Counter()
    for i, (_cls, _surface, m, _tag) in enumerate(FORMS12D):
        h, mm = m["h"], m["m"]
        slots = {"H": [core.cardinal(h)], "M": [core.cardinal(mm)]}
        if h == 1 and w.get("_attr1"):
            slots["H"].append(w["_attr1"])                    # one as said before a noun (ஒரு மணி)
        if mm in (15, 30, 45):
            slots["Q"] = [core.quantity(h + mm / 60)]
        for v in votes.get(f"CD{i:03d}", []):
            for txt in [v.main] + v.samples:
                if not txt or lg.share(txt) < 0.8:
                    continue
                t = S.template(txt, slots)
                if not ({"{H}", "{M}"} <= set(t) or "{Q}" in t) or sum(x in ("{H}", "{M}") for x in t) > 2:
                    continue
                if not hour_word(t):
                    continue
                by[_mc(mm)][t] += 1
                pooled[t] += 1
    out = {mc: S.decided(c) for mc, c in by.items()}
    out = {mc: t for mc, t in out.items() if t}
    general = S.decided(pooled) or (pooled.most_common(1)[0][0] if pooled and pooled.most_common(1)[0][1] >= 2 else None)
    if general:
        out["all"] = general
    return out, {"by": {mc: c.most_common(3) for mc, c in by.items()}, "pooled": pooled.most_common(3)}


def _families(core, n):
    """the language's own readings of the number string n, by family"""
    v = int(n)
    fam = {"whole": core.cardinal(v), "digits": " ".join(core.NUM[int(d)] for d in n)}
    if len(n) >= 3 and v % 100:
        fam["pairs"] = f"{core.cardinal(v // 100)} {core.cardinal(v % 100)}"
    elif len(n) == 4 and v % 100 == 0 and core.cardinal(100).split():
        fam["pairs"] = f"{core.cardinal(v // 100)} {core.cardinal(100).split()[-1]}"   # 1100: eleven hundred
    return fam


def names(code, votes, core):
    """-> ({'short' / 'long': 'en' or a family}, report)"""
    lg = LANGS[code]
    numwords = {x for k in range(101) for x in core.cardinal(k).split()}
    count = {"short": collections.Counter(), "long": collections.Counter()}
    for i, (_cls, _surface, m, _tag) in enumerate(FORMS12M):
        n = m["n"]
        size = "short" if len(n) <= 2 else "long"
        fam = _families(core, n)
        for v in votes.get(f"CM{i:03d}", []):
            for txt in [v.main] + v.samples:
                if not txt or lg.share(txt) < 0.5:
                    continue
                toks = txt.split()
                got = None
                for name in ("pairs", "whole", "digits"):            # the longest match first: pairs hold a whole number
                    f = fam.get(name, "").split()
                    if f and any(toks[j:j + len(f)] == f or S.close(toks[j:j + len(f)], f)
                                 for j in range(len(toks) - len(f) + 1)):
                        got = name
                        break
                if got is None:
                    got = "other" if any(t in numwords for t in toks) else "en"
                count[size][got] += 1
    out = {}
    for size, c in count.items():
        native = {k: n for k, n in c.items() if k in ("whole", "pairs", "digits")}
        best = max(native.items(), key=lambda kv: kv[1]) if native else (None, 0)
        own = "native" if best[1] >= 2 and sum(native.values()) >= 1.5 * c["en"] else "en"
        own = B.decide(code, f"names.{size}", {"native": sum(native.values()), "en": c["en"]}, own)
        out[size] = best[0] if own == "native" and best[1] >= 2 else "en"   # a family the language's own answers show
    return out, {size: dict(c) for size, c in count.items()}
