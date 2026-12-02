"""Marks before a value (>₹50,000 more than, <5 km less than, ~₹2,500 about, ±2% plus or minus): the words a language
puts before and after the value, from the answers to round 10 (ask.FORMS10), the same way for every language.

In each answer (greedy and samples) the value's reading is found (the core's cardinal, as written or one spelling apart),
the unit or currency word after it is stepped over (with an ending: ரூபாய்க்கு), and the words before and after are the
mark's words: पचास हज़ार रुपये से ज़्यादा -> ('', 'से ज़्यादा'). The words before and after are decided apart: a
phrase counts when >= 2 readings give it and >= 2 forms with different values show it (a unit word said in another
spelling, పర్సెంట్, is not the mark's); the most given wins, a tie goes to the phrase the language's real text uses more
(से ज़्यादा / से अधिक). An undecided mark is said with English words, never dropped (dropping it changes the value).
"""
from __future__ import annotations

import collections

from eval.experiments.questionnaire.langgen.ask import FORMS10
from eval.experiments.questionnaire.langgen.spec import LANGS

ENGLISH = {"gt": ("more than", ""), "lt": ("less than", ""), "approx": ("about", ""), "plus_minus": ("plus minus", "")}
UNIT_KEY = {"amount": "sheet.currency_major", "percent": "sheet.percent", "km": "unit.km", "hour": "unit.hour",
            "kg": "unit.kg"}


def _find(tokens, num):
    """index of the value's reading in the tokens (as written, or each word one spelling apart), or None"""
    from eval.experiments.questionnaire.langgen.shapes import close
    for i in range(len(tokens) - len(num) + 1):
        if tokens[i:i + len(num)] == num or close(tokens[i:i + len(num)], num):
            return i
    return None


def learn(code, votes, core, words):
    lg = LANGS[code]
    from eval.experiments.questionnaire.langgen.corpus import phrases
    side = {0: collections.defaultdict(collections.Counter), 1: collections.defaultdict(collections.Counter)}
    seen = {0: collections.defaultdict(lambda: collections.defaultdict(set)),
            1: collections.defaultdict(lambda: collections.defaultdict(set))}
    for i, (_cls, _surface, m, _tag) in enumerate(FORMS10):
        num = core.cardinal(m["v"]).split()
        unit = words.get(UNIT_KEY.get(m["inner"], ""), "") or ""
        stem = unit[:max(3, len(unit) - 2)] if unit else None
        for v in votes.get(f"CA{i:03d}", []):
            for txt in [v.main] + v.samples:
                toks = (txt or "").split()
                if not toks or lg.share(" ".join(toks)) < 0.5:
                    continue
                k = _find(toks, num)
                if k is None:
                    continue
                pre = [t for t in toks[:k] if not (stem and t.startswith(stem))]   # a currency word said first
                j = k + len(num)
                while j < len(toks) and stem and toks[j].startswith(stem):
                    j += 1
                for s_, words_ in ((0, pre), (1, toks[j:])):
                    phrase = " ".join(words_)
                    side[s_][m["mark"]][phrase] += 1
                    seen[s_][m["mark"]][phrase].add(i)
    prior = phrases(code)
    out, report = {}, {}
    for mark in {mk for s_ in side for mk in side[s_]}:
        got = []
        for s_ in (0, 1):
            cc = side[s_][mark]
            # a mark's words do not depend on the value: a phrase counts when >= 2 forms (different values) show it
            ok = [(ph, n) for ph, n in cc.items() if n >= 2 and (not ph or len(seen[s_][mark][ph]) >= 2)]
            ok.sort(key=lambda x: (-x[1], -prior[x[0]] if x[0] else 0))
            best = ok[0][0] if ok and (len(ok) < 2 or ok[0][1] > ok[1][1] or prior[ok[0][0]] > prior[ok[1][0]]) else ""
            got.append(best)
        report[mark] = (tuple(got), {s_: side[s_][mark].most_common(3) for s_ in (0, 1)})
        if any(got):
            out[mark] = tuple(got)
    return out, report
