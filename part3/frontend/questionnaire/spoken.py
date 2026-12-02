"""Spoken side: align an answer's reading to number atoms, copies of written words and literal words; learn an ordered
case list (decision list) per family and reading language.

Template items: ("atom", name, arg) | ("copy", k) (the k-th written word) | ("lit", word).
"""
from __future__ import annotations

import unicodedata

from frontend.questionnaire.core import (
    ATOMS,
    atom_outputs,
    category,
    complexity,
    conjunctions,
    number_words,
)


def words(text: str) -> list[str]:
    s = unicodedata.normalize("NFC", text).lower()
    s = "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in s)
    return s.split()


COST = {"atom": 1.0, "copy": 1.0, "lit": 2.0, "numlit": 6.0}


def alignments(family, lang, d, written_words, spoken, limit=48):
    """All minimum-cost segmentations of the spoken words into template items, plus the cost and whether a number word
    stayed unexplained."""
    sw = words(spoken)
    if not sw:
        return [], None, True
    cands = []
    for (a, arg), out in atom_outputs(family, lang, d).items():
        cands.append((("atom", a, arg), words(out)))
    for k, w in enumerate(written_words):
        ww = words(w)
        if ww:
            cands.append((("copy", k), ww))
    nums = number_words(lang)
    n = len(sw)
    best = [None] * (n + 1)
    best[0] = (0.0, [()])
    for i in range(n):
        if best[i] is None:
            continue
        c0, paths = best[i]
        steps = []
        for item, ow in cands:
            if sw[i:i + len(ow)] == ow:
                steps.append((len(ow), item, COST[item[0]]))
        w = sw[i]
        steps.append((1, ("lit", w), COST["numlit"] if w in nums else COST["lit"]))
        for L, item, c in steps:
            j, cj = i + L, c0 + c
            new = [p + (item,) for p in paths]
            if best[j] is None or cj < best[j][0] - 1e-9:
                best[j] = (cj, new[:limit])
            elif abs(cj - best[j][0]) < 1e-9:
                best[j] = (cj, (best[j][1] + new)[:limit])
    cost, paths = best[n]
    unexplained = any(it[0] == "lit" and it[1] in nums for it in paths[0])
    return paths, cost, unexplained


def produce(template, family, lang, d, written_words):
    out = []
    for it in template:
        if it[0] == "lit":
            out.append(it[1])
        elif it[0] == "copy":
            if it[1] >= len(written_words):
                return None
            out.append(written_words[it[1]])
        else:
            r = ATOMS[it[1]](lang, d.get(it[2]))
            if not r:
                return None
            out.append(r)
    return " ".join(out)


def learn_cases(family, lang, examples, min_precision=1.0, min_support=1, written_tests=True):
    """examples: [(answer id, derived, written words, spoken)] -> (cases [(predicate, template, support ids, envelope)],
    unused ids).

    Greedy decision list: at each step take the (predicate, template) that reproduces the most remaining examples with
    no (or few) wrong ones among the examples the predicate selects; a template that fits all remaining examples becomes
    the default case. Candidate templates are every minimal alignment of every example."""
    preds = conjunctions(family)
    if not written_tests:      # a target that sees only the value (a rulebook reader) cannot test the written words
        preds = {p: fn for p, fn in preds.items() if "nw" not in p}
    examples = [(i, dict(d, nw=len(ww)), ww, sp) for i, d, ww, sp in examples]
    temps = set()
    for _, d, ww, sp in examples:
        paths, _, _ = alignments(family, lang, d, ww, sp)
        temps.update(paths)
    temps = sorted(temps, key=lambda t: (sum(1 for x in t if x[0] == "lit"), len(t), str(t)))
    target = [" ".join(words(sp)) for _, _, _, sp in examples]
    ok = {t: [produce(t, family, lang, d, ww) == target[i] for i, (_, d, ww, _) in enumerate(examples)] for t in temps}
    holds = {p: [fn(d) for _, d, _, _ in examples] for p, fn in preds.items()}
    remaining = set(range(len(examples)))
    cases = []
    while remaining:
        best = None
        for t in temps:
            okt = ok[t]
            for p, hp in holds.items():
                sel = [i for i in remaining if hp[i]]
                if not sel:
                    continue
                pos = sum(okt[i] for i in sel)
                if pos < min_support or pos / len(sel) < min_precision:
                    continue
                key = (pos, -complexity(p), -sum(1 for x in t if x[0] == "lit"))
                if best is None or key > best[0]:
                    best = (key, p, t, sel)
        if best is None:
            break
        _, p, t, sel = best
        sup = [i for i in sel if ok[t][i]]
        env = {}
        for i in sup:
            for k, v in category(family, examples[i][1]):
                env.setdefault(k, set()).add(v)
        cases.append((p, t, [examples[i][0] for i in sup], env))
        remaining -= set(sel)
        if p == "true":
            break
    return cases, [examples[i][0] for i in sorted(remaining)]


def template_text(t) -> str:
    out = []
    for it in t:
        out.append(it[1] if it[0] == "lit" else (f"copy({it[1]})" if it[0] == "copy" else f"{it[1]}({it[2]})"))
    return " ".join(out)
