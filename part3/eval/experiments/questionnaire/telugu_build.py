"""Build Telugu rulebook pieces from the questionnaire's answers (no hand rules, no gold).

    python -m eval.experiments.questionnaire.telugu_build --models sarvam,gemma4_e4b,qwen27b

1. Majority answers across models (ties: the answer with the higher self-consistency).
2. A number core, ``frontend/common/reading/verbalisers/telugu.py`` (generated): the 0-100 table; for hundred, thousand,
   lakh and crore the forms said for a count of one and of more, final (nothing follows) and combining (more follows),
   induced from the composite answers by peeling the known words off each answer; x.5 idioms; the decimal reading.
   Checked by composing every composite and comparing with its majority answer.
3. ``rules/te/language.star`` words from the decision-sheet answers.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

from eval.experiments.questionnaire.telugu import (
    norm,
    spoken_of,
    te_answers,
)

ROOT = Path(__file__).resolve().parents[3]
SCALES = [("crore", 10 ** 7), ("lakh", 10 ** 5), ("thousand", 1000), ("hundred", 100)]


def majority(models, run, kind_prefix):
    """item -> (majority spoken, votes, per-model answers)."""
    per = collections.defaultdict(dict)
    sc = collections.defaultdict(dict)
    for m in models:
        g, s = te_answers(run, m)
        for key, text in g.items():
            if not key.startswith(kind_prefix):
                continue
            item = key.split("|")[2]
            sp, _alts = spoken_of(text)
            per[item][m] = norm(sp) if sp else None
            ss = [norm(spoken_of(t)[0] or "") for t in s.get(key, [])]
            sc[item][m] = sum(x == per[item][m] for x in ss) / len(ss) if ss else 0
    out = {}
    for item, vals in per.items():
        c = collections.Counter(v for v in vals.values() if v)
        if not c:
            continue
        best = max(c.items(), key=lambda kv: (kv[1], max(sc[item].get(m, 0) for m, v in vals.items() if v == kv[0])))
        out[item] = (best[0], best[1], vals)
    return out


def answers_by_model(models, run, prefix):
    """item -> list of (model, spoken, self-consistency) for every model."""
    out = collections.defaultdict(list)
    for m in models:
        g, s = te_answers(run, m)
        for key, text in g.items():
            if key.startswith(prefix):
                sp = norm(spoken_of(text)[0] or "")
                ss = [norm(spoken_of(t)[0] or "") for t in s.get(key, [])]
                out[key.split("|")[2]].append((m, sp, sum(x == sp for x in ss) / len(ss) if ss else 0))
    return out


def repair_tens(num, by_model):
    """Tens consistency: the word for t*10 is also the first word of the answers for t*10+1 ... t*10+9. Every such
    answer votes (weight 1 + its self-consistency). Two structural constraints, no reference: a tens word is not a word
    of 0-19, and each decade gets a different word (assigned jointly, strongest vote first). Then each x0-x9 entry is
    kept if it equals tens (+ unit), else taken from an answer that does, else constructed (flagged)."""
    units = {num.get(u) for u in range(20)}
    votes = {}
    for t in range(2, 10):
        v = collections.Counter()
        for u in range(10):
            for _m, sp, sc in by_model.get(f"te.num.{t * 10 + u}", []):
                toks = sp.split()
                if toks and ((u == 0 and len(toks) == 1) or (u > 0 and len(toks) == 2)) and toks[0] not in units:
                    v[toks[0]] += 1 + sc
        votes[t] = v
    # the composites vote too: the rest below 100 is said last (250 -> ... యాభై), its tens word at -1 or -2
    for key, rows in by_model.items():
        n = int(key.split(".")[-1])
        r = n % 100
        if n <= 100 or r < 20:
            continue
        for _m, sp, sc in rows:
            toks = sp.split()
            idx = -1 if r % 10 == 0 else -2
            if len(toks) >= -idx and toks[idx] not in units:
                votes[r // 10][toks[idx]] += 1 + sc
    pairs = sorted(((w, t, x) for t, v in votes.items() for w, x in v.items()), key=lambda p: -p[2])
    tens, taken = {}, set()
    for w, t, _x in pairs:
        if t not in tens and w not in taken:
            tens[t], _ = w, taken.add(w)
    report = {}
    for t, w in sorted(tens.items()):
        for u in range(10):
            n = t * 10 + u
            want = w if u == 0 else f"{w} {num[u]}"
            have = num.get(n)
            given = {sp for _, sp, _ in by_model.get(f"te.num.{n}", [])}
            if have == want:
                continue
            report[n] = (have, want, "an answer" if want in given else "constructed")
            num[n] = want
    return num, report, tens


def idiom_suffix(num, half_answers):
    """x.5 said as one word: learn the suffix the answers add to the number (రెండు -> రెండున్నర) and apply it."""
    suf = collections.Counter()
    for x, sp in half_answers.items():
        w = num.get(x)
        if w and sp and sp.startswith(w) and len(sp) > len(w) and " " not in sp:
            suf[sp[len(w):]] += 1
    if not suf:
        return {}, None
    s, n = suf.most_common(1)[0]
    return {x: num[x] + s for x in range(1, 13) if x in num}, (s, n, dict(suf))


def groups(n):
    """[(scale name, count)] for the Indian groups of n, then the rest below 100."""
    gs = []
    for name, size in SCALES:
        c, n = divmod(n, size)
        if c:
            gs.append((name, c))
    return gs, n


def induce_forms(num, comp):
    """Peel each composite answer: the rest's words off the end, then group by group from the smallest scale."""
    votes = collections.defaultdict(collections.Counter)
    used = 0
    for n, (ans, _, _) in comp.items():
        toks = ans.split()
        gs, rest = groups(n)
        if any(c >= 100 for _, c in gs):
            continue
        ok = True
        if rest:
            rw = num.get(rest, "").split()
            if not rw or toks[-len(rw):] != rw:
                continue
            toks = toks[:-len(rw)]
        for i in range(len(gs) - 1, -1, -1):
            name, c = gs[i]
            followed = i < len(gs) - 1 or rest > 0
            if c == 1:
                # the group is the last one or two words: (one-word) form, or ONE + form
                if (len(toks) >= 2 and i == 0 and len(gs) == 1 or (len(toks) >= 2 and toks[-2] in (num.get(1), "ఒక"))) and toks[-2] in (num.get(1), "ఒక"):
                    votes[(name, "one", "comb" if followed else "final")][" ".join(toks[-2:])] += 1
                    toks = toks[:-2]
                    continue
                if not toks:
                    ok = False
                    break
                votes[(name, "one", "comb" if followed else "final")][toks[-1]] += 1
                toks = toks[:-1]
            else:
                cw = num.get(c, "").split()
                # find the count words just before the form (the form is one word)
                if len(toks) < len(cw) + 1 or toks[-len(cw) - 1:-1] != cw:
                    ok = False
                    break
                votes[(name, "many", "comb" if followed else "final")][toks[-1]] += 1
                toks = toks[:-len(cw) - 1]
        if ok and not toks:
            used += 1
    forms = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    return forms, votes, used


def compose(n, num, forms):
    if n < 100:
        return num.get(n)
    gs, rest = groups(n)
    out = []
    for i, (name, c) in enumerate(gs):
        followed = i < len(gs) - 1 or rest > 0
        key = (name, "one" if c == 1 else "many", "comb" if followed else "final")
        form = forms.get(key)
        if form is None:
            return None
        if c == 1:
            out.append(form)
        else:
            cw = compose(c, num, forms) if c >= 100 else num.get(c)
            if cw is None:
                return None
            out += [cw, form]
    if rest:
        out.append(num.get(rest))
    return " ".join(x for x in out if x)


MODULE = '''"""Telugu number words, GENERATED by eval/experiments/questionnaire/telugu_build.py from questionnaire answers
({source}). Not native-reviewed. Indian grouping; for each scale the form said for a count of one and of more, final
(nothing follows) and combining (more follows)."""
from __future__ import annotations

NUM = {num!r}
FORMS = {forms!r}
HALF = {half!r}            # x.5 said as one word (1.5 -> ...), from the quantity answers
POINT = {point!r}          # the decimal point word
SCALES = [("crore", 10 ** 7), ("lakh", 10 ** 5), ("thousand", 1000), ("hundred", 100)]
MULT_COMB = {mult_comb!r}   # a count before a scale word ends in its combining form (400 crore), from real-text answers
HUNDRED_FOLLOWED = {hundred_followed!r}   # exactly 100 before a scale or rupee word (₹100 crore), when the answers decided it


def cardinal(n, followed=False) -> str:
    """``followed``: a scale word comes next (the 400 of 400 crore); with MULT_COMB the last group combines."""
    n = int(n)
    if n < 100:
        return NUM[n]
    if n == 100 and followed and HUNDRED_FOLLOWED:
        return HUNDRED_FOLLOWED
    out, gs = [], []
    for name, size in SCALES:
        c, n = divmod(n, size)
        if c:
            gs.append((name, c))
    for i, (name, c) in enumerate(gs):
        nxt = i < len(gs) - 1 or n > 0 or (followed and MULT_COMB)
        form = _form(name, "one" if c == 1 else "many", "comb" if nxt else "final")
        out += [form] if c == 1 else [cardinal(c, followed=True), form]
    if n:
        out.append(NUM[n])
    return " ".join(out)


def _form(name, count, pos):
    """A scale's form; when no answer showed it, the nearest one that did (combining -> final, many -> one), so a gap
    degrades to a less idiomatic word instead of failing. FILLED lists the forms filled this way."""
    for key in ((name, count, pos), (name, count, "final"), (name, "one", pos), (name, "one", "final")):
        if key in FORMS:
            form = FORMS[key]
            if count == "many" and key[1] == "one" and len(form.split()) == 2:
                form = form.split()[1]           # 'ఒక కోటి' said for a count of one: keep the scale word only
            return form
    raise KeyError(name)


FILLED = [(n, c, p) for n in ("crore", "lakh", "thousand", "hundred") for c in ("one", "many") for p in ("final", "comb")
          if (n, c, p) not in FORMS]


def digits(s) -> str:
    return " ".join(NUM[int(c)] for c in str(s) if c.isdigit())


def point_digits(v) -> str:
    whole, _, frac = str(v).partition(".")
    return cardinal(int(whole or 0)) + " " + POINT + " " + digits(frac)


def quantity(v) -> list:
    """Readings of a quantity, the idiomatic one first when there is one."""
    from decimal import Decimal
    v = Decimal(str(v))
    if v == v.to_integral():
        return [cardinal(int(v))]
    out = []
    if v % 1 == Decimal("0.5") and int(v) in HALF:
        out.append(HALF[int(v)])
    out.append(point_digits(v.normalize()))
    return out


ORD = {ord_endings!r}   # cardinal ending -> ordinal ending (decided from the answers); other endings: the cardinal
ORD_WORDS = {ord_words!r}   # ordinals two models agree on (1st -> its own word)


def ordinal(n) -> str:
    """An ordinal: the agreed word for n; else the cardinal with its last word's ending replaced by the learned ordinal
    ending (21st: the ending rule, not the word for 1st); the cardinal when no ending was learned."""
    if int(n) in ORD_WORDS:
        return ORD_WORDS[int(n)]
    words = cardinal(n).split()
    for end, new in ORD.items():
        if words[-1].endswith(end):
            return " ".join(words[:-1] + [words[-1][:len(words[-1]) - len(end)] + new])
    return " ".join(words)
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="outputs/questionnaire/answers")
    p.add_argument("--models", required=True)
    p.add_argument("--write", action="store_true")
    p.add_argument("--no-realtext", action="store_true", help="ignore the real-text (rounds 3-4) evidence")
    a = p.parse_args()
    models = a.models.split(",")
    nums = majority(models, a.run, "te|num|")
    num = {int(k.split(".")[-1]): v[0] for k, v in nums.items() if int(k.split(".")[-1]) <= 100}
    comp = {int(k.split(".")[-1]): v for k, v in nums.items() if int(k.split(".")[-1]) > 100}
    num, rep, tens = repair_tens(num, answers_by_model(models, a.run, "te|num|"))
    print("tens words:", tens)
    print(f"tens consistency changed {len(rep)} entries:")
    for n, (old, new, how) in sorted(rep.items()):
        print(f"   {n}: {old!r} -> {new!r} ({how})")
    forms, votes, used = induce_forms(num, comp)
    # a direct answer beats a derived one: "how is 100 / 1,000 / 1,00,000 / 1,00,00,000 said?" gives each scale's form
    # for a count of one with nothing after it
    for name, size in SCALES:
        direct = num.get(size) if size == 100 else (comp.get(size) or (None,))[0]
        if direct:
            forms[(name, "one", "final")] = direct
    mult_comb = False
    if not a.no_realtext:
        # round 5: forms the composites never showed, from readings of real text two models agree on the meaning of
        # (a form needs >= 2 written forms and the majority); a filled form never replaces a round-1 one
        from eval.experiments.questionnaire.telugu_realtext import evidence
        e = evidence(models, a.run)
        for key, (word, n, allw) in sorted(e["forms"].items()):
            if key not in forms and n >= 2 and n * 2 > sum(allw.values()):
                forms[key] = word
                print(f"real text fills {key} = {word!r} ({n} forms of {sum(allw.values())})")
            elif key in forms and forms[key] != word:
                print(f"real text says {key} = {word!r} ({n} forms), round 1 {forms[key]!r}: round 1 kept")
        c, f = e["mult"].get("comb", 0), e["mult"].get("final", 0)
        mult_comb = c >= 2 and c >= 2 * f
        print(f"count before a scale word: combining {c}, final {f} -> MULT_COMB {mult_comb}")
    ord_endings, ord_words, hundred_followed = {}, {}, None
    if not a.no_realtext:
        from eval.experiments.questionnaire.telugu_classes import decided as decide
        from eval.experiments.questionnaire.telugu_classes import ordinal_evidence
        try:
            _kinds, endings = ordinal_evidence(models, a.run)
        except FileNotFoundError:
            _kinds, endings = {}, {}
        # round 10: the ordinals asked as words; agreed ones are kept as words and add (ending, ending) pairs (the last word
        # of a regular ordinal against the last word of the cardinal; first words must agree)
        from eval.experiments.questionnaire.telugu_classes import lexical as c_lex
        from eval.experiments.questionnaire.telugu_classes import load as c_load
        try:
            olex = {int(k[1]): v[0] for k, v in c_lex(c_load(models, a.run)).items() if k[0] == "ordinal" and v[0]}
        except FileNotFoundError:
            olex = {}
        for n_, word in olex.items():
            cw, ow = compose(n_, num, forms) if n_ >= 100 else num.get(n_), word
            if not cw:
                continue
            cw, ow = cw.split(), ow.split()
            if len(cw) == len(ow) and cw[:-1] == ow[:-1] and cw[-1][:2] == ow[-1][:2]:
                k = 0
                while k < min(len(cw[-1]), len(ow[-1])) and cw[-1][k] == ow[-1][k]:
                    k += 1
                endings[cw[-1][k:]][ow[-1][k:]] += 1
        for end, c in endings.items():
            w = decide(c)
            if w and end:
                ord_endings[end] = w
        ord_words = dict(sorted(olex.items()))
        from eval.experiments.questionnaire.telugu_classes import hundred_evidence
        try:
            hv = hundred_evidence(models, a.run)
        except FileNotFoundError:
            hv = collections.Counter()
        hw = decide(hv)
        hundred_followed = hw if hw and hw != forms.get(("hundred", "one", "comb")) else None
        print(f"100 before a scale or rupee word: {dict(hv)} -> {hundred_followed!r}")
        print(f"ordinal endings { {k: dict(v) for k, v in endings.items()} } -> {ord_endings}; words {len(ord_words)}")
    print(f"0-100 table: {len(num)} numbers; votes unanimous {sum(v[1] == len(models) for k, v in nums.items() if int(k.split('.')[-1]) <= 100)}")
    print(f"forms induced from {used} of {len(comp)} composite answers:")
    for k in sorted(votes):
        print(f"   {k}: {dict(votes[k])}")
    ok = 0
    for n, (ans, v, _per) in sorted(comp.items()):
        got = compose(n, num, forms)
        ok += got == ans
        if got != ans:
            print(f"   compose {n:>11,}: {got!r}  majority answer {ans!r} ({v} votes)")
    print(f"composer reproduces {ok} of {len(comp)} composite majority answers")
    qty = majority(models, a.run, "te|qty|")
    half_ans = {}
    for k, (ans, _v, _per) in qty.items():
        x = k.split(".", 2)[-1]
        if x.endswith(".5") and x != "0.5":
            half_ans[int(float(x))] = ans
    sheet0 = majority(models, a.run, "te|sheet|")
    if "te.sheet.one_and_half" in sheet0:
        half_ans.setdefault(1, sheet0["te.sheet.one_and_half"][0])
    half, how = idiom_suffix(num, half_ans)
    print("x.5 idiom suffix (suffix, answers showing it, all):", how)
    sheet = majority(models, a.run, "te|sheet|")
    point = sheet.get("te.sheet.decimal_point", (None,))[0]
    print("x.5:", half)
    print("sheet:", {k.split(".")[-1]: (v[0], v[1]) for k, v in sheet.items()})
    if a.write:
        path = ROOT / "frontend" / "common" / "reading" / "verbalisers" / "telugu.py"
        path.write_text(MODULE.format(source=", ".join(models), num=num, forms=forms, half=half, point=point,
                                      mult_comb=mult_comb, ord_endings=ord_endings, ord_words=ord_words,
                                      hundred_followed=hundred_followed),
                        encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
