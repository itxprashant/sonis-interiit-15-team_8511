"""The number core of a language, learned from the number answers, the same way for every language.

    python -m eval.experiments.questionnaire.langgen.core --lang ta [--write]

A number is read in Indian groups (crore, lakh, thousand, hundred, the rest under 100). Each group (scale, count) has a
final form (nothing follows) and a combining form (more follows): Hindi पच्चीस हज़ार / पच्चीस हज़ार, Telugu ఇరవై ఐదు
వేలు / వేల, Tamil இருபத்தைந்தாயிரம் / இருபத்தைந்தாயிரத்து. What the answers give:

- NUM: 0-100, the best-supported answer (a model's answer 1, a sample repeating a reading 0.25, an alternative 0.2),
  two numbers never sharing a reading, and a decade's 'tens word + unit' pattern preferred where most of it follows it.
- GROUP[(scale, count, pos)]: the asked multiples (count × scale, final) and their first followers (count × scale + r:
  the reading of r peeled off the end, combining).
- a rule per (scale, pos) for the counts not asked, the one that explains more asked groups: compose (the count's
  reading, then a scale word: पच्चीस + हज़ार) or fuse (the count's reading with its last k letters replaced by a tail:
  இருபத்தைந்து -> இருபத்தைந்த + ாயிரம்);
- COMB[scale]: the change from the final to the combining form (ம் -> த்து), for counts only the final form was asked of;
- FOLLOWED: the form of a count's last group before a scale word (400 crore), the one that reproduces the asked answer;
- quantities (x.5 words, quarters, the decimal point) and ordinals the same way: an asked word, else the learned
  change of the cardinal.

Nothing about a particular language is written here; ``--write`` emits ``frontend/questionnaire/generated/<code>_core.py``.
"""
from __future__ import annotations

import argparse
import collections
import itertools
from pathlib import Path

from eval.experiments.questionnaire.langgen.answers import MODELS, load, majority
from eval.experiments.questionnaire.langgen.ask import numbers
from eval.experiments.questionnaire.langgen.spec import LANGS

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "frontend" / "questionnaire" / "generated"
SCALES = [("crore", 10 ** 7), ("lakh", 10 ** 5), ("thousand", 1000), ("hundred", 100)]
SIZE = dict(SCALES)


def lcp(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return k


def change(src, dst):
    """(k, tail): dst = src without its last k letters + tail"""
    k = lcp(src, dst)
    return len(src) - k, dst[k:]


def apply(src, ch):
    k, tail = ch
    if tail and src.endswith(tail):                     # already in that form (a final chosen as its combining form)
        return src
    return (src[:len(src) - k] if k else src) + tail


def best_rule(pairs):
    """the most common change over (src, dst) pairs and how many pairs it explains"""
    c = collections.Counter(change(s, d) for s, d in pairs)
    if not c:
        return None, 0
    ch, n = c.most_common(1)[0]
    return ch, n


WEIGHT = {}            # model -> reliability (set by reliability(); 1.0 when unset)
PRIOR = True           # add the real-text prior (corpus.py) where the language has text


def reliability(votes_by_item, lg):
    """each model's weight, from no reference: how often its answer equals the reading the OTHER models agree on (>= 2
    of them, on the number, quantity, ordinal and word questions); 0.5 + that rate, so a model that rarely agrees
    counts about half. Sets WEIGHT and returns it."""
    agree, seen = collections.Counter(), collections.Counter()
    for item, vs in votes_by_item.items():
        if item[:1] not in "NQOL":
            continue
        ok = [v for v in vs if v.ok(lg)]
        for v in ok:
            others = collections.Counter(x.main for x in ok if x.model != v.model)
            if not others:
                continue
            top, k = others.most_common(1)[0]
            if k >= 2:
                seen[v.model] += 1
                agree[v.model] += v.main == top
    WEIGHT.clear()
    WEIGHT.update({m: 0.5 + agree[m] / seen[m] for m in seen})
    return dict(WEIGHT)


def candidates(votes, lg):
    """reading -> support over the models: a model's answer its reliability weight (about 1), each sample that repeats
    a reading 0.25, an alternative 0.2 (usable readings only: in the script, no digit)"""
    sc = collections.Counter()
    ok = [v for v in votes if v.ok(lg)]
    for v in ok:
        sc[v.main] += WEIGHT.get(v.model, 1.0)
    for v in ok:
        for s in v.samples:
            if s in sc:
                sc[s] += 0.25
        for a in v.alts:
            if a and lg.share(a) >= 0.8 and not any(ch.isdigit() for ch in a):
                sc[a] += 0.2
    if PRIOR:                                                   # the reading occurs in the language's real text
        from eval.experiments.questionnaire.langgen.corpus import bonus
        for r in list(sc):
            sc[r] += bonus(lg.code, r)
    return sc


def select_numbers(votes, lg, notes):
    """0-100: the best-supported reading per number, under two constraints any language obeys: two numbers never share
    a reading (the reading goes to the number it is better supported for), and a decade reads consistently: one most of
    whose answers read 'tens word + unit' reads its other numbers that way too when some model offered it, one most of
    whose answers give each number its own word reads every number with its own word when some model gave one"""
    cand = {n: candidates(votes.get(f"N{n}", []), lg) for n in range(101)}
    own = {n: dict(c) for n, c in cand.items()}                 # the answers' support alone (before the decade boosts)
    # composition: where the candidates of a decade show 'head + unit' for several numbers, with the units read as the
    # numbers 1-9 are, that head is the language's tens word for the decade; its candidates gain support, and a number
    # no model read that way is composed when the head is also the round ten's answer (Hindi's own words never match)
    unit = {b: max(cand[b].items(), key=lambda kv: kv[1])[0] for b in range(1, 10) if cand[b]}
    # a reading must say its number: made of the words every model agrees on (0-10, the round tens, the hundred word),
    # it adds up to the number (six ten seven = 67 where the language multiplies), and no word of it says more than the
    # number ('चालीस चार' for 34, 'साठ साठ' for 66, 'सात सौ छहत्तर' for 76, 'छह' for 66 are answers, not readings)
    known = {}
    for n in [*range(11), *range(20, 101, 10)]:
        if cand[n]:
            top = max(cand[n].items(), key=lambda kv: kv[1])[0]
            known.setdefault(top.split()[-1] if n == 100 else top, n)
    for n in range(11, 100):                                  # and the words two models agree on
        agreed = collections.Counter(v.main for v in votes.get(f"N{n}", []) if v.ok(lg) and ":" not in v.model)
        for r, k in agreed.items():
            if k >= 2 and " " not in r:
                known.setdefault(r, n)
    for n in range(11, 100):
        for r in [r for r in cand[n] if not says(r, n, known)]:
            del cand[n][r]
            own[n].pop(r, None)
    # a number the language's own answers do not decide borrows a related language's decided reading, when one of its
    # own models offered that word (borrow.number_prior: Bhojpuri 28 अईसतीस / अठाईस / अट्ठाईस -> Hindi's अट्ठाईस)
    from eval.experiments.questionnaire.langgen import borrow as B
    for n in range(101):
        models = collections.defaultdict(set)
        for v in votes.get(f"N{n}", []):
            if v.ok(lg) and v.main in cand[n]:
                models[v.main].add(v.model.split(":")[0])
        for r, p in B.number_prior(lg.code, n, {r: len(ms) for r, ms in models.items()}, set(cand[n])).items():
            cand[n][r] += p
            notes.append(f"{n}: {r!r} +{p:.1f} borrowed (own answers split: { {k: len(v) for k, v in models.items()} })")
    # which decades the answers themselves compose: of the models' answers for a decade's numbers 1-9, the share that
    # end in the unit as its own word ('चालीस एक', 'இருபத்தி மூன்று', 'యాభై ఒకటి'). The decade pattern is a decade's
    # only where at least half do; where most answers give each number its own word (इकतालीस ... उनचास), one model's
    # 'चालीस एक' is that model's habit, not the language's: no boost, no composing, and a composed winner gives way below
    answered = collections.defaultdict(lambda: collections.defaultdict(set))     # n -> reading -> the models giving it
    for n in range(101):
        for v in votes.get(f"N{n}", []):
            if v.ok(lg):
                answered[n][v.main].add(v.model.split(":")[0])

    def composed(r, b):
        u = unit.get(b)
        return bool(u) and len(r) > len(u) + 1 and r.endswith(" " + u)

    composes = {}
    for d in range(2, 10):
        ans = [(b, len(ms), composed(r, b)) for b in range(1, 10) for r, ms in answered[10 * d + b].items()]
        total = sum(k for _, k, _ in ans)
        composes[d] = bool(total) and 2 * sum(k for _, k, c in ans if c) >= total
    support = {}                                              # (decade, head) -> the units it was read with
    for d in range(2, 10):
        heads = collections.defaultdict(set)
        for b, u in unit.items():
            for r in cand[10 * d + b]:
                if r.endswith(" " + u):
                    heads[r[:-len(u) - 1]].add(b)
        for h in heads:
            support[(d, h)] = set().union(*(heads[x] for x in heads if near(x, h)))   # spelling variants together
    weight = {(d, h): cand[10 * d].get(h, 0) + sum(cand[10 * d + b].get(f"{h} {unit[b]}", 0) for b in bs)
              for (d, h), bs in support.items()}
    # two decades never share a tens word: a head goes to the decade where the answers support it most
    head_of, taken = {}, []
    for (d, h), bs in sorted(support.items(), key=lambda kv: -weight[kv[0]]):
        if d not in head_of and composes[d] and len(bs) >= 4 and not any(near(h, x) for x in taken) \
                and any(near(h, x) for x in cand[10 * d]):         # the decade's head is how its round ten is said
            head_of[d] = h
            taken.append(h)
    for d, head in head_of.items():
        bs = support[(d, head)]
        for x in list(cand[10 * d]):
            if near(x, head):
                cand[10 * d][x] += 1.5                     # the round ten is the head the decade uses (any spelling)
        ten_ok = any(near(x, head) for x in cand[10 * d])
        # the pattern outweighs a reading only one model gave (1.0 + samples); two models agreeing on another reading
        # (2.0 and more) still win, so an irregular number the models agree on is kept
        for b, u in unit.items():
            want = f"{head} {u}"
            fits = [r for r in cand[10 * d + b] if r.endswith(" " + u) and near(r[:-len(u) - 1], head)]
            for r in fits:
                cand[10 * d + b][r] += 1.5
            if not fits and ten_ok and len(bs) >= 5:
                cand[10 * d + b][want] = 1.5
                notes.append(f"{10 * d + b}: composed {want!r} (decade head {head!r} in {len(bs)} numbers, = the answer for {10 * d})")
    # spelling variants of one word (one edit apart, offered for the same number) lend each other half their own
    # support (the answers', not the decade boosts), a reading only from weaker variants (a spelling between two words,
    # one edit from each, is not their sum):
    # four models spelling 95 four ways (पंचानवे, पचानवे, पिचानवे) outweigh one model's 'नब्बे पाँच'
    pooled = {n: {r: sc + 0.5 * sum(v for x, v in own[n].items() if x != r and near(x, r) and c[x] <= sc)
                  for r, sc in c.items()} for n, c in cand.items()}
    pairs = sorted(((pooled[n][r], sc, n, r) for n, c in cand.items() for r, sc in c.items()), key=lambda x: (-x[0], -x[1]))
    pairs = [(p, n, r) for p, sc, n, r in pairs]
    num, used = {}, set()
    home = {}                                                   # reading -> the number the answers support it most for
    for n, c in own.items():
        for r, sc in c.items():
            if sc > own[home[r]].get(r, 0) if r in home else True:
                home[r] = n
    claimed = {}            # a number's other spellings offered for it are its too (ঊনত্রিশ taken by 29: উনত্রিশ is not 39's)
    for _sc, n, r in pairs:
        if n not in num and r not in used and claimed.get(r, n) == n:
            num[n] = r
            used.add(r)
            claimed.update({x: n for x in own[n] if x != r and near(x, r) and home.get(x) == n and x not in claimed})
    for d, head in head_of.items():                             # one spelling of the head across the decade
        if 10 * d in num and near(num[10 * d], head) and num[10 * d] != head and head not in used:
            used.discard(num[10 * d]); num[10 * d] = head; used.add(head)
        for b in range(1, 10):
            r, u = num.get(10 * d + b), unit.get(b)
            if r and u and r.endswith(" " + u) and near(r[:-len(u) - 1], head) and f"{head} {u}" not in used:
                used.discard(r); num[10 * d + b] = f"{head} {u}"; used.add(num[10 * d + b])
    for d in range(2, 10):
        units = [b for b in range(1, 10) if 10 * d + b in num and b in num]
        heads = collections.Counter(num[10 * d + b][:-len(num[b]) - 1] for b in units
                                    if num[10 * d + b].endswith(" " + num[b]))
        if not heads:
            continue
        head, k = heads.most_common(1)[0]
        if k < 5 or not composes[d]:
            continue
        for b in units:
            want = f"{head} {num[b]}"
            if num[10 * d + b] != want and want in cand[10 * d + b] and want not in used - {num[10 * d + b]}:
                notes.append(f"{10 * d + b}: {num[10 * d + b]} -> {want} (decade pattern {k}/9)")
                used.discard(num[10 * d + b])
                num[10 * d + b] = want
                used.add(want)
    # the same consistency the other way: in a decade whose answers mostly give each number its own word, a composed
    # reading that won gives way to the best-supported own word two models answered for that number (one model's
    # word may be another number's: উনত্রিশ for 39, પાંચાવન for 59)
    for d in range(2, 10):
        if composes[d]:
            continue
        for b in range(1, 10):
            n, r = 10 * d + b, num.get(10 * d + b)
            if not r or not composed(r, b):
                continue
            words = [x for x, ms in answered[n].items() if len(ms) >= 2 and not composed(x, b) and x not in used
                     and claimed.get(x, n) == n and x in cand[n]]
            if words:
                w = max(words, key=lambda x: (pooled[n].get(x, 0), x))
                notes.append(f"{n}: {r} -> {w} (the decade's answers use own words)")
                used.discard(r)
                num[n] = w
                used.add(w)
    # a number every answer of which said another value is read as its tens and its unit (the value-preserving default)
    for n in range(21, 100):
        d, b = divmod(n, 10)
        if n not in num and b and 10 * d in num and b in num and f"{num[10 * d]} {num[b]}" not in used:
            num[n] = f"{num[10 * d]} {num[b]}"
            used.add(num[n])
            notes.append(f"{n}: no answer says it, composed {num[n]!r}")
    return num


def says(r, n, known):
    """False when the reading r of n says another value by the language's agreed words (known: word -> value): all of
    its words known and not adding up to n (a smaller number before 10 or 100 multiplies it), some part above n, or a
    word of another number 11-99 in it ('চৌ পঁয়তাল্লিশ' for 54)"""
    vals = [known.get(w) for w in r.split()]
    parts = []
    for v in vals:
        if v is None:
            continue
        if parts and v in (10, 100) and 0 < parts[-1] < v:
            parts[-1] *= v
        else:
            parts.append(v)
    if any(p > n or (10 < p < 100 and p % 10 and p != n) for p in parts):
        return False                                            # a word of a larger number, or of another number 11-99
    if None in vals:
        return True
    return all(a > b for a, b in itertools.pairwise(parts)) and sum(parts) == n


def near(a, b):
    """equal, or one substitution, insertion or deletion apart (a spelling variant), for words of 3+ letters"""
    if a == b:
        return True
    if min(len(a), len(b)) < 3 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = sorted((a, b), key=len)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def decompose(n):
    """(scale, count, rest) when n is one group and a rest under 100, else None"""
    for scale, size in SCALES:
        c, rest = divmod(n, size)
        if c:
            if 1 <= c < (10 if scale == "hundred" else 100) and rest < 100:
                return scale, c, rest
            return None
    return None


def select_groups(votes, lg, num, asked, notes):
    """the reading of every asked multiple and first follower (core numbers only), under constraints any language
    obeys, and with evidence that needs no reference:
      valid      the rest's reading at the end; no other scale's word inside (a lakh word in 5 crore, million); it does
                 not start with another number's word (बीस करोड़ for 2 crore)
      support    the models' answers (reliability-weighted), samples, alternatives
      context    how often the group's form occurs inside the OTHER answers (models that say ஆறு நூறு alone fuse it,
                 அறுநூற்று, when composing)
      pattern    a scale fuses its count for every count alike, or keeps it apart (from the counts already clear)
      pairs      a final form is a small change of its combining form (அறுநூற்று -> அறுநூறு)"""
    word = lambda key: best(votes.get(key, []), lg)
    scale_word = {"hundred": word("scale.hundred"), "thousand": word("sheet.thousand"), "lakh": word("sheet.lakh"),
                  "crore": word("sheet.crore"), "million": word("scale.million"), "billion": word("scale.billion")}
    first_tok = {num[k].split()[0]: k for k in range(1, 100) if k in num}
    texts = [(item, " " + v.main + " ") for item, vs in votes.items() if item[:1] in "NC" for v in vs if v.ok(lg)]

    def ctx(form, item):
        f = " " + form + " "
        return sum(f in t for it, t in texts if it != item) if form else 0

    def form_of(n, r):
        d = decompose(n)
        if not d:
            return None
        _scale, _c, rest = d
        if rest:
            return r[:-len(num[rest]) - 1] if rest in num and r.endswith(" " + num[rest]) else None
        return r

    def valid(n, r):
        scale, c, _rest = decompose(n)
        form = form_of(n, r)
        if not form:
            return False
        for other, w in scale_word.items():
            if other != scale and w:
                stem = w[:max(3, len(w) - 2)]
                if any(t.startswith(stem) for t in form.split()):
                    return False
        t0 = form.split()[0]
        return not (t0 in first_tok and first_tok[t0] != c and not form.startswith(num.get(c, "\x00")))

    def fused(n, form):
        _scale, c, _rest = decompose(n)
        return form is not None and " " not in form and not form.startswith(num.get(c, "\0") + " ")

    def choose(n, extra, pat=None):
        item = f"N{n}"
        best_r, best_s = None, None
        cands = {r: sc for r, sc in candidates(votes.get(item, []), lg).items() if valid(n, r)}
        if pat is not None:                     # a scale's pattern filters, when a candidate fits it
            fitting = {r: sc for r, sc in cands.items() if fused(n, form_of(n, r)) == pat}
            cands = fitting or cands
        for r, sc in cands.items():
            form = form_of(n, r)
            score = sc + 0.5 * min(ctx(form, item), 6) + extra(n, form)
            if best_s is None or score > best_s:
                best_r, best_s = r, score
        return best_r

    out = {n: r for n, r in asked.items() if not decompose(n)}
    multiples = [n for n in asked if decompose(n) and decompose(n)[2] == 0]
    followers = [n for n in asked if decompose(n) and decompose(n)[2] > 0]
    # pass 1: combining forms by support and context; then the pattern of each scale from its counts >= 2
    chosen = {n: choose(n, lambda n, f: 0.0) for n in followers}
    pattern = {}
    for scale, _ in SCALES:
        fs = [fused(n, form_of(n, r)) for n, r in chosen.items() if r and decompose(n)[0] == scale and decompose(n)[1] >= 2]
        if len(fs) >= 3 and (sum(fs) / len(fs) >= 0.6 or sum(fs) / len(fs) <= 0.4):
            pattern[scale] = sum(fs) / len(fs) >= 0.6
    notes.append(f"scale patterns (fused?): {pattern}")
    fit = lambda n, f: 1.5 if decompose(n)[0] in pattern and fused(n, f) == pattern[decompose(n)[0]] else 0.0
    for n in followers:
        r = choose(n, fit, pattern.get(decompose(n)[0]) if decompose(n)[1] >= 2 else None)
        if r:
            if r != asked.get(n):
                notes.append(f"{n}: {asked.get(n)!r} -> {r!r}")
            out[n] = r
    # pass 2: final forms, with the pattern and their combining form
    for n in multiples:
        scale, c, _ = decompose(n)
        comb = next((form_of(m, out[m]) for m in followers if m in out and decompose(m)[:2] == (scale, c)), None)
        differ = sum(1 for m in followers if m in out and decompose(m)[0] == scale and decompose(m)[1] >= 2
                     and any(form_of(x, out[x]) != form_of(m, out[m]) for x in multiples
                             if x in out and decompose(x)[:2] == decompose(m)[:2]))
        def extra(n, f, comb=comb, differ=differ):
            bonus = fit(n, f)
            if comb and f != comb:
                k, tail = change(f, comb)
                if k <= 3 and len(tail) <= 5 and " " not in tail:
                    bonus += 1.0
            if comb and f == comb and differ >= 2:      # the scale tells final from combining apart elsewhere
                bonus -= 1.0
            return bonus
        r = choose(n, extra, pattern.get(scale) if c >= 2 else None)
        if r:
            if r != asked.get(n):
                notes.append(f"{n}: {asked.get(n)!r} -> {r!r}")
            out[n] = r
    return out


def comb_from_context(votes, lg, tables, notes):
    """the form a scale word takes when more follows, from every answer: for a scale read apart (count + word W), the
    small change of W that the answers use before more words (லட்சம் -> லட்சத்து, 57 times) becomes its combining
    change, and the combining groups that kept W take it"""
    texts = [v.main.split() for item, vs in votes.items() if item[:1] in "NC" for v in vs if v.ok(lg)]
    # 'more words' are more of the number: words the answers to the number questions use (not ரூபாய் after லட்சம்)
    numtok = {t for item, vs in votes.items() if item[:1] == "N" for v in vs if v.ok(lg) for t in v.main.split()}
    for scale, _ in SCALES:
        rule = tables["rule"].get(f"{scale}|final")
        if not rule or rule[0] != "compose":
            continue
        w = rule[1]
        c = collections.Counter()
        for toks in texts:
            for i, t in enumerate(toks[:-1]):
                if toks[i + 1] not in numtok:
                    continue
                k, tail = change(w, t)
                if t == w or (lcp(w, t) >= max(2, len(w) - 3) and k <= 3 and len(tail) <= 5):
                    c[t] += 1
        if not c:
            continue
        top, n = c.most_common(1)[0]
        if top != w and n >= 5 and n >= 0.6 * sum(c.values()):
            ch = change(w, top)
            tables["comb"][scale] = [list(ch), n, sum(c.values())]
            tables["rule"][f"{scale}|comb"] = ["compose", top, n, sum(c.values())]
            for key, form in list(tables["group"].items()):
                sc, _cnt, pos = key.split("|")
                if sc == scale and pos == "comb" and form.endswith(" " + w):
                    tables["group"][key] = form[:-len(w)] + top
            notes.append(f"{scale}: before more words {w!r} -> {top!r} ({n} of {sum(c.values())} uses)")


def best(votes, lg):
    c = candidates(votes, lg)
    return max(c.items(), key=lambda kv: kv[1])[0] if c else None


def with_indian(votes):
    """round 2's large numbers asked in Indian grouping with the scale named (NI<n>) join the votes of N<n> as separate
    voters (model:ni), so their reliability is weighed on its own"""
    out = {k: list(v) for k, v in votes.items()}
    for item, vs in votes.items():
        if item.startswith("NI"):
            n = item[2:]
            out.setdefault(f"N{n}", [])
            out[f"N{n}"] += [type(v)(f"{v.model}:ni", v.main, v.alts, v.samples) for v in vs]
    return out


def learn(code, votes):
    votes = with_indian(votes)
    lg = LANGS[code]
    notes = [f"model weights {reliability(votes, lg)}"]
    ans = {}
    for item, vs in votes.items():
        if item[:1] in "NQO":
            r = best(vs, lg)
            if r:
                ans[item] = r
    num = select_numbers(votes, lg, notes)
    for n, r in num.items():
        ans[f"N{n}"] = r
    tables = {"code": code, "num": num, "group": {}, "rule": {}, "comb": {}, "followed": "final", "half": {}, "half_rule": None,
                  "quarter": None, "three_quarter": None, "point": None, "decimal": "digits", "ordinal": {}, "ord_rule": None, "notes": notes}
    group = {}
    core_ns = {n for n, role in numbers() if role == "core"}
    asked = {int(i[1:]): r for i, r in ans.items() if i[0] == "N" and i[1:].isdigit() and int(i[1:]) in core_ns}
    asked = select_groups(votes, lg, num, asked, notes)
    # direct groups: multiples (final) and first followers (combining)
    for scale, size in SCALES:
        for n, r in asked.items():
            c, rest = divmod(n, size)
            if c == 0 or c >= (10 if scale == "hundred" else 100):     # 100 crore and above: the evidence for FOLLOWED
                continue
            if rest == 0:
                group[(scale, c, "final")] = r
            elif 0 < rest < 100 and rest in num:
                tail = " " + num[rest]
                if r.endswith(tail):
                    group[(scale, c, "comb")] = r[:-len(tail)]
    # a combining form is a small change of the final form (ம் -> த்து, ு -> ), never another number (a misread follower)
    for (sc, c, p), w in list(group.items()):
        fin = group.get((sc, c, "final"))
        if p == "comb" and fin:
            k, tail = change(fin, w)
            if k > 3 or len(tail) > 5 or " " in tail.strip():
                notes.append(f"{sc} {c} comb {w!r} dropped (not a small change of {fin!r})")
                del group[(sc, c, p)]
    tables["group"] = {f"{s}|{c}|{p}": w for (s, c, p), w in sorted(group.items())}
    # rules for counts not asked
    for scale, _size in SCALES:
        for pos in ("final", "comb"):
            seen = [(c, w) for (s, c, p), w in group.items() if s == scale and p == pos and c > 1 and c < 100 and c in num]
            compose = collections.Counter(w[len(num[c]) + 1:] for c, w in seen
                                          if w.startswith(num[c] + " ") and " " not in w[len(num[c]) + 1:])   # one scale word
            fuse = collections.Counter(change(num[c], w) for c, w in seen if not w.startswith(num[c] + " "))
            cw, cn = compose.most_common(1)[0] if compose else (None, 0)
            fw, fn = fuse.most_common(1)[0] if fuse else (None, 0)
            if cn >= max(fn, 1) and cn >= 1:
                tables["rule"][f"{scale}|{pos}"] = ["compose", cw, cn, len(seen)]
            elif fn >= 1:
                tables["rule"][f"{scale}|{pos}"] = ["fuse", list(fw), fn, len(seen)]
        pairs = [(group[(scale, c, "final")], group[(scale, c, "comb")]) for c in range(2, 100)
                 if (scale, c, "final") in group and (scale, c, "comb") in group]
        ch, n = best_rule(pairs)
        rule = tables["rule"].get(f"{scale}|comb")
        if ch is not None and n >= 2 and (rule is None or n >= rule[2]):
            tables["comb"][scale] = [list(ch), n, len(pairs)]
    comb_from_context(votes, lg, tables, notes)
    # a count's last group before a scale word: final or combining, whichever reproduces 100 crore (and others asked)
    trial = {}
    for mode in ("final", "comb"):
        t = dict(tables, followed=mode)
        ok = sum(cardinal_of(t, n) == r for n, r in asked.items() if n >= 10 ** 9 or (n % 10 ** 7 == 0 and n // 10 ** 7 >= 100))
        trial[mode] = ok
    tables["followed"] = max(trial, key=lambda m: (trial[m], m == "final"))
    # quantities: x.5, quarters, the decimal point
    q = {i[1:]: r for i, r in ans.items() if i[0] == "Q"}
    halves = {int(float(x)): r for x, r in q.items() if x.endswith(".5") and float(x) >= 1}
    tables["half"] = halves
    pairs = [(num[x], r) for x, r in halves.items() if x in num and x >= 3]
    ch, n = best_rule([(s, d) for s, d in pairs if not d.startswith(s + " ")])
    pre = collections.Counter(d[:-len(s) - 1] for s, d in pairs if d.endswith(" " + s))
    if pre and pre.most_common(1)[0][1] >= max(n, 1):
        tables["half_rule"] = ["prefix", pre.most_common(1)[0][0]]
    elif ch:
        tables["half_rule"] = ["change", list(ch)]
    for x, key in (("3.25", "quarter"), ("7.75", "three_quarter")):
        r = q.get(x)
        if not r:
            continue
        base = int(float(x)) + (1 if key == "three_quarter" else 0)
        for anchor in (base, int(float(x))):
            if anchor in num and num[anchor] in r:
                tables[key] = [r.replace(num[anchor], "{n}", 1), anchor - int(float(x))]
                break
    for x in ("2.4", "15.6", "0.05"):
        r = q.get(x)
        whole, frac = x.split(".")
        if r and int(whole) in num and r.startswith(num[int(whole)] + " "):
            rest = r[len(num[int(whole)]) + 1:]
            digits = " ".join(num[int(d)] for d in frac if int(d) in num)
            if rest.endswith(" " + digits):
                tables["point"] = rest[:-len(digits) - 1]
                tables["decimal"] = "digits"
                break
            if int(frac) in num and rest.endswith(" " + num[int(frac)]):
                tables["point"] = rest[:-len(num[int(frac)]) - 1]
                tables["decimal"] = "number"
                break
    # a quarter template read with the point word must say its fraction (.25 as दो पाँच or as twenty-five): an answer
    # read wrongly (3.25 as तीन दशमलव पाँच) would make every x.25 say x.5; the default decimal reading says it instead
    known = {w: n for n, w in num.items()}
    for key, frac in (("quarter", 25), ("three_quarter", 75)):
        words = tables[key][0].split() if tables[key] else []
        if not tables["point"] or tables["point"] not in words:
            continue
        rest = " ".join(words[words.index(tables["point"]) + 1:])
        if rest == " ".join(num.get(int(d), "") for d in str(frac)) or says(rest, frac, known):
            continue
        notes.append(f"{key} {tables[key][0]!r} dropped (does not say .{frac})")
        tables[key] = None
    # ordinals
    ords = {int(i[1:]): r for i, r in ans.items() if i[0] == "O"}
    tables["ordinal"] = ords
    ch, n = best_rule([(num[k], r) for k, r in ords.items() if k in num and k >= 4])
    if ch:
        tables["ord_rule"] = [list(ch), n]
    real_numbers(code, tables, notes)
    return tables


def real_numbers(code, tables, notes, min_hits=5, ratio=1.5):
    """Real text decides a number where it is decided (rules fixed 1 Dec before any held-out read): the number's
    spoken forms in the language's real text (corpus.number_forms), spelling variants pooled (folded, or one edit for
    3+ letters); the top pool decides with >= min_hits hits and >= ratio times the next pool. A decided number whose
    reading is not in the top pool takes the pool's most frequent spelling: the models drift to a neighbour language
    exactly where the language differs (Bhojpuri दू, छौ: the models said दो, छह). Only the decided values change
    (0-100; 100 through its final hundred group): a compound the models were asked keeps their reading."""
    from eval.experiments.questionnaire.langgen.corpus import fold, number_forms
    num = tables["num"]
    for v, forms in sorted(number_forms(code).items()):
        if v > 100 or v not in num:
            continue
        pools = []
        for f, n in forms.most_common():
            for p in pools:
                if any(fold(f) == fold(x) or near(fold(f), fold(x)) for x in p):
                    p[f] += n
                    break
            else:
                pools.append(collections.Counter({f: n}))
        pools.sort(key=lambda p: -sum(p.values()))
        top, nxt = sum(pools[0].values()), (sum(pools[1].values()) if len(pools) > 1 else 0)
        if top < min_hits or top < ratio * nxt:
            continue
        have = cardinal_of(tables, v)
        if any(fold(have) == fold(x) for x in pools[0]):
            continue
        form = pools[0].most_common(1)[0][0]
        notes.append(f"{v}: {have!r} -> {form!r} (real text: {dict(pools[0])} against {nxt})")
        tables.setdefault("real_from", {})[v] = have          # the answers' word, still theirs when matching their readings
        num[v] = form
        if v == 100 and "hundred|1|final" in tables["group"]:
            tables["group"]["hundred|1|final"] = form


# --------------------------------------------------------------------------------- the reader (the generated module)
def _group(t, scale, c, pos):
    g = t["group"].get(f"{scale}|{c}|{pos}")
    if g:
        return g
    if pos == "comb" and scale in t["comb"]:
        fin = _group(t, scale, c, "final")
        if fin:
            return apply(fin, t["comb"][scale][0])
    words = (t["num"].get(c) or "").split()
    if 10 < c < 100 and len(words) >= 2:                 # 53 thousand: ஐம்பத்து + the group of 3 (மூவாயிரத்து)
        unit = {v: k for k, v in t["num"].items() if isinstance(k, int) and k < 10}.get(words[-1])
        g = t["group"].get(f"{scale}|{unit}|{pos}") if unit else None
        if g and (unit > 1 or len(g.split()) > 1):          # one thousand said without a count (ஆயிரம்) is not reused
            return " ".join(words[:-1] + [g])
    rule = t["rule"].get(f"{scale}|{pos}")
    if rule is None and pos == "comb":
        return _group(t, scale, c, "final")
    if rule is None:
        return None
    count = cardinal_of(t, c, followed=True) if c >= 100 else t["num"].get(c)
    if count is None:
        return None
    if rule[0] == "compose":
        return f"{count} {rule[1]}"
    return apply(count, rule[1]) if c < 100 else None


def cardinal_of(t, n, followed=False):
    n = int(n)
    num = t["num"]
    if n < 100 and n in num:
        return num[n]
    parts, rest = [], n
    for scale, size in SCALES:
        c, rest = divmod(rest, size)
        if c:
            parts.append((scale, c))
    out = []
    for i, (scale, c) in enumerate(parts):
        last = i == len(parts) - 1 and rest == 0
        pos = "comb" if not last or (followed and t.get("followed") == "comb") else "final"
        w = _group(t, scale, c, pos)
        if w is None:
            return None
        out.append(w)
    if rest:
        if rest not in num:
            return None
        out.append(num[rest])
    return " ".join(out)


MODULE = '''"""{name} number words, GENERATED by eval/experiments/questionnaire/langgen/core.py from questionnaire answers
({models}). Not native-reviewed. The tables are the data file next to this one ({code}_core.json, frontend/questionnaire/langdata.py);
the reader is frontend/questionnaire/core_engine.py, the same for every language."""
from __future__ import annotations

from frontend.questionnaire import core_engine as _engine
from frontend.questionnaire import langdata as _langdata

T = _langdata.load(__file__)
_E = _engine.build(T)
SCALES, NUM = _E["SCALES"], _E["NUM"]
cardinal, digits, quantity, ordinal = _E["cardinal"], _E["digits"], _E["quantity"], _E["ordinal"]
'''


def module_text(code, name, models):
    """the text of ``generated/<code>_core.py`` (it reads ``<code>_core.json``, the tables ``T``)"""
    return MODULE.format(name=name, models=models, code=code)


def write(tables, models):
    from frontend.questionnaire import langdata
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "__init__.py").touch()
    path = OUT / f"{tables['code']}_core.py"
    path.write_text(module_text(tables["code"], LANGS[tables["code"]].name, ", ".join(models)), encoding="utf-8")
    path.with_suffix(".json").write_text(langdata.dumps(tables), encoding="utf-8")
    return path


def report(code, tables, votes):
    lg = LANGS[code]
    check = [n for n, role in numbers() if role == "check"]
    ok = tot = 0
    bad = []
    for n in check:
        r, k, _ = majority(votes.get(f"N{n}", []), lg)
        if not r or k < 2:
            continue
        tot += 1
        got = cardinal_of(tables, n)
        ok += got == r
        if got != r and len(bad) < 8:
            bad.append((n, got, r))
    print(f"{code}: NUM {len(tables['num'])}/101, groups {len(tables['group'])}, rules {tables['rule']}, comb {tables['comb']}, "
          f"followed {tables['followed']}, point {tables['point']!r} ({tables['decimal']}), half_rule {tables['half_rule']}, "
          f"ord_rule {tables['ord_rule']}")
    print(f"  check numbers (never used to build): {ok}/{tot} equal to the majority answer (>= 2 models)")
    for n, got, r in bad:
        print(f"    {n:>12,}: core {got!r}\n                  answer {r!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--legacy", action="store_true", help="also the Telugu rounds' number answers (te only)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    models = a.models.split(",")
    votes = load(a.lang, models, legacy=a.legacy)
    t = learn(a.lang, votes)
    report(a.lang, t, votes)
    if a.write:
        print("wrote", write(t, models))


if __name__ == "__main__":
    main()
