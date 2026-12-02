"""How a number word takes a case ending the reply glues to a written number (336491ஐ, 2026ல, 500க்கு), learned from
the language's real text (corpus.py), the same way for every language.

The renderer says the number and keeps the written ending on its last word: 'நான்கு' + 'ஐ' = 'நான்குஐ', a form the
language never writes. For each ending the real text glues after digits (>= 5 times), and each number word, the real
text's own words that start like the number word (all of it, or all but its last one or two letters) and end with the
ending give the join: நான்கை (the ending's vowel as a vowel sign: Unicode names the pair), ஆயிரத்துக்கு. A join is the
language's for a word ending (its last two letters) when >= 2 different number words show it. (Ordinary words were
tried as evidence and dropped: verb forms like செய்திருக்கும் made joins no number takes.) Guards: a join cuts only
vowel signs and dead consonants, never a live syllable; the joined word
starts more like its own number word than like any other (no join turns 13th into 23rd), and a glued form the text
itself writes is never rewritten.

    python -m eval.experiments.questionnaire.langgen.joins --lang ta
"""
from __future__ import annotations

import argparse
import collections
import importlib
import re
import unicodedata

from eval.experiments.questionnaire.langgen import corpus
from eval.experiments.questionnaire.langgen.spec import LANGS


def vowel_signs(lg):
    """independent vowel -> its vowel sign, from the Unicode names of the language's block"""
    script = unicodedata.name(chr(lg.digit_zero)).split()[0]
    out = {}
    for cp in range(lg.block[0], lg.block[1] + 1):
        try:
            name = unicodedata.name(chr(cp))
        except ValueError:
            continue
        if " LETTER " in name:
            try:
                out[chr(cp)] = unicodedata.lookup(f"{script} VOWEL SIGN {name.split(' LETTER ', 1)[1]}")
            except KeyError:
                pass
    return out


def endings(code, lg, min_n=5, top=20):
    """the endings the real text glues to written numbers (2026ல -> ல)"""
    c = collections.Counter()
    for text in corpus._texts(code):
        for tok in text.split():
            m = re.fullmatch(r"\d[\d,.]*-?([^\d\s,.!?;:()-]+)", tok)          # 2026ல and 2026-ல alike
            if m and lg.share(m.group(1)) >= 0.8:
                c[m.group(1)] += 1
    return [s for s, n in c.most_common(top) if n >= min_n]


def dead(cut):
    """a cut may take only vowel signs and dead consonants (a consonant with its virama: ம் of ஆயிரம் before
    ஆயிரத்துக்கு), never a live syllable (ह of अठारह)"""
    for i, ch in enumerate(cut):
        if unicodedata.category(ch) in ("Mn", "Mc"):
            continue
        nxt = cut[i + 1] if i + 1 < len(cut) else ""
        if not (nxt and "VIRAMA" in unicodedata.name(nxt, "")):
            return False
    return True


def code_endings(code, lg, min_n=20, top=4):
    """the endings the real text glues to a long digit string (a code or phone number: 336491ஐ), letters only"""
    c = collections.Counter()
    for text in corpus._texts(code):
        for tok in text.split():
            m = re.fullmatch(r"\d{5,}-?([^\d\s,.!?;:()\"'-]+)", tok)
            if m and all(unicodedata.category(ch)[0] in "LM" for ch in m.group(1)) and lg.share(m.group(1)) >= 0.8:
                c[m.group(1)] += 1
    return [s for s, n in c.most_common(top) if n >= min_n]


def forms9(code, lg, seed=9):
    """round 9's forms: codes ending in each digit 0-9 with each ending the text glues to codes (meaning: the digits,
    the ending)"""
    import random
    r = random.Random(f"{seed}:{code}")
    out = []
    for s in code_endings(code, lg):
        for d in range(10):
            digits = "".join(str(r.randint(0, 9)) for _ in range(r.randint(5, 9))) + str(d)
            out.append(("code", f"{digits}{s}", {"s": digits, "suffix": s}, "glued"))
    return out


def from_answers(code, core, votes, forms):
    """{glued form: what is said} for the digit words, from the answers to round 9: the last word of each reading that
    starts like the last digit's word (a joined form: ஒன்றின்), or the ending said apart after it (பூஜ்ஜியம் ஐ); kept
    when >= 2 readings (answers and samples) give it and more than any other.

    The digit word may be said in any spelling the number questions give it (பூஜ்யம் for பூஜ்ஜியம்: a reading of N0
    with support >= 2), as spelling variants pool elsewhere; a reading that drops the ending (the bare digit word) says
    less than the form and does not compete (a template must carry the meaning's values)."""
    from eval.experiments.questionnaire.langgen.core import candidates
    lg = LANGS[code]
    spell = {}
    for d in range(10):
        w = core.NUM[d]
        spell[w] = {w} | {r for r, s in candidates(votes.get(f"N{d}", []), lg).items() if s >= 2 and " " not in r}
    c = collections.defaultdict(collections.Counter)
    for i, (_cls, _surface, m, _tag) in enumerate(forms):
        w, suf = core.NUM[int(m["s"][-1])], m["suffix"]
        stem = w[:max(2, len(w) - 2)]
        for v in votes.get(f"C9{i:03d}", []):
            for txt in [v.main] + v.samples:
                ws = (txt or "").split()
                if ws and ws[-1] in spell[w]:
                    continue                                 # the ending dropped
                if len(ws) >= 2 and ws[-1] in (suf, suf.lstrip("-")) and (ws[-2].startswith(stem) or ws[-2] in spell[w]):
                    c[(w, suf)][f"{w} {suf}"] += 1           # the ending said apart, after the digit word
                elif ws and lg.share(ws[-1]) >= 0.8 and ws[-1].startswith(stem):
                    c[(w, suf)][ws[-1]] += 1
    out = {}
    for (w, suf), cc in c.items():
        top = cc.most_common(2)
        t, n = top[0]
        if n >= 2 and (len(top) < 2 or n > top[1][1]) and t != w and t != w + suf:
            out[w + suf] = t
    return out


def lcp(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def own(t, w, words):
    """t starts more like w than like any other number word (तेइसवां is not a join of तेरह: it starts as much like
    तेईस)"""
    k = lcp(t, w)
    return all(lcp(t, x) < k for x in words if x != w)


def learn(code, core, scale_words=()):
    """{glued form: joined form} for the language's number words and the endings its text glues to numbers"""
    lg = LANGS[code]
    vocab = {t: n for t, n in corpus.phrases(code).items() if " " not in t}
    if not vocab:
        return {}, {}
    signs = vowel_signs(lg)
    # the words that can end a spoken number (an ending is glued to the last one): not ஒரு of ஒரு லட்சம், nor இருபத்தி
    words = {core.cardinal(n).split()[-1] for n in range(101)} | {w.split()[-1] for w in scale_words if w}
    words = {w for w in words if len(w) >= 3 and lg.share(w) >= 0.8}
    joins, report = {}, {}
    for s in endings(code, lg):
        forms = [s] + ([signs[s[0]] + s[1:]] if s[0] in signs else [])    # ஐ, or its sign ை after a consonant
        ending = [t for t in vocab if any(t.endswith(f) for f in forms)]
        votes = collections.defaultdict(collections.Counter)            # word ending -> (cut, middle, form) -> words
        for w in sorted(words):                                          # sorted: the same build in every process
            if vocab.get(w + s):
                votes[w[-2:]][(0, "", s)] += 1                          # the text glues it as it is
                continue
            for k in (1, 2):
                stem = w[:-k]
                if len(stem) < 2 or not dead(w[-k:]):
                    continue
                best = collections.Counter()
                for t in ending:
                    if not t.startswith(stem) or not own(t, w, words):
                        continue
                    for f in forms:
                        if t.endswith(f) and len(t) - len(stem) - len(f) <= 4:
                            best[(k, t[len(stem):len(t) - len(f)], f)] += vocab[t]
                if best:                                        # the simplest join the text writes (fewest letters
                    pick = min(best, key=lambda x: (len(x[1]), -best[x]))   # inserted: நான்கை, not நான்கரை 4.5)
                    votes[w[-2:]][pick] += 1
                    break
        for end, c in sorted(votes.items()):
            # the most votes; a tie goes to the form the text writes as it is (never rewritten), then to the fewest
            # letters inserted (a tie broken by counting order made the build differ from process to process)
            k, mid, f = max(c, key=lambda x: (c[x], x == (0, "", s), -len(x[1]), -x[0], x[2]))
            n = c[(k, mid, f)]
            src = "number words"
            if n >= 2 and (k, mid, f) != (0, "", s):
                report[f"{end}+{s}"] = (k, mid, f, n, src)
                for w in sorted(words):
                    joined = w[:len(w) - k] + mid + f
                    if w.endswith(end) and not vocab.get(w + s) and own(joined, w, words) and joined != w:   # the
                                                                    # ending never vanishes (95ए is not पचानवे)
                        joins[w + s] = joined                           # never a form the text writes as it is
    return joins, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    a = ap.parse_args()
    core = importlib.import_module(f"frontend.questionnaire.generated.{a.lang}_core")
    joins, report = learn(a.lang, core, [core.cardinal(10 ** 3), core.cardinal(10 ** 5), core.cardinal(10 ** 7)])
    print(a.lang, "endings:", endings(a.lang, LANGS[a.lang]))
    for k, v in sorted(report.items(), key=lambda kv: -kv[1][3]):
        print(f"  {k:12} -> cut {v[0]}, middle {v[1]!r}, ending {v[2]!r}  ({v[3]} {v[4]})")
    print(" ", len(joins), "joins, e.g.", list(joins.items())[:8])


if __name__ == "__main__":
    main()
