"""One table of what each language fills, and the gate of docs/plans/rules_decoupling.md section 5.4 step 4.

    python -m eval.experiments.questionnaire.langgen.cue_check --langs hi,ta,te,kn [--hand hi,ta]

Per language it reads the language's rules root (``outputs/questionnaire/langgen/rules_<code>`` when it exists, else the hand rule book
``frontend/renderer/rules``) and counts, for every lexicon the language declares rows for, every ``language()`` key it sets and every
``table()`` it declares, how many rows it has. It fails (exit 1) when a lexicon that both Hindi and Tamil fill in the hand rule book is
empty for another language of ``--langs``. For the languages of ``--hand`` (hi, ta: the hand-written ones) whose generated root exists, it
prints the recall of the hand list per lexicon: the share of the hand rows the generated language also has (rows are compared
lower-case; native rows count when equal), and how many rows only the answers have (a sample for native review).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval.experiments.questionnaire.langgen.cue_probes import own_rows

ROOT = Path(__file__).resolve().parents[4]
RULES = ROOT / "frontend" / "renderer" / "rules"
VARIANTS = ROOT / "outputs" / "questionnaire" / "langgen"
KEYS = ("duration_style", "letter_names", "translit", "sentence_marks", "symbols", "reads_codes", "minute_word")
TABLES = ("part_word", "day_parts", "marks", "joins")


def engine_of(root: Path):
    from frontend.renderer.book import build
    from frontend.renderer.engine import Engine
    return Engine(build(root))


def counts(E, code) -> dict:
    """{"lex": {name: rows + stems}, "keys": {key: set?}, "tables": {name: size}} of one language in one engine"""
    lex = {}
    for name in E.lexicons:
        n = len(own_rows(E, code, name)) + len(own_rows(E, code, name, stems=True))
        if n:
            lex[name] = n
    L = E.languages.get(code, {})
    keys = {k: (("yes" if L.get(k) else "no") if k in L else "-") for k in KEYS if k != "minute_word"}     # declared true / declared false / not declared
    keys["minute_word"] = "yes" if "minute_word" in L.get("terms", {}) else "-"
    if "duration_style" in L:
        keys["duration_style"] = L["duration_style"]
    tabs = {t: len(E.tables.get(code, {}).get(t, ())) for t in TABLES}
    return {"lex": lex, "keys": keys, "tables": tabs}


def recall(hand, gen, code, name):
    h = {r.lower() for r in own_rows(hand, code, name) + own_rows(hand, code, name, stems=True)}
    g = {r.lower() for r in own_rows(gen, code, name) + own_rows(gen, code, name, stems=True)}
    return (len(h & g), len(h), len(g - h)) if h else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="hi,ta,te,kn")
    ap.add_argument("--hand", default="hi,ta", help="the hand-written languages: their rows in the hand rule book are the reference")
    ap.add_argument("--variants", default=str(VARIANTS), help="folder of rules_<code> roots")
    a = ap.parse_args()
    langs, hand = a.langs.split(","), a.hand.split(",")
    hand_E = engine_of(RULES)
    engines = {}
    for c in langs:
        root = Path(a.variants) / f"rules_{c}"
        engines[c] = (engine_of(root), "generated") if root.exists() else (hand_E, "hand rule book")
    cs = {c: counts(*engines[c][:1], c) for c in langs}
    names = sorted({n for c in langs for n in cs[c]["lex"]} | {n for n in hand_E.lexicons if all(own_rows(hand_E, h, n) for h in hand)})
    print(f"{'lexicon':28}" + "".join(f"{c:>6}" for c in langs))
    for n in names:
        print(f"{n:28}" + "".join(f"{cs[c]['lex'].get(n, 0):>6}" for c in langs))
    print("\nlanguage() keys")
    for k in KEYS:
        print(f"{k:28}" + "".join(f"{cs[c]['keys'][k]:>6}" for c in langs))
    print("\ntable()")
    for t in TABLES:
        print(f"{t:28}" + "".join(f"{cs[c]['tables'][t]:>6}" for c in langs))
    print("\nrules root: " + ", ".join(f"{c} = {engines[c][1]}" for c in langs))
    both = [n for n in hand_E.lexicons if all(own_rows(hand_E, h, n) or own_rows(hand_E, h, n, stems=True) for h in hand)]
    bad = [(n, c) for n in both for c in langs if c not in hand and not cs[c]["lex"].get(n)]
    for c in langs:
        if c in hand and engines[c][1] == "generated":
            print(f"\nrecall of the hand list, {c}: lexicon  hand rows found / hand rows  (rows only the answers have)")
            for n in both:
                r = recall(hand_E, engines[c][0], c, n)
                if r:
                    print(f"  {n:28}{r[0]:>4}/{r[1]:<4} (+{r[2]})  {r[0] / r[1]:.0%}")
    if bad:
        print("\nFAIL: lexicons that hi and ta both fill and these languages leave empty:")
        for n, c in bad:
            print(f"  {c}: {n}")
        sys.exit(1)
    print("\nOK: every lexicon that hi and ta both fill has rows in " + ", ".join(c for c in langs if c not in hand))


if __name__ == "__main__":
    main()
