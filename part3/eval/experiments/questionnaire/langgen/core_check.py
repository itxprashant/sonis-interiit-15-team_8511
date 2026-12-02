"""Pre-registered test 2: the generated number core against the hand verbalisers (Hindi, Tamil), on the check numbers
and 500 seeded random numbers, compared with the strict scorer's spelling folds.

    python -m eval.experiments.questionnaire.langgen.core_check --lang ta
"""
from __future__ import annotations

import argparse
import importlib
import random

from eval.experiments.questionnaire.langgen.ask import numbers
from eval.scoring.text import appears_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--show", type=int, default=8)
    a = ap.parse_args()
    gen = importlib.import_module(f"frontend.questionnaire.generated.{a.lang}_core")
    hand = importlib.import_module("frontend.common.reading.verbalisers." + {"hi": "hindi", "ta": "tamil"}[a.lang])
    rnd = random.Random(500)
    ns = [n for n, role in numbers() if role == "check"]
    ns += [rnd.choice([rnd.randint(0, 99), rnd.randint(100, 999), rnd.randint(1000, 99999), rnd.randint(10 ** 5, 10 ** 7 - 1),
                       rnd.randint(10 ** 7, 99 * 10 ** 7)]) for _ in range(500)]
    ok, bad = 0, []
    for n in ns:
        g, h = gen.cardinal(n), hand.cardinal(n)
        same = g == h or (appears_in(h, g) and appears_in(g, h))
        ok += same
        if not same:
            bad.append((n, g, h))
    print(f"{a.lang}: {ok}/{len(ns)} = {100 * ok / len(ns):.1f}% equal under the scorer's folds (pass mark 90%)")
    for n, g, h in bad[:a.show]:
        print(f"  {n:>12,}  gen  {g}\n                hand {h}")


if __name__ == "__main__":
    main()
