"""Does borrowing help where a language's evidence is thin? (fixed before running, 30 Nov; no gold is read)

For each Dravidian language L and each cluster model m: L's structural decisions from m's answers alone (own), and the
same with borrowing on (relatives: the other languages' decisions from all answers; L's relatedness weights from its
thin decisions). Both are compared with L's decisions from all answers, on the decisions the full answers decide.
Only the cluster models' answers are used (sarvam, gemma4_e4b, qwen27b).

    python -m eval.experiments.questionnaire.langgen.borrow_eval
"""
from __future__ import annotations

import collections
import copy
import importlib
import json

from eval.experiments.questionnaire.langgen import borrow as B
from eval.experiments.questionnaire.langgen import round12 as R12
from eval.experiments.questionnaire.langgen import shapes as S
from eval.experiments.questionnaire.langgen.answers import load
from eval.experiments.questionnaire.langgen.emit import VARIANTS

CLUSTER = ["sarvam", "gemma4_e4b", "qwen27b"]


def decisions(code, models, active):
    """{key: chosen option} of one language from the given models' answers (no files written)"""
    votes = load(code, models)
    core = importlib.import_module(f"frontend.questionnaire.generated.{code}_core")
    words, _ = S.words(code, votes)
    B.ACTIVE[0] = active
    for k in [k for k in B.CHOSEN if k[0] == code]:
        del B.CHOSEN[k]
    B.OWN.pop(code, None)
    try:
        S.learn(code, votes, core, words)
        R12.names(code, votes, core)
    finally:
        B.ACTIVE[0] = False
    return {k[1]: v for k, v in B.CHOSEN.items() if k[0] == code}, copy.deepcopy(B.OWN.get(code, {}))


def main():
    codes = ["hi", "ta", "te", "kn"]
    full, full_own = {}, {}
    for code in codes:                                     # every language from all cluster answers, nothing borrowed
        full[code], full_own[code] = decisions(code, CLUSTER, False)
    rows, tally = [], collections.Counter()
    for code in ("ta", "te", "kn"):
        ref = {k: full[code][k] for k, r in full_own[code].items() if r["decided"]}
        for m in CLUSTER:
            own, thin = decisions(code, [m], False)
            B.SAVED.clear()
            B.SAVED.update({c: full_own[c] for c in codes if c != code})
            B.SAVED[code] = thin
            borrowed, _ = decisions(code, [m], True)
            for k, want in ref.items():
                o, b = own.get(k), borrowed.get(k)
                tally[("own", code)] += o == want
                tally[("borrow", code)] += b == want
                tally[("n", code)] += 1
                if o != b:
                    rows.append({"lang": code, "model": m, "key": k, "full": want, "own": o, "borrowed": b,
                                     "thin": thin.get(k, {}).get("counts")})
    for code in ("ta", "te", "kn"):
        n = tally[("n", code)]
        print(f"{code}: one model's answers agree with all answers on {tally[('own', code)]}/{n} decisions alone, "
              f"{tally[('borrow', code)]}/{n} with borrowing")
    n = sum(tally[("n", c)] for c in ("ta", "te", "kn"))
    print(f"all: own {sum(tally[('own', c)] for c in ('ta', 'te', 'kn'))}/{n}, borrowed {sum(tally[('borrow', c)] for c in ('ta', 'te', 'kn'))}/{n}")
    for r in rows:
        print("  changed:", json.dumps(r, ensure_ascii=False))
    with open(VARIANTS / "borrow_eval.json", "w") as _fh:
        json.dump({"rows": rows, "tally": {f"{a}|{b}": v for (a, b), v in tally.items()}},
                  _fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
