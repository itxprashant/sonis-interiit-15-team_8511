"""How much of the renderer is declared rules and how much is Python, by v5 class.

    python -m frontend.common.reading.rulebook.report

Which rules read the facts of the eval set: ``frontend/experiments/rulebook_parity/coverage.py``.
"""
from __future__ import annotations

import collections

from frontend.common.reading.rulebook import rulebook


def inventory():
    rb = rulebook()
    rows = collections.defaultdict(lambda: collections.Counter())
    for stages in rb.data["parse"].values():
        for rules in stages.values():
            for r in rules:
                rows[r["class"]]["parse: resolver" if r["resolver"] else "parse: declared"] += 1
    for L in rb.data["languages"]:
        for r in L["readers"].values():
            rows[r["class"] or "language"]["read: resolver" if r["resolver"] else "read: declared"] += 1
        rows["(hooks)"][f"hook ({L['code']})"] += len(L["hooks"])
    cols = ["parse: declared", "parse: resolver", "read: declared", "read: resolver"]
    print(f"{'class':<10}" + "".join(f"{c:>17}" for c in cols))
    for cls in sorted(rows):
        if cls == "(hooks)":
            continue
        print(f"{cls:<10}" + "".join(f"{rows[cls][c]:>17}" for c in cols))
    print("hooks (Python, need the neighbouring words):", dict(rows["(hooks)"]))


if __name__ == "__main__":
    inventory()
