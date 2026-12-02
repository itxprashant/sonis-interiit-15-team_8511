"""Per-listener clip order: the Appendix A hash order, repaired so the two versions of a reply are never adjacent."""
from __future__ import annotations

from eval.scoring import appendix_a as A


def _bad(order, reply_of):
    return [i for i in range(1, len(order)) if reply_of[order[i]] == reply_of[order[i - 1]]]


def listening_order(seed: int, listener: str, reply_of: dict[str, str]) -> list[str]:
    """`reply_of` maps clip code -> pooled id. Hash order by Appendix A `select`; the first adjacent pair of one reply is
    broken by the first swap (scanning on from the pair, then from the start) that lowers the number of such pairs."""
    order = A.select(seed, f"listening_order/{listener}", list(reply_of), len(reply_of))
    n = len(order)
    for _ in range(n * n):
        bad = _bad(order, reply_of)
        if not bad:
            return order
        i = bad[0]
        for k in [*range(i + 1, n), *range(i - 1)]:
            order[i], order[k] = order[k], order[i]
            if len(_bad(order, reply_of)) < len(bad):
                break
            order[i], order[k] = order[k], order[i]
        else:
            break
    if _bad(order, reply_of):
        raise ValueError("no order keeps the two versions of a reply apart")
    return order
