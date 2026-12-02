"""PS Appendix A, verbatim: hash selection and the hash bootstrap. No random-number library."""
from __future__ import annotations

import hashlib


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def select(seed: int, selection: str, ids, m: int) -> list[str]:
    """Sort candidates by sha256('seed|selection|item_id'), ties by UTF-8 id; take the first m."""
    return sorted(ids, key=lambda i: (_h(f"{seed}|{selection}|{i}"), i.encode("utf-8")))[:m]


def bootstrap_draws(seed: int, measure: str, n: int, reps: int = 1000):
    """For r = 1..reps, the n positions drawn: sha256('seed|bootstrap|measure|r|j') mod n."""
    return [[_h(f"{seed}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)] for r in range(1, reps + 1)]


def ci(values: list[float]) -> tuple[float, float]:
    """Sorted 1,000 replicate values -> positions 24 and 974, no interpolation."""
    v = sorted(values)
    return v[24], v[974]


if __name__ == "__main__":   # the PS worked example: seed 123, facts_and_names, r=1, n=10 -> 0, 8, 1
    assert bootstrap_draws(123, "facts_and_names", 10, reps=1)[0][:3] == [0, 8, 1]
    print("worked example ok")
