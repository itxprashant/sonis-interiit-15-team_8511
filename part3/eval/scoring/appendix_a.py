"""PS Appendix A (Evaluation.md): hash selection and the hash bootstrap, with no random-number library.

Every random choice of the end-term evaluation goes through here: which pooled replies are read (`select`, selections
`part3_replies_hi-en` / `part3_replies_ta-en`, 25 each) and every 95 % CI (`ci`, `paired_ci`; Part 3 keys
`facts_and_names`, `mixed_language_reading`). The seed is the published one on the locked outputs and 4 on dev runs.

Encoding (Appendix A, step 1): UTF-8 text joined by literal `|`, no spaces, no BOM, no newline; integers in decimal
without leading zeros; pooled items are `team_id/item_id`. Ties and item order use ascending UTF-8 byte order of the ID.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

REPS = 1000
LO, HI = 24, 974                      # zero-based positions of the CI endpoints among the 1,000 sorted replicates
PART3_REPLIES = {"hi-en": "part3_replies_hi-en", "ta-en": "part3_replies_ta-en"}
PART3_M = 25


def _h(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def _seed(seed: int) -> str:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"the seed is a nonnegative integer, got {seed!r}")
    return str(seed)


def pooled_id(team_id: str, item_id: str) -> str:
    return f"{team_id}/{item_id}"


def by_id(ids: Iterable[str]) -> list[str]:
    """IDs in ascending UTF-8 byte order (case-sensitive)."""
    return sorted(ids, key=lambda i: i.encode("utf-8"))


def select(seed: int, selection: str, ids: Iterable[str], m: int, exclude_team: str | None = None) -> list[str]:
    """The first m candidates by sha256('seed|selection|item_id'), ties by UTF-8 ID; all of them when fewer than m.

    `exclude_team` drops pooled IDs `exclude_team/...` (every selection excludes the team's own items)."""
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be unique")
    if exclude_team is not None:
        ids = [i for i in ids if not i.startswith(f"{exclude_team}/")]
    s = _seed(seed)
    return sorted(ids, key=lambda i: (_h(f"{s}|{selection}|{i}"), i.encode("utf-8")))[:m]


def draws(seed: int, measure: str, n: int, reps: int = REPS) -> list[list[int]]:
    """For r = 1..reps, the n zero-based positions drawn: sha256('seed|bootstrap|measure|r|j') mod n, j = 0..n-1."""
    if n <= 0:
        raise ValueError("no eligible items")
    s = _seed(seed)
    return [[_h(f"{s}|bootstrap|{measure}|{r}|{j}") % n for j in range(n)] for r in range(1, reps + 1)]


def _mean(v: list[float]) -> float:
    return sum(v) / len(v)


def paired_ci(seed: int, measure: str, x: Mapping[str, float], b: Mapping[str, float] | float = 0.0
              ) -> tuple[float, float, float]:
    """(x - b, lo, hi): the measure as an average over items and its Appendix A 95 % CI.

    `x` maps item ID -> the item's score for the system. `b` is the baseline's score per item on the same IDs (paired:
    one set of draws serves both), or a fixed number (voice gain's 0.5; 0 gives the CI of x itself)."""
    ids = by_id(x)
    if isinstance(b, Mapping):
        if set(b) != set(x):
            raise ValueError(f"paired measure needs the same items: {len(set(x) ^ set(b))} IDs differ")
        d = [x[i] - b[i] for i in ids]
    else:
        d = [x[i] - b for i in ids]
    reps_d = sorted(_mean([d[k] for k in pos]) for pos in draws(seed, measure, len(ids)))
    return _mean(d), reps_d[LO], reps_d[HI]


def ci(seed: int, measure: str, x: Mapping[str, float]) -> tuple[float, float, float]:
    """(mean, lo, hi) of one system's per-item scores."""
    return paired_ci(seed, measure, x, 0.0)
