"""PS Appendix A: the worked example and the encoding rules."""
import hashlib

import pytest

from eval.scoring.appendix_a import by_id, ci, draws, paired_ci, pooled_id, select


def test_worked_example():
    """Evaluation.md Appendix A: seed 123, facts_and_names, r = 1, n = 10 -> positions 0, 8, 1."""
    assert draws(123, "facts_and_names", 10, reps=1)[0][:3] == [0, 8, 1]


def test_select_hashes_seed_selection_id_and_excludes_own_team():
    ids = [pooled_id(t, f"r{k}") for t in ("teamA", "teamB", "us") for k in range(20)]
    got = select(4, "part3_replies_hi-en", ids, 25, exclude_team="us")
    h = lambda i: int(hashlib.sha256(f"4|part3_replies_hi-en|{i}".encode()).hexdigest(), 16)
    want = sorted((i for i in ids if not i.startswith("us/")), key=h)[:25]
    assert got == want and not any(i.startswith("us/") for i in got)
    assert select(4, "part3_replies_hi-en", ids[:5], 25) == sorted(ids[:5], key=h)      # fewer than m: all of them


def test_ids_sort_by_utf8_bytes_case_sensitive():
    assert by_id(["b", "B", "a/2", "a/10"]) == ["B", "a/10", "a/2", "b"]


def test_bad_inputs():
    with pytest.raises(ValueError): select(-1, "s", ["a"], 1)
    with pytest.raises(ValueError): select(4, "s", ["a", "a"], 1)
    with pytest.raises(ValueError): paired_ci(4, "facts_and_names", {"a": 1.0}, {"b": 1.0})


def test_ci_endpoints_and_pairing():
    x = {f"t/{k}": float(k % 3 == 0) for k in range(40)}
    mean, lo, hi = ci(4, "facts_and_names", x)
    assert mean == pytest.approx(14 / 40) and lo <= mean <= hi
    # the CI is positions 24 and 974 of the sorted replicate means, computed by hand here
    ids = by_id(x)
    reps = sorted(sum(x[ids[p]] for p in pos) / 40 for pos in draws(4, "facts_and_names", 40))
    assert (lo, hi) == (reps[24], reps[974])
    # paired against itself: every replicate difference is 0
    assert paired_ci(4, "facts_and_names", x, x) == (0.0, 0.0, 0.0)
    # a fixed baseline shifts the CI by that number
    m2, lo2, hi2 = paired_ci(4, "facts_and_names", x, 0.5)
    assert (m2, lo2, hi2) == pytest.approx((mean - 0.5, lo - 0.5, hi - 0.5))
