from scoring.appendix_a import ci, draws, pair_id, select, utf8_sorted


def test_ps_worked_example():
    # PS Appendix A worked example: seed 123, facts_and_names, r = 1, n = 10 -> positions 0, 8, 1
    assert draws(123, "facts_and_names", 1, 10)[:3] == [0, 8, 1]


def test_draws_deterministic_and_in_range():
    d = draws(7, "part4_word_identification", 3, 57)
    assert d == draws(7, "part4_word_identification", 3, 57)
    assert len(d) == 57 and all(0 <= x < 57 for x in d)


def test_select_order_and_ties():
    ids = [f"t{i}" for i in range(20)]
    top = select(5, "part2_items_hi", ids, 5)
    assert len(top) == 5 and top == select(5, "part2_items_hi", list(reversed(ids)), 5)


def test_utf8_order_and_pair_id():
    assert utf8_sorted(["b", "B", "a", "é"]) == ["B", "a", "b", "é"]
    assert pair_id("teamB/c2", "teamA/c9") == "teamA/c9~teamB/c2"


def test_ci_positions():
    lo, hi = ci(list(range(1000))[::-1])
    assert (lo, hi) == (24, 974)
