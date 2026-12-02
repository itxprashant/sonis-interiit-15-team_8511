"""CPU tests of the grid arithmetic and of the guidance rule (plain python / numpy)."""
import numpy as np
import pytest

from frontend.bridge import generate as G


def test_hold_frames_and_layout():
    assert G.hold_frames(0.30, 25.0, "full") == 8 and G.hold_frames(0.30, 25.0, "short") == 3 and G.hold_frames(0.5, 25.0, "short") == 8
    assert G.hold_frames(0.30, 25.0, None) == 0 and G.hold_frames(0.0, 25.0, "full") == 0
    lay = G.layout([50, 40, 30], [0.5, 0.3], 25.0, "full")
    assert lay["regions"] == [[0, 50], [63, 103], [111, 141]] and lay["holds"] == [[50, 63], [103, 111]] and lay["total"] == 141
    assert G.layout([10, 10], [0.5], 25.0, None)["holds"] == [None]
    with pytest.raises(ValueError):
        G.layout([10, 10], [], 25.0)


def test_schedule_writes_every_cell():
    steps = np.linspace(0, 1, 33).tolist()
    s = G.schedule(1000, steps)
    assert sum(s) == 1000 and len(s) == 32 and all(x >= 0 for x in s)


def test_tiled_repeats_a_short_pause():
    cols = np.arange(8).reshape(2, 4)
    t = G.tiled(cols, 6)
    assert t.shape == (2, 6) and (t[:, 4:] == cols[:, :2]).all() and (G.tiled(cols, 3) == cols[:, :3]).all()


def test_first_cap_cuts_only_the_first_sentence():
    budget = [(40, False)] * 5
    assert G.first_capped([[0, 1, 2, 3], [4]], budget, 100) == [[0, 1], [2, 3], [4]]
    assert G.first_capped([[0, 1], [2, 3, 4]], budget, 100) == [[0, 1], [2, 3, 4]]          # fits
    assert G.first_capped([[0], [1]], budget, 10) == [[0], [1]]                              # one phrase is never cut
    assert G.first_capped([[0, 1, 2, 3]], budget, None) == [[0, 1, 2, 3]]


def test_fitted_splits_over_long_calls():
    budget = [(300, False)] * 4
    assert G.fitted([[0, 1, 2, 3]], budget, 700) == [[0, 1], [2, 3]]
    assert G.fitted([[0]], [(900, True)], 700) == [[0]]


def test_plain_first():
    assert G.plain_first(True, 1) and not G.plain_first(False, 3)
    assert G.plain_first("several", 2) and not G.plain_first("several", 1)
    with pytest.raises(ValueError):
        G.plain_first("x", 2)


def test_equal_pushes_are_the_packages_guidance():
    rng = np.random.default_rng(4)
    c, t, u, q = (rng.normal(size=(3, 7)) for _ in range(4))
    for g in (2.0, 3.5):
        assert np.allclose(G.guided(c, t, u, g, g), c + g * (c - u))
        assert np.allclose(G.guided_both(c, t, q, u, g, g, 0.0), c + g * (c - u))
    assert not np.allclose(G.guided_both(c, t, q, u, 3.0, 3.0, 1.0), G.guided(c, t, u, 3.0, 3.0))
    assert np.allclose(G.guided_both(c, t, q, u, 3.0, 3.0, 1.0) - G.guided(c, t, u, 3.0, 3.0), q - u)
