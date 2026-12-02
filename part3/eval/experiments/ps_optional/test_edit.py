"""Laptop checks of the hole layout and the splice (§4.1)."""
import numpy as np

from eval.experiments.ps_optional import edit as E


def test_bounds():
    b = E.hole_bounds(T=100, s=40, e=49, margin=3, new_len=14)
    assert (b["a"], b["b_src"], b["n"], b["b_new"], b["shift"]) == (37, 53, 20, 57, 4)
    edge = E.hole_bounds(T=50, s=1, e=49, margin=3, new_len=10)
    assert edge["a"] == 0 and edge["b_src"] == 50 and edge["n"] == 10 + 1 + 0


def test_splice_keeps_outside_bit_for_bit():
    hop, xf = 10, 4
    rng = np.random.default_rng(0)
    src = rng.standard_normal(100 * hop).astype(np.float32)
    b = E.hole_bounds(T=100, s=40, e=49, margin=3, new_len=14)
    new = np.concatenate([src[:b["a"] * hop], rng.standard_normal(b["n"] * hop), src[b["b_src"] * hop:]]).astype(np.float32)
    out = E.splice(src, new, b, hop, xf)
    w = out["wave"]
    assert w.size == src.size + b["shift"] * hop
    assert np.array_equal(w[:out["kept_before"]], src[:out["kept_before"]])
    assert np.array_equal(w[out["kept_after"]:], src[out["src_after"]:])
    assert np.allclose(w[out["cut1"]:out["cut2"]], new[out["cut1"]:out["cut2"]])
