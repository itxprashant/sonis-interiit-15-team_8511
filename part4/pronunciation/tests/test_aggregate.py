"""Clip-score aggregation: the frozen worst1 and the two ablations."""
import pytest

from pronunciation.models import AGGREGATES, aggregate


def test_worst1_is_the_lowest_confidence():
    assert aggregate([0.9, 0.2, 0.7, 0.95], "worst1") == pytest.approx(0.2)


def test_worst10_mean_of_lowest_three_when_short():
    assert aggregate([0.9, 0.2, 0.7, 0.95, 0.5], "worst10") == pytest.approx((0.2 + 0.5 + 0.7) / 3)


def test_mean_and_empty_and_unknown():
    assert aggregate([0.2, 0.4], "mean") == pytest.approx(0.3)
    assert aggregate([], "worst1") is None
    with pytest.raises(ValueError):
        aggregate([0.5], "worst5")
    assert AGGREGATES[0] == "worst1"
