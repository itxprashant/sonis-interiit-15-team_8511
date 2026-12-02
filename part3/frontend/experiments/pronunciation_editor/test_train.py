import functools
import operator

import pytest

from dataset_generation.data.pronunciation_editor.build import pair

from .train import capped, schedule, validate_inputs


def test_training_refuses_confirmation_and_cross_split_numerical_leakage():
    training = [pair(321, "en", "quantity", "train", 0)]
    validation = [pair(642, "ta", "identifier", "validation", 0)]
    validate_inputs(training, validation)
    with pytest.raises(ValueError, match="provenance"):
        validate_inputs(training, [pair(642, "ta", "identifier", "confirmation", 0)])
    with pytest.raises(ValueError, match="leakage"):
        validate_inputs(training, [pair(321, "ta", "identifier", "validation", 0)])


def test_matched_schedule_and_compatibility_cap_preserve_cells():
    pairs = [pair(n, lang, kind, "train", n % 2) for n in range(401, 405)
             for lang in ("hi", "ta") for kind in ("money", "context")]
    subset = capped(pairs, 1)
    assert len(subset) == 4
    assert {(p["original"]["lang"], p["original"]["kind"]) for p in subset} == {
        (lang, kind) for lang in ("hi", "ta") for kind in ("money", "context")}
    assert schedule(4, 10, 3) == schedule(4, 10, 3)
    assert sorted(functools.reduce(operator.iadd, schedule(4, 4, 3), [])) == sorted(list(range(4))*3)


def test_a_wrong_relation_or_changed_context_cannot_supply_consistency_supervision():
    import copy
    training = [pair(321, "en", "money", "train", 0)]
    validation = [pair(642, "ta", "identifier", "validation", 0)]
    broken = copy.deepcopy(training)
    broken[0]["relation"]["ratio"] = "2"
    with pytest.raises(ValueError, match="contradicts"):
        validate_inputs(broken, validation)
    broken = copy.deepcopy(training)
    broken[0]["mutation"]["text"] += " changed"
    with pytest.raises(ValueError, match="surrounding"):
        validate_inputs(broken, validation)
