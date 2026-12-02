import pytest

from dataset_generation.data.pronunciation_editor.build import pair
from frontend.experiments.pronunciation_editor.consistency_sensitivity import (
    lattice,
    scale_probe,
)


def test_same_value_rescaling_excludes_the_missing_scale_zero_loss_solution():
    for lang in ("en", "hi", "ta"):
        for kind in ("money", "quantity"):
            changed, _ = lattice(scale_probe(lang, kind, "value"))
            equivalent, _ = lattice(scale_probe(lang, kind, "equivalent"))
            assert changed["counts"]["correct_operations_wrong_groups"] == 1
            assert equivalent["counts"]["correct_operations_wrong_groups"] == 0
            assert changed["counts"]["correct_pairs"] == equivalent["counts"]["correct_pairs"] == 1
            assert changed["counts"]["copy_pairs"] == equivalent["counts"]["copy_pairs"] == 1
            if kind == "quantity":
                assert equivalent["counts"]["both_wrong_noncopy_pairs"] == 0
            else:
                assert equivalent["counts"]["both_wrong_noncopy_pairs"] > 0  # wrong type remains; no universal remedy


def test_context_consistency_alone_cannot_distinguish_reversed_wrong_roles():
    result, _ = lattice(pair(804, "en", "context", "validation", 0))
    assert result["counts"]["correct_pairs"] == 1
    assert result["counts"]["both_wrong_noncopy_pairs"] == 1
    assert result["counts"]["copy_pairs"] == 1
    broken = scale_probe("en", "quantity", "equivalent")
    broken["relation"]["ratio"] = "2"
    with pytest.raises(ValueError, match="correct edits"):
        lattice(broken)
