import pytest

from dataset_generation.data.pronunciation_editor.context_order import pair_views
from dataset_generation.data.pronunciation_editor.context_scope import pair
from frontend.editor.facts import plans
from frontend.experiments.pronunciation_editor.positional_context import choose

from .order_report import paired_interval, summarize
from .report import prediction


def test_rewrites_share_parent_bootstrap_units_and_base_template_blocks():
    pairs = [v for i in range(4) for v in pair_views(pair(401+i, "en", "context", "validation", i))]
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    correct = [prediction(r, next(p for p in plans(r["text"], r["lang"])
                                 if p["operation"] == r["target_operation"])) for r in rows]
    last = [dict(prediction(r, choose(r, "last")), complete_edit=True) for r in rows]
    result = summarize(pairs, {"correct": correct, "last": last}, [("correct", "last")])
    assert result["reports"]["last"]["slices"]["all"]["accuracy"] == .5
    assert result["by_order"]["last"]["as_written"]["slices"]["all"]["accuracy"] == 1.
    assert result["by_order"]["last"]["reordered"]["slices"]["all"]["accuracy"] == 0.
    assert result["contrasts"]["correct_minus_last"]["families"] == 4
    assert result["contrasts"]["correct_minus_last"]["delta"] == .5
    assert result["template_contrasts"]["correct_minus_last"]["blocks"] == 2
    assert len(result["by_order_block"]["last"]) == 4
    with pytest.raises(ValueError, match="complete unique"):
        paired_interval(pairs, correct, last[:-1])
    with pytest.raises(ValueError, match="both order views"):
        paired_interval(pairs[:-1], correct, last)
