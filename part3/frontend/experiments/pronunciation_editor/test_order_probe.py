from copy import deepcopy

import pytest

from dataset_generation.data.pronunciation_editor.context_order import pair_views
from dataset_generation.data.pronunciation_editor.context_scope import pair

from .order_probe import check_features, check_target


def test_probe_accepts_only_complete_exact_views_of_source_validation():
    parents = [pair(401+i, "en", "context", "validation", i) for i in range(360)]
    target = [v for p in parents for v in pair_views(p)]
    check_target(target, parents)
    with pytest.raises(ValueError, match="both order views"):
        check_target(target[:-1], parents)
    changed = deepcopy(target)
    changed[1]["original"]["text"] += " extra"
    with pytest.raises(ValueError, match="exact balanced views"):
        check_target(changed, parents)
    swapped = list(reversed(parents))
    with pytest.raises(ValueError, match="exact balanced views"):
        check_target(target, swapped)


def test_feature_parity_remaps_only_valid_bookkeeping_ids():
    rows = [{"id": "view", "parent_id": "parent"}]
    original = {"parent": {"id": "parent", "inputs": {"input_ids": [1, 2]}, "positions": [[1]], "plans": ["fixed"]}}
    rewritten = {"view": dict(original["parent"], id="view")}
    check_features(rows, original, rewritten)
    changed = deepcopy(rewritten); changed["view"]["inputs"]["input_ids"][0] = 9
    with pytest.raises(ValueError, match="never neural features"):
        check_features(rows, original, changed)
    changed = deepcopy(rewritten); changed["view"]["id"] = "wrong"
    with pytest.raises(ValueError, match="bookkeeping IDs"):
        check_features(rows, original, changed)
