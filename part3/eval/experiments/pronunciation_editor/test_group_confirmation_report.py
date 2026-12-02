from copy import deepcopy

import pytest

from dataset_generation.data.pronunciation_editor.group_confirmation import context_pair
from eval.experiments.pronunciation_editor.group_confirmation_report import (
    RAW_POLICIES,
    block_interval,
    summarize,
)
from eval.experiments.pronunciation_editor.report import prediction
from frontend.editor.facts import plans


def test_frozen_comparisons_recompute_flags_and_preserve_family_and_clause_units():
    pairs = [context_pair(530804+31*i, "en", "context", i, 0) for i in range(4)]
    rows = [r for p in pairs for r in (p["original"], p["mutation"])]
    perfect = []
    for r in rows:
        p = next(p for p in plans(r["text"], r["lang"]) if p["fact"] == r["target_fact"])
        perfect.append(dict(prediction(r, p), complete_edit=False))  # poison stored flags
    values = {name: deepcopy(perfect) for name in (*RAW_POLICIES, "frozen_json_program", "incumbent_fixes")}
    wrong = next(p for p in plans(rows[0]["text"], "en") if p["operation"] == "QUANTITY")
    values["group_consistency"][0] = dict(prediction(rows[0], wrong), complete_edit=True)
    report, predictions = summarize(pairs, values, "context")
    assert report["reports"]["group_augmentation"]["slices"]["all"]["complete_edit"] == 8
    assert report["reports"]["group_consistency"]["slices"]["all"]["complete_edit"] == 7
    primary = report["contrasts"]["group_consistency_minus_group_augmentation"]
    assert primary["family"]["delta"] == -1/8 and primary["family"]["families"] == 4
    assert primary["language_blocks"]["delta"] == -1/8
    assert primary["structural_blocks"]["blocks"] == 4
    assert len(report["asserted_role_position"]["first"]) == len(predictions)
    assert report["primary_representation_contrast"] == "group_augmentation_minus_index_augmentation"
    values["group_augmentation"].pop()
    with pytest.raises(ValueError, match="complete unique"):
        summarize(pairs, values, "context")


def test_unequal_format_blocks_keep_row_weights_and_disclose_equal_block_effect():
    groups = {"a": [{"id": i} for i in (0, 1, 2)], "b": [{"id": 3}]}
    checked = {"left": {0: True, 1: True, 2: True, 3: False},
                   "right": {0: False, 1: False, 2: False, 3: True}}
    result = block_interval(groups, checked, "left", "right", name="fixture")
    assert result["delta"] == .5 and result["equal_block_delta"] == 0
    assert result["blocks"] == 2 and result["improved_blocks"] == result["regressed_blocks"] == 1
    assert result == block_interval(groups, checked, "left", "right", name="fixture")
