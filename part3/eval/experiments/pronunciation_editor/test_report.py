import copy

import pytest

from dataset_generation.data.pronunciation_editor.build import pair
from frontend.editor.facts import plans

from .report import paired_interval, prediction, report, rule_pick


def oracle(pairs):
    result = []
    for p in pairs:
        for side in ("original", "mutation"):
            r = p[side]
            chosen = next(x for x in plans(r["text"], r["lang"]) if x["fact"] == r["target_fact"]
                          and [x["start"], x["end"]] == r["target_span"])
            result.append(prediction(r, chosen))
    return result


def test_copy_cannot_pass_consistency_and_forged_success_is_recomputed():
    rows = [pair(842, "hi", "identifier", "validation", 0)]
    predictions = [dict(prediction(rows[0][k], plans(rows[0][k]["text"], "hi")[0]), complete_edit=True)
                   for k in ("original", "mutation")]
    result = report(rows, predictions)
    assert result["pairs"]["relation_consistent"] == 0
    assert result["slices"]["all"]["complete_edit"] == 0
    with pytest.raises(ValueError, match="complete unique"):
        report(rows, predictions[:1])


def test_constructed_pair_oracle_and_semantics_are_separate_from_surface_strings():
    rows = [pair(842, "ta", "context", "validation", 0), pair(258, "en", "money", "validation", 12)]
    predictions = oracle(rows)
    result = report(rows, predictions)
    assert result["pairs"]["both_correct"] == result["pairs"]["relation_consistent"] == 2
    assert paired_interval(rows, predictions, predictions)["ci95"] == [0., 0.]


def test_rule_baseline_ignores_target_annotations():
    row = pair(482, "ta", "money", "validation", 12)["original"]
    altered = copy.deepcopy(row)
    altered.update(target_fact={"forged": True}, target_operation="COPY", target_span=[0, 0], kind="identifier")
    assert rule_pick(altered) == rule_pick(row)
    assert rule_pick(row)["operation"] == "MONEY"
