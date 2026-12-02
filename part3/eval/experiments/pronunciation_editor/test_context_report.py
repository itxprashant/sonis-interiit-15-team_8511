import pytest

from dataset_generation.data.pronunciation_editor.context_scope import pair
from frontend.editor.facts import plans

from .context_report import summarize
from .report import prediction


def test_clause_reports_recompute_flags_and_keep_a_failed_role_block():
    pairs = [pair(301+i, "en", "context", "validation", i) for i in range(4)]
    correct, wrong = [], []
    for p in pairs:
        for row in (p["original"], p["mutation"]):
            choices = plans(row["text"], row["lang"])
            correct.append(prediction(row, next(c for c in choices if c["operation"] == row["target_operation"])))
            choice = next(c for c in choices if c["operation"] == "DIGITS")
            wrong.append(dict(prediction(row, choice), complete_edit=True))
    result = summarize(pairs, {"correct": correct, "same_role": wrong}, [("correct", "same_role")])
    assert result["reports"]["same_role"]["slices"]["all"]["complete_edit"] == 4
    assert result["template_contrasts"]["correct_minus_same_role"]["improved_blocks"] == 2
    with pytest.raises(ValueError, match="complete unique"):
        summarize(pairs, {"incomplete": wrong[:-1]})
