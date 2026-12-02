import pytest

from .predict import evidence_probe, validate_inputs


def test_evidence_probes_cannot_change_heldout_evidence():
    rows = [{"id": "x", "split": "heldout", "evidence": [{"orig": "3 kg"}]}]
    assert evidence_probe(rows, "original") == rows
    with pytest.raises(ValueError, match="validation-only"):
        evidence_probe(rows, "none")
    validation = [dict(rows[0], split="validation")]
    assert evidence_probe(validation, "none")[0]["evidence"] == []


def test_unjudged_inputs_cannot_be_silently_scored_or_given_none_labels():
    rows = [{"id": "unjudged", "cands": []}]
    validate_inputs(rows, unlabeled=True)
    with pytest.raises(ValueError, match="explicit acceptable"):
        validate_inputs(rows, unlabeled=False)
    labeled = [dict(rows[0], acceptable=[])]
    validate_inputs(labeled, unlabeled=False)
    with pytest.raises(ValueError, match="without acceptable"):
        validate_inputs(labeled, unlabeled=True)


def test_prediction_inputs_reject_empty_and_duplicate_cohorts():
    for rows in ([], [{"id": "same"}, {"id": "same"}]):
        with pytest.raises(ValueError, match="unique inference"):
            validate_inputs(rows, unlabeled=True)
