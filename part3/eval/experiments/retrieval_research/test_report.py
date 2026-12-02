import pytest

from .report import analyze, metrics, paired


def rows():
    return [{"id": str(i), "reply_id": "same_reply" if i < 2 else "other", "cands": ["a", "b"],
                 "acceptable": ok, "pair": "hi-en", "lang": "hi", "tag": "MONEY", "level": "new_value"}
            for i, ok in enumerate(([1], [1], []))]


def test_abstention_is_not_counted_as_correct_and_oracle_is_explicit():
    got = metrics(rows(), [1, 1, 2])
    assert got["accuracy"] == 2/3
    assert got["reply_accuracy"] == 1/2
    assert got["precision"] == 1
    assert got["conditional_selection_accuracy"] == 1
    assert got["abstained"] == 1


def test_bootstrap_keeps_spans_from_one_reply_together():
    got = paired(rows(), [1, 1, 2], [0, 0, 0], 100)
    assert got["clusters"] == 2
    assert got["delta"] == 1/2
    assert got["span_delta"] == 2/3
    assert got == paired(rows(), [1, 1, 2], [0, 0, 0], 100)


def test_missing_predictions_cannot_silently_shrink_comparison():
    with pytest.raises(ValueError, match="favorable subset"):
        analyze(rows(), {"evidence": [{"id": "0", "pick": 1}]})


def test_selector_gain_does_not_establish_an_evidence_contribution():
    data = [dict(r, reply_id=r["id"], acceptable=[1]) for r in rows()]
    same = [{"id": r["id"], "pick": 1} for r in data]
    result = analyze(data, {"evidence": same, "no_evidence": same}, resamples=100)
    assert result["selection_gate_passes"]
    assert not result["evidence_contribution_gate_passes"]


def test_learned_gain_cannot_be_attributed_to_removing_obvious_invalid_candidates():
    data = [dict(r, reply_id=r["id"], acceptable=[1],
                 candidate_checks=[{"status": "reject"}, {"status": "unknown"}]) for r in rows()]
    picks = [{"id": r["id"], "pick": 1} for r in data]
    report = analyze(data, {"evidence": picks}, resamples=100)
    assert report["selection_gate_passes"]
    assert not report["guarded_selection_gate_passes"]
    assert report["slices"]["all"]["guarded_top_candidate"]["accuracy"] == 1
    # The guard abstains when all candidates fail. Abstention is not a correct reading.
    data = [dict(r, acceptable=[], candidate_checks=[{"status": "reject"}]*2) for r in data]
    report = analyze(data, {}, resamples=20)
    assert report["slices"]["all"]["guarded_top_candidate"]["abstained"] == len(data)
    assert report["slices"]["all"]["guarded_top_candidate"]["correct"] == 0
    with pytest.raises(ValueError, match="aligned"):
        analyze([dict(data[0], candidate_checks=[])], {})
    with pytest.raises(ValueError, match="missing from part"):
        analyze([data[0], rows()[1]], {})
