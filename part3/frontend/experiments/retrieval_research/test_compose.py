import copy

import pytest

from frontend.retrieval.constraints import check_reading

from .compose import SYSTEMS, compose


def cohort():
    rows = [{"id": "money", "split": "validation", "tag": "MONEY", "lang": "hi", "orig": "8 डॉलर"},
            {"id": "range", "split": "validation", "tag": "RANGE", "lang": "en", "orig": "3 to 4"},
            {"id": "ordinary", "split": "validation", "tag": "CARDINAL", "lang": "en", "orig": "3"},
            {"id": "failed", "split": "validation", "tag": "MONEY", "lang": "en", "orig": "$3"}]
    rows = [dict(row, pair="hi-en") for row in rows]
    base_text = ["आठ रुपये डॉलर", "three to four", "three", "three dollars"]
    beams = [["आठ रुपये डॉलर", "आठ डॉलर"], ["3 4", "three to four"], ["four", "three"], []]
    baseline = [dict(row, cands=[text]) for row, text in zip(rows, base_text)]
    pending = [dict(row, cands=texts, candidate_checks=[check_reading(row, s) for s in texts])
               for row, texts in zip(rows, beams)]
    predictions = [{"id": row["id"], "pick": 0, "logits": [1.0]+[0.0]*len(row["cands"])} for row in pending]
    return rows, baseline, pending, {"evidence": predictions, "no_evidence": copy.deepcopy(predictions)}


def test_fixed_router_preserves_source_numbers_and_other_tags_and_failed_inputs():
    decorated, predictions, counts = compose(*cohort())
    cases = {r["id"]: r["system_readings"] for r in decorated}
    assert all(tuple(r["system_readings"]) == SYSTEMS for r in decorated)
    assert cases["money"]["routed_evidence"] == "आठ डॉलर"
    assert cases["range"]["guarded_top"] == "three to four"
    assert cases["range"]["routed_evidence"] == "3 4"
    assert cases["ordinary"]["evidence"] == "four"
    assert cases["ordinary"]["routed_evidence"] == "three"
    assert cases["failed"]["evidence"] is None
    assert cases["failed"]["routed_evidence"] == "three dollars"
    assert len(predictions) == 4
    assert counts == {"requested": 4, "source_branch": 1, "eligible_reader_calls": 2}


@pytest.mark.parametrize("mutation,match", [
    ("subset", "complete unique evidence"), ("source", "different source"),
    ("labels", "unjudged"), ("guard", "literal checks"),
    ("selection", "logits and argmax"), ("heldout", "validation source"),
])
def test_composition_rejects_subset_or_misaligned_inference(mutation, match):
    rows, baseline, pending, predictions = cohort()
    if mutation == "subset":
        predictions["evidence"] = predictions["evidence"][:-1]
    elif mutation == "source":
        pending[0]["orig"] = "9 डॉलर"
    elif mutation == "labels":
        pending[0]["acceptable"] = []
    elif mutation == "guard":
        pending[1]["candidate_checks"][0]["status"] = "pass"
    elif mutation == "selection":
        predictions["evidence"][0]["pick"] = 1
    else:
        rows[0]["split"] = "heldout"
    with pytest.raises(ValueError, match=match):
        compose(rows, baseline, pending, predictions)
