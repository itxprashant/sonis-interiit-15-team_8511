import pytest

from dataset_generation.data.retrieval_research.supervision import (
    candidate_judging,
    read,
    write,
)

from .agentic_cycle import comparison
from .source_baseline import joint_candidates


def example(identity="amount", text="3 अरब डॉलर"):
    return {"id": identity, "orig": text, "lang": "hi", "tag": "MONEY", "split": "validation",
                "pair": "hi-en", "raw_text_sha256": identity, "reply_id": identity, "level": "unseen_meaning",
                "words": text.split()}


def test_joint_comparison_retains_abstentions_and_empty_incumbent(tmp_path):
    covered, uncovered, failed = example(), example("symbol", "$3"), example("empty", "$")
    rows, predictions = joint_candidates([covered, uncovered, failed], [
        dict(covered, cands=["तीन रुपये अरब डॉलर"]), dict(uncovered, cands=["तीन डॉलर"]), dict(failed, cands=[])])
    path = tmp_path/"predictions.jsonl"
    write(path, predictions)
    candidate_judging(rows, path, tmp_path/"pending")
    pending = read(tmp_path/"pending/unlabeled_decisions.jsonl")
    assert pending[2]["cands"] == []
    labeled = [dict(row, acceptable=accepted) for row, accepted in zip(pending, [[1], [0], []])]
    report = comparison(labeled, 3, ["source_preserving"], resamples=20)
    scores = report["slices"]["all"]
    assert scores["source_preserving"]["abstained"] == 2
    assert scores["regex"]["correct"] == 1
    assert scores["final_with_regex_fallback"]["correct"] == 2
    assert report["correct_of_requested"]["final_with_regex_fallback"] == 2/3


def test_refuses_misaligned_source_or_incumbent():
    row = example()
    baseline = dict(row, cands=["तीन डॉलर"])
    for changed in (dict(baseline, orig="4 अरब डॉलर"), dict(baseline, pair="ta-en"),
                    dict(baseline, raw_text_sha256="other")):
        with pytest.raises(ValueError, match="different source"):
            joint_candidates([row], [changed])
    for rows, candidates in (([row, row], [baseline]), ([row], [baseline, baseline]), ([row], [])):
        with pytest.raises(ValueError, match="IDs"):
            joint_candidates(rows, candidates)
    with pytest.raises(ValueError, match="zero or one"):
        joint_candidates([row], [dict(baseline, cands=["one", "two"])])
