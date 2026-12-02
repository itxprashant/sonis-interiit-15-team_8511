import pytest

from dataset_generation.data.pronunciation_editor.context_scope import pair
from dataset_generation.data.retrieval_research.supervision import write

from .transfer import evaluate_source_hash, target_pairs


def test_transfer_never_opens_confirmation_as_a_validation_diagnostic(tmp_path):
    path = tmp_path/"target.jsonl"
    rows = [pair(n, "en", "context", "confirmation", n) for n in range(101, 461)]
    write(path, rows)
    with pytest.raises(ValueError, match="never confirmation"):
        target_pairs(path, [], [])


def test_transfer_evaluation_hash_ignores_driver_metadata_but_detects_inference_change(tmp_path):
    path = tmp_path/"driver.py"
    path.write_text("dataset = 'v1'\ndef evaluate(x):\n    return x + 1\n")
    before = evaluate_source_hash(path)
    path.write_text("dataset = 'v2'\ndef evaluate(x):\n    return x + 1\n")
    assert evaluate_source_hash(path) == before
    path.write_text("dataset = 'v2'\ndef evaluate(x):\n    return x + 2\n")
    assert evaluate_source_hash(path) != before
