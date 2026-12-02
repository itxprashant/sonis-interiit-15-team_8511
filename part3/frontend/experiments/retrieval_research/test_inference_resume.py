import json

import pytest

from .llm import complete_rows, request_hash, spoken_token_allowed


def test_partial_last_record_is_repaired_without_losing_completed_requests(tmp_path):
    p = tmp_path / "result.jsonl"
    good = json.dumps({"id": "a", "texts": ["एक"]}, ensure_ascii=False).encode() + b"\n"
    p.write_bytes(good + b'{"id": "b", "texts": ["')
    assert set(complete_rows(p)) == {"a"}
    assert p.read_bytes() == good


def test_corrupt_complete_record_and_duplicate_ids_are_rejected(tmp_path):
    p = tmp_path / "result.jsonl"
    p.write_text('broken\n{"id":"a"}\n')
    with pytest.raises(ValueError):
        complete_rows(p)
    p.write_text('{"id":"a"}\n{"id":"a"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        complete_rows(p)


def test_request_hash_is_order_independent_and_content_sensitive():
    assert request_hash({"id": "x", "prompt": "a"}) == request_hash({"prompt": "a", "id": "x"})
    assert request_hash({"id": "x", "prompt": "a"}) != request_hash({"id": "x", "prompt": "b"})


def test_complete_last_record_without_newline_is_safe_to_append(tmp_path):
    p = tmp_path / "result.jsonl"
    p.write_text('{"id":"a"}')
    assert set(complete_rows(p)) == {"a"}
    with p.open("a") as f:
        f.write('{"id":"b"}\n')
    assert set(complete_rows(p)) == {"a", "b"}


def test_spoken_mask_keeps_native_words_but_excludes_all_three_digit_scripts():
    assert spoken_token_allowed("तीन")
    assert spoken_token_allowed("மூன்று")
    assert spoken_token_allowed(" three")
    assert not any(spoken_token_allowed(s) for s in ("3", "३", "௩", "\n", "```json"))
