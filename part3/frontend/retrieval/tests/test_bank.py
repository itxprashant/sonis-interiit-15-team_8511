import json

import numpy as np
import pytest

from frontend.retrieval.bank import (
    EmbeddingIndex,
    ExampleBank,
    surface_hash,
    written_form,
)
from frontend.retrieval.constraints import MOD, check_reading


def bank_row(i, orig, reading, lang="en", source="public_corpus"):
    return {"id": i, "orig": orig, "reading": reading, "lang": lang, "tag": "MEASURE", "raw_text_sha256": i,
                "review_status": "accepted", "provenance": {"raw": source, "closed_model_review": False,
                "reading_teacher": "open-a", "reading_teacher_open": True, "reading_judge": "open-b", "reading_judge_open": True}}


def test_bank_rejects_closed_or_unreviewed_supervision():
    row = bank_row("a", "2 kg", "two kilograms")
    row["provenance"]["closed_model_review"] = True
    with pytest.raises(ValueError, match="ineligible"):
        ExampleBank([row])


def test_retrieval_excludes_query_literal_parent_and_episode_form():
    bank = ExampleBank([bank_row("a", "2 kg", "two kilograms"), bank_row("b", "3 kg", "three kilograms"),
                        bank_row("c", "4 kilograms", "four kilograms")])
    query = {"id": "q", "orig": "2 kg", "tag": "MEASURE", "lang": "en", "raw_text_sha256": "q"}
    got = bank.retrieve(query, exclude_form=True)
    assert [r["id"] for r in got] == ["c"]
    assert written_form("₹२,५००") == written_form("₹2,500")


def test_checks_preserve_zeros_and_report_incomplete_knowledge():
    r = {"orig": "0012", "tag": "PHONE", "lang": "en", "pair": "hi-en"}
    assert check_reading(r, "zero zero one two")["status"] == "pass"
    assert check_reading(r, "twelve")["status"] == "unknown"
    assert check_reading(dict(r, orig="3 kg", tag="MEASURE"), "three grams")["status"] == "unknown"
    assert check_reading(dict(r, orig="3", tag="CARDINAL"), "three")["status"] == "pass"
    assert check_reading(dict(r, orig="3", tag="CARDINAL"), "third")["status"] == "unknown"
    assert check_reading(dict(r, orig="3", tag="ORDINAL"), "three")["status"] == "unknown"
    assert check_reading(r, "0012")["status"] == "reject"
    assert check_reading(dict(r, pair="ta-en"), "तीन")["status"] == "reject"


def test_cardinal_check_cannot_drop_unicode_signs_units_or_qualifiers():
    row = {"tag": "CARDINAL", "lang": "en", "pair": "hi-en"}
    for source in ("−3", "＄3", "3％", "3℃", "≥3", "3²"):
        assert check_reading(dict(row, orig=source), "three")["status"] == "unknown"
    assert check_reading(dict(row, orig="123,45"), "twelve thousand three hundred forty five")["status"] == "unknown"
    assert check_reading(dict(row, orig="३"), "three")["status"] == "pass"


def test_retrieval_excludes_literal_aliases_in_native_digit_scripts():
    bank = ExampleBank([bank_row("a", "२ kg", "two kilograms"), bank_row("b", "3 kg", "three kilograms")])
    query = {"id": "q", "orig": "2 kg", "lang": "en", "tag": "MEASURE", "raw_text_sha256": "q"}
    assert [r["id"] for r in bank.retrieve(query)] == ["b"]


@pytest.mark.parametrize("lang", ("en", "hi", "ta"))
def test_phone_guard_preserves_complete_sequence_across_digit_scripts(lang):
    row = {"orig": "(००६) ७-२", "tag": "PHONE", "lang": lang, "pair": "ta-en" if lang == "ta" else "hi-en"}
    speak = lambda digits: " ".join(MOD[lang].cardinal(int(c)) for c in digits)
    assert check_reading(row, speak("00672")+".")["status"] == "pass"
    for changed in ("0672", "006720", "00762", "00682"):
        assert check_reading(row, speak(changed))["reasons"] == ["ordered_digits_changed"]


def test_phone_guard_abstains_on_unrecognized_words_and_supports_explicit_repeats():
    row = {"orig": "00777", "tag": "PHONE", "lang": "en", "pair": "hi-en"}
    assert check_reading(row, "double zero triple seven")["status"] == "pass"
    assert check_reading(row, "double zero double seven")["status"] == "reject"
    for text in ("zero zero seven seventy seven", "double oh triple seven", "zero zero triple", "zer o zero seven seven seven"):
        assert check_reading(row, text)["status"] == "unknown"
    assert check_reading(dict(row, orig="extension 00777"), "seven seven seven")["status"] == "unknown"


def test_semantic_retrieval_preserves_exclusions_and_binds_vectors_to_written_text(tmp_path):
    rows = [bank_row("a", "2 kg", "two kilograms"), bank_row("b", "3 kilograms", "three kilograms")]
    query = {"id": "q", "orig": "7 kg", "lang": "en", "tag": "MEASURE", "raw_text_sha256": "q"}
    path = tmp_path / "vectors.npz"
    np.savez(path, ids=np.array(["a", "b", "q"]),
             texts_sha256=np.array([surface_hash(r["orig"]) for r in [*rows, query]]),
             vectors=np.array([[1, 0], [0, 1], [0, 1]], dtype=np.float32), metadata=json.dumps({"fixture": True}))
    assert ExampleBank(rows).retrieve(query)[0]["id"] == "a"
    bank = ExampleBank(rows, path)
    assert bank.retrieve(query)[0]["id"] == "b"
    assert bank.retrieve(dict(query, raw_text_sha256="b"))[0]["id"] == "a"
    assert bank.retrieval["embeddings_sha256"] is not None
    with pytest.raises(ValueError, match="written span changed"):
        bank.retrieve(dict(query, orig="8 kg"))
    invalid = tmp_path / "bad.npz"
    np.savez(invalid, ids=np.array(["a"]), texts_sha256=np.array([surface_hash("2 kg")]),
             vectors=np.array([[float("nan"), 1]]), metadata="{}")
    with pytest.raises(ValueError, match="finite unit"):
        EmbeddingIndex(invalid)
