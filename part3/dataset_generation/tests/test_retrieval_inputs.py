from dataset_generation.data.retrieval_research.build import (
    extract_row,
    form,
    norm,
    split_rows,
)


def test_normalization_groups_native_digits_and_preserves_symbols():
    assert form("₹२,५००") == form("₹2,500")
    assert form("7.30") != form("7:30")
    assert form("11.9k") != form("11.9")


def test_extract_preserves_source_and_never_supplies_a_reading():
    r = {"id": "a", "source": "phinc", "split": "train", "pair": "hi-en", "tokens": ["Pay", "₹250", "today"],
             "tags": ["PLAIN", "MONEY", "PLAIN"], "langs": ["en", "hi", "en"], "mask": [1, 1, 1]}
    got = extract_row(r)
    assert len(got) == 1
    assert got[0]["orig"] == "₹250"
    assert got[0]["left"] == ["Pay"]
    assert got[0]["source"] == "phinc"
    assert not {"ref", "reading", "target"} & got[0].keys()
    r["mask"][1] = 0
    assert extract_row(r) == []


def test_split_has_no_cross_language_literal_or_parent_leakage():
    rows = [{"id": f"{i}-{lang}", "tag": "MONEY", "family": f"money_{i % 15}", "form": f"0 u{i % 30}",
                 "orig": f"{i} u{i % 30}", "raw_text_sha256": f"sentence-{i}", "lang": lang}
            for i in range(300) for lang in ("hi", "ta", "en")]
    result, policy = split_rows(rows)
    assert result == split_rows(rows)[0]
    seen_text, seen_literal = {}, {}
    for r in result:
        k = norm(r["orig"])
        assert seen_literal.setdefault(k, r["split"]) == r["split"]
        assert seen_text.setdefault(r["raw_text_sha256"], r["split"]) == r["split"]
        if r["split"] in ("train", "bank"):
            assert r["family"] not in policy["heldout_families"] + policy["validation_families"]
            assert r["form"] not in policy["heldout_forms"] + policy["validation_forms"]
