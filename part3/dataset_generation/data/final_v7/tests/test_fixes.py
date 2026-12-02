import collections

from dataset_generation.data.final_v7 import fixes as F


def mk(tokens, langs, spans, pair="hi-en"):
    tags = ["PLAIN"] * len(tokens)
    for s in spans:
        for k in range(s["i"], s["j"]): tags[k] = s["leaf"]
    return {"id": "x", "pair": pair, "tokens": tokens, "langs": langs, "spans": spans, "tags": tags}


def test_se_range_is_native_even_with_am_pm():
    r = mk(["call", "9", "am", "se", "11", "am", "karo"], ["en", "en", "en", "en", "en", "en", "hi"],
           [{"i": 1, "j": 6, "leaf": "RANGE", "s": "RANGE.default"}])
    out = F.apply(r, collections.Counter())
    assert set(out["langs"][1:6]) == {"hi"}


def test_no_dot_before_number_is_short():
    r = mk(["ticket", "no.", "309", "hai"], ["en", "en", "en", "hi"], [{"i": 2, "j": 3, "leaf": "ID", "s": "ID.default"}])
    out = F.apply(r, collections.Counter())
    assert out["tags"] == ["PLAIN", "SHORT", "ID", "PLAIN"] and out["langs"][1] == "en"


def test_lower_case_acronym_and_list_split():
    r = mk(["sbi", "seats", "1,", "2", "hai"], ["hi", "en", "en", "en", "hi"], [{"i": 2, "j": 4, "leaf": "CARDINAL", "s": "CARDINAL.default"}])
    out = F.apply(r, collections.Counter())
    assert out["tags"][0] == "LETTERS" and [(s["i"], s["j"]) for s in out["spans"]] == [(0, 1), (2, 3), (3, 4)]
