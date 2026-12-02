from dataset_generation.data.final_v7.name_merge import merge_row
from dataset_generation.data.final_v7.name_pass import parse


def _row(tokens, tags, spans):
    return {"id": "r", "tokens": tokens, "tags": tags, "langs": ["en"] * len(tokens), "pair": "hi-en", "spans": spans}


def test_parse():
    assert parse("NAMES: 1, 4, 6-7", 8) == [[0, 1], [3, 4], [5, 7]]
    assert parse("NAMES: none", 5) == []
    assert parse("NAMES: 9", 5) is None
    assert parse("no answer", 5) is None


def test_agreed_brand_becomes_name_number_keeps_class():
    r = _row(["iPhone", "15", "ka", "order"], ["PLAIN", "CARDINAL", "PLAIN", "PLAIN"],
             [{"i": 1, "j": 2, "leaf": "CARDINAL", "s": "CARDINAL.default"}])
    new, out = merge_row(r, [[0, 2]], [[0, 1]])
    assert out == "added" and new["tags"] == ["NAME", "CARDINAL", "PLAIN", "PLAIN"]
    assert {"i": 0, "j": 1, "leaf": "NAME", "s": "NAME.default"} in new["spans"]
    assert {"i": 1, "j": 2, "leaf": "CARDINAL", "s": "CARDINAL.default"} in new["spans"]


def test_disputed_plain_token():
    r = _row(["Asha", "se", "baat", "karo"], ["PLAIN"] * 4, [])
    assert merge_row(r, [[0, 1]], [])[1] == "disputed"


def test_two_names_side_by_side_stay_two():
    r = _row(["Rahul", "Swiggy", "se"], ["NAME", "PLAIN", "PLAIN"], [{"i": 0, "j": 1, "leaf": "NAME", "s": "NAME.default"}])
    new, out = merge_row(r, [[0, 1], [1, 2]], [[0, 1], [1, 2]])
    names = [s for s in new["spans"] if s["leaf"] == "NAME"]
    assert out == "added" and names == [{"i": 0, "j": 1, "leaf": "NAME", "s": "NAME.default"}, {"i": 1, "j": 2, "leaf": "NAME", "s": "NAME.default"}]


def test_multi_token_name_one_span():
    r = _row(["State", "Bank", "of", "India", "se"], ["PLAIN"] * 5, [])
    new, _ = merge_row(r, [[0, 4]], [[0, 4]])
    assert [s for s in new["spans"] if s["leaf"] == "NAME"] == [{"i": 0, "j": 4, "leaf": "NAME", "s": "NAME.default"}]


def test_missing_answer_keeps_row():
    r = _row(["x"], ["PLAIN"], [])
    assert merge_row(r, None, [[0, 1]]) == (r, "no_answer")
