"""v7 labelling client: prompt edits apply, examples round-trip, both passes on a stubbed server."""
import json

from dataset_generation.data.final_v7 import label as L
from dataset_generation.data.final_v7 import prompt as P
from shared import tags_v7 as T


def test_examples_round_trip():
    for ex in P.EXAMPLES:
        _spans, cls, langs, st = P.parse(P.answer_text(ex), len(ex["tokens"]))
        assert st == "ok" and langs == ex["lang"]
        assert [c for c in cls] == [g.split("-", 1)[-1] for g in ex["gold"]]


def test_parse_bio_and_bare():
    sp, _cls, _langs, st = P.parse("1 B-MONEY hi\n2 I-MONEY hi\n3 PLAIN hi\n4 B-ID en\n5 B-ID en\n6 ID en\n7 DATETIME en\n8 DATETIME en", 8)
    assert st == "ok" and sp == [(0, 2, "MONEY"), (3, 4, "ID"), (4, 6, "ID"), (6, 8, "DATETIME")]
    assert P.parse("1 PLAIN hi", 2)[3] == "short"
    assert P.parse("1 B-MONEY hi\n2 I-MONEY en", 2)[3] == "bad"


def test_label_row_stubbed(monkeypatch):
    row = {"id": "x1", "pair": "hi-en", "tokens": ["aapki", "4th", "kist", "aur", "25m", "walk,", "sneha.iyer@okaxis"]}
    tag_answer = "1 PLAIN hi\n2 B-ORDINAL hi\n3 PLAIN hi\n4 PLAIN hi\n5 B-MEASURE en\n6 PLAIN en\n7 B-EMAIL en"
    seen = []

    def fake_post(url, body, timeout=900):
        seen.append(body)
        if "response_format" in body:
            enums = body["response_format"]["json_schema"]["schema"]["properties"]
            assert enums["s1"]["enum"] == T.allowed("ORDINAL", ["4th"], "hi")
            assert enums["s2"]["enum"] == ["default", "metre", "minute"]
            return json.dumps({"s1": "fem", "s2": "metre", "s3": "person"})
        return tag_answer

    monkeypatch.setattr(L, "post", fake_post)
    out = L.label_row(row, "u", "m", {"tag", "value"})
    assert out["status"] == "ok" and out["value_status"] == "ok"
    assert [s["s"] for s in out["spans"]] == ["ORDINAL.fem", "MEASURE.metre", "EMAIL.person"]
    assert T.row_labels(out)[1] == "B-NUM.ORDINAL.fem"
    assert len(seen) == 2


def test_resolve_langs_mixed_span():
    from dataset_generation.data.final_v7.label import resolve_langs
    row = {"pair": "hi-en", "tokens": ["से", "08:55PM", "बजे", "500", "rupees"]}
    langs, fixed = resolve_langs(row, [(1, 3, "DATETIME"), (3, 5, "MONEY")], ["hi", "en", "hi", "hi", "en"])
    assert fixed == 2 and langs == ["hi", "hi", "hi", "hi", "hi"]          # native clock word -> native; a tie -> native
    langs, fixed = resolve_langs({"pair": "ta-en", "tokens": ["5", "kg", "rice"]}, [(0, 3, "MEASURE")], ["ta", "en", "en"])
    assert fixed == 1 and langs == ["en", "en", "en"]                      # no native script, English majority -> en
    assert resolve_langs(row, [(1, 3, "DATETIME")], ["hi", "hi", "hi", "hi", "en"]) == (["hi", "hi", "hi", "hi", "en"], 0)
