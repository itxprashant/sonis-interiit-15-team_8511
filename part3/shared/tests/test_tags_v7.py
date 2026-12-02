"""shared.tags_v7: label strings, spans, gates, relative language."""
from shared import tags_v7 as T


def test_label_round_trip():
    for leaf in T.LEAVES:
        vals = T.SUBHEADS.get(leaf, (None, ["default"]))[1]
        for v in vals:
            for bio in "BI":
                lab = T.label(leaf, v, bio)
                b, p, l, val = T.parse_label(lab)
                assert (b, p, l, val or "default") == (bio, T.PARENT[leaf], leaf, v)
    assert T.label("NAME") == "B-NAME" and T.label("PLAIN") == "O"
    assert T.label("ORDINAL", "fem") == "B-NUM.ORDINAL.fem" and T.label("ORDINAL", "default", "I") == "I-NUM.ORDINAL"
    assert T.to_v14("B-ABBR.SHORT") == "ABBREVIATION" and T.to_v14("I-NUM.SCORE.by") == "CARDINAL"


def test_adjacent_spans_stay_apart():
    row = {"tokens": ["IFSC", "SBIN0001", "A/c", "1234"], "tags": ["PLAIN", "ID", "PLAIN", "ID"], "langs": ["en"] * 4,
               "spans": [{"i": 1, "j": 2, "leaf": "ID", "s": "ID.default"}, {"i": 3, "j": 4, "leaf": "ID", "s": "ID.*"}]}
    T.check_row(row)
    row = {"tokens": ["5", "Jan", "10", "AM"], "tags": ["DATETIME"] * 4, "langs": ["en"] * 4,
               "spans": [{"i": 0, "j": 2, "leaf": "DATETIME", "s": "DATETIME.default"}, {"i": 2, "j": 4, "leaf": "DATETIME", "s": "DATETIME.default"}]}
    labs = T.row_labels(row)
    assert labs == ["B-NUM.DATETIME", "I-NUM.DATETIME", "B-NUM.DATETIME", "I-NUM.DATETIME"]
    assert T.spans_from_labels(labs) == [(0, 2, "DATETIME", "default"), (2, 4, "DATETIME", "default")]


def test_runs_without_spans():
    row = {"tokens": ["₹", "500", "aur", "Rahul"], "tags": ["MONEY", "MONEY", "PLAIN", "NAME"], "langs": ["hi", "hi", "hi", "hi"]}
    assert T.row_spans(row) == [(0, 2, "MONEY", "hi", "MONEY.*"), (3, 4, "NAME", "hi", "NAME.*")]


def test_gates():
    assert T.allowed("ORDINAL", ["4th"], "hi") == ["default", "date", "fem", "obl"]
    assert T.allowed("ORDINAL", ["5वां"], "hi") == ["default", "date"]
    assert T.allowed("ORDINAL", ["4th"], "ta") == ["default", "date"]
    assert T.allowed("ORDINAL", ["4th"], "en") == ["default"]
    assert set(T.allowed("SCORE", ["187/4"], "en")) == {"default", "for", "out_of", "by"}
    assert set(T.allowed("SCORE", ["16:9"], "en")) == {"default", "ratio", "versus", "by"}
    assert T.allowed("SCORE", ["1-0-1"], "hi") == ["default"]                 # a dose is not a tally
    assert T.allowed("SCORE", ["2-1"], "hi") == ["default", "versus"]
    assert T.allowed("ID", ["coach", "B2"], "en") == ["default", "as_number"]
    assert T.allowed("ID", ["122/79"], "en") == ["default", "address"]
    assert T.allowed("ID", ["MH370"], "en") == ["default"]
    assert T.allowed("EMAIL", ["sneha.iyer@okaxis"], "en") == ["default", "person"]
    assert T.allowed("EMAIL", ["9876@ybl"], "en") == ["default"]
    assert T.allowed("MEASURE", ["25m"], "hi") == ["default", "metre", "minute"]
    assert T.allowed("MEASURE", ["25", "m"], "hi") == ["default", "metre", "minute"]
    assert T.allowed("MEASURE", ["22k"], "hi") == ["default", "km", "karat"]
    assert T.allowed("MEASURE", ["2.5L"], "en") == ["default", "litre"]
    assert T.allowed("MEASURE", ["25", "kg"], "hi") == ["default"]
    assert T.allowed("MONEY", ["₹5k"], "hi") == []


def test_targets():
    assert T.targets("ORDINAL", "ORDINAL.fem", ["4th"], "hi") == ["fem"]
    assert T.targets("ORDINAL", "ORDINAL.fem", ["4th"], "ta") == ["default"]           # illegal -> default
    assert T.targets("ORDINAL", "ORDINAL.*", ["4th"], "ta") == ["default", "date"]      # unknown -> partial over legal
    assert T.targets("MEASURE", "MEASURE.metre|minute", ["25m"], "hi") == ["metre", "minute"]
    assert T.targets("MONEY", "MONEY.default", ["₹5"], "hi") == []


def test_relative():
    assert T.relative("hi", "hi-en") == "native" and T.relative("en", "ta-en") == "en"
    assert T.absolute("native", "ta-en") == "ta" and T.absolute("native", "bn-en") == "bn" and T.absolute("en", "hi-en") == "en"
