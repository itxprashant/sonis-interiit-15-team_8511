import json

from dataset_generation.data.final_v7 import swaps as S
from shared.rng import rng_for


def mk(tokens, spans, langs=None, pair="hi-en", id="r1"):
    tags = ["PLAIN"] * len(tokens)
    sp = []
    for i, j, leaf in spans:
        sp.append({"i": i, "j": j, "leaf": leaf, "s": f"{leaf}.default"})
        for k in range(i, j): tags[k] = leaf
    return {"id": id, "pair": pair, "tokens": tokens, "langs": langs or ["hi"] * len(tokens), "spans": sp, "tags": tags, "source": "gemma", "file": "f", "split": "train"}


def test_insert_shifts_later_spans():
    r = mk(["aapka", "1/2", "hissa", "aur", "OTP", "4821", "hai"], [(1, 2, "FRACTION"), (5, 6, "ID")])
    new = S.insert_before(r, 0, "3")
    assert new["tokens"][1:3] == ["3", "1/2"] and len(new["tokens"]) == 8
    assert [(s["i"], s["j"]) for s in new["spans"]] == [(1, 3), (6, 7)]
    assert new["tags"][1:3] == ["FRACTION"] * 2 and new["tags"][6] == "ID" and len(new["langs"]) == 8
    assert S.consistent(new) and not S.consistent({**new, "langs": new["langs"][:-1]})
    assert r["tokens"][1] == "1/2"                                    # input untouched


def test_replace_span_shrinks_and_grows():
    r = mk(["a", "b", "c", "d", "e"], [(1, 3, "MEASURE"), (4, 5, "ID")])
    new = S.replace_span(r, 0, ["x", "y", "z"])
    assert [(s["i"], s["j"]) for s in new["spans"]] == [(1, 4), (5, 6)] and S.consistent(new)
    new = S.replace_span(r, 0, ["x"])
    assert [(s["i"], s["j"]) for s in new["spans"]] == [(1, 2), (3, 4)] and S.consistent(new)


def test_count_after_noun_and_total():
    r = mk(["aaj", "25", "लोग", "aaye"], [(1, 2, "CARDINAL")])
    (k, _), = S.c_count(r)
    new, span = S.a_count(r, k, None, rng_for("t"))
    assert 1000 <= int(new["tokens"][1]) <= 99999 and new["tags"] == r["tags"] and span == (1, 2)
    assert S.c_count(mk(["total", "40", "hai"], [(1, 2, "CARDINAL")]))
    assert not S.c_count(mk(["order", "40", "hai"], [(1, 2, "CARDINAL")]))


def test_comma_kept_only_when_present():
    assert S.fmt_int(12345, "1,200", None) == "12,345" and S.fmt_int(12345, "1200", None) == "12345"


def test_id_contrast():
    r = mk(["aapka", "OTP", "482", "hai"], [(2, 3, "ID")])
    (k, _), = S.c_id(r)
    new, _ = S.a_id(r, k, None, rng_for("t"))
    assert 1000 <= int(new["tokens"][2]) <= 99999 and new["tags"][2] == "ID"
    assert not S.c_id(mk(["aapka", "xyz", "482", "hai"], [(2, 3, "ID")]))
    assert not S.c_id(mk(["OTP", "AB482", "hai"], [(1, 2, "ID")]))


def test_mixed_fraction_and_measure():
    r = mk(["ek", "3/4", "hissa"], [(1, 2, "FRACTION")])
    (k, kind), = S.c_mixed(r)
    new, span = S.a_mixed(r, k, kind, rng_for("t"))
    assert len(new["tokens"]) == 4 and new["tokens"][2] == "3/4" and span == (1, 3) and new["tags"][1:3] == ["FRACTION"] * 2
    m = mk(["lagega", "1/2", "hour", "mein"], [(1, 3, "MEASURE")])
    (k, kind), = S.c_mixed(m)
    new, span = S.a_mixed(m, k, kind, rng_for("t"))
    assert new["tokens"][2:4] == ["1/2", "hour"] and span == (1, 4) and new["tags"][1:4] == ["MEASURE"] * 3
    assert not S.c_mixed(mk(["ek", "5/3", "hissa"], [(1, 2, "FRACTION")]))      # improper
    assert not S.c_mixed(mk(["lagega", "1/2", "mein"], [(1, 2, "MEASURE")]))     # no unit in the span


def test_dot_clock_needs_cue():
    r = mk(["meeting", "11:30", "baje", "hai"], [(1, 3, "DATETIME")])
    (k, pos), = S.c_clock(r)
    new, _ = S.a_clock(r, k, pos, None)
    assert new["tokens"][1] == "11.30" and new["tags"] == r["tags"]
    assert not S.c_clock(mk(["ratio", "11:30", "hai"], [(1, 2, "DATETIME")]))
    assert S.c_clock(mk(["call", "9:15pm", "tak"], [(1, 2, "DATETIME")]))
    assert not S.c_clock(mk(["raat", "21", "baje"], [(1, 3, "DATETIME")]))       # no minutes


def test_decimal_contrast():
    r = mk(["weight", "2.45", "kg", "hai"], [(1, 3, "MEASURE")])
    (k, pos), = S.c_decimal(r)
    for n in range(20):
        new, _ = S.a_decimal(r, k, pos, rng_for("t", str(n)))
        d, mm = new["tokens"][1].split(".")
        assert 1 <= int(d) <= 12 and int(mm) <= 59 and new["tokens"][1] != "2.45" and new["tags"] == r["tags"]
    assert not S.c_decimal(mk(["version", "2.45", "hai"], [(1, 2, "CARDINAL")]))  # no unit / rating word adjacent


def test_run_deterministic_filters_and_heldout(tmp_path):
    rows = [mk(f"aaj {10 + n} लोग aaye".split(), [(1, 2, "CARDINAL")], id=f"r{n}") for n in range(8)]
    rows.append(mk(["aaj", "25", "लोग", "aaye"], [(1, 2, "CARDINAL")], id="claude_synth:1"))
    rows.append(mk(["aaj", "25", "लोग", "aaye"], [(1, 2, "CARDINAL")], id="r9") | {"source": "claude_x"})
    outs = []
    for d in ("a", "b"):
        S.run(rows, tmp_path / d, per_family=5, gate=False, log=lambda *_: None)
        outs.append((tmp_path / d / "count.jsonl").read_text(encoding="utf-8"))
    assert outs[0] == outs[1]
    got = [json.loads(l) for l in outs[0].splitlines()]
    assert len(got) == 5 and all(g["id"].startswith("swap:count:r") and g["source"] == "swap" and g["file"] == "swaps" for g in got)
    S.run(rows, tmp_path / "h", per_family=5, heldout={"लोग"}, gate=False, log=lambda *_: None)
    assert (tmp_path / "h" / "count.jsonl").read_text() == ""
