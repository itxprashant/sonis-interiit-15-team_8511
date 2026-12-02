"""surgery.py (C2 -> C2d label surgery) and clock_date_swaps.py (hrs clocks, d/m slash dates)."""
import json

from dataset_generation.data.final_v7 import clock_date_swaps as CD
from dataset_generation.data.final_v7 import surgery as SG
from shared.rng import rng_for


def mk(tokens, spans, id="v6s:hi-en:000001:1", langs=None):
    tags = ["PLAIN"] * len(tokens)
    sp = []
    for i, j, leaf in spans:
        sp.append(dict(i=i, j=j, leaf=leaf, s=f"{leaf}.default"))
        for k in range(i, j): tags[k] = leaf
    return dict(id=id, tokens=tokens, tags=tags, langs=langs or ["hi"] * len(tokens), spans=sp, split="train", source="x")


def test_hrs_clock_becomes_datetime_en():
    r = mk("train 16:30 hrs pe chalegi".split(), [(1, 3, "MEASURE")])
    SG.fix_hrs(r, __import__("collections").Counter())
    assert r["spans"][0]["leaf"] == "DATETIME" and r["langs"][1:3] == ["en", "en"]
    d = mk("safar 2:30 hrs lagega".split(), [(1, 3, "MEASURE")])
    SG.fix_hrs(d, __import__("collections").Counter())
    assert d["spans"][0]["leaf"] == "MEASURE"                                       # a duration cue keeps the duration


def test_reference_as_time_dropped():
    assert SG.reference_as_time(mk("Booking ke liye rule 4:12 check karein".split(), [(4, 5, "DATETIME")]))
    assert not SG.reference_as_time(mk("rule 4:12 check karein".split(), [(1, 2, "ID")]))
    assert not SG.reference_as_time(mk("meeting 4:12 pe hai".split(), [(1, 2, "DATETIME")]))


def test_dotted_short_split_from_name():
    r = mk("Supdt. Sharma ji se miliye".split(), [(0, 2, "NAME")], id="gen:x")
    SG.fix_dotted(r, __import__("collections").Counter(), None, set())
    assert [(s["i"], s["j"], s["leaf"]) for s in r["spans"]] == [(0, 1, "SHORT"), (1, 2, "NAME")]
    n = mk("main Rahul. aap kaun".split(), [(1, 2, "NAME")], id="gen:y")             # a name ending a sentence is not a short form
    SG.fix_dotted(n, __import__("collections").Counter(), None, set())
    assert n["spans"][0]["leaf"] == "NAME"


def test_swaps_keep_agent_rows_only(tmp_path):
    rows = [mk("aapki train 16:30 ko chalegi".split(), [(2, 3, "DATETIME")], id="v6s:a:1"),
            mk("athu 08:05 enna song".split(), [(1, 2, "DATETIME")], id="tanglish:b:2"),
            mk("16:30 train chalegi".split(), [(0, 1, "DATETIME")], id="v6s:c:3"),                # the clock opens the reply
            mk("call 9:30 PM pe".split(), [(1, 2, "DATETIME")], id="v6s:d:4"),                   # an AM / PM next to it
            mk("please rule 4:12 dekhein".split(), [(2, 3, "DATETIME")], id="v6s:e:5")]           # a reference, not a clock
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    CD.main([str(src), str(tmp_path / "out")])
    got = [json.loads(l) for l in open(tmp_path / "out" / "hrs_clock.jsonl", encoding="utf-8")]
    assert [g["id"] for g in got] == ["swap:hrs_clock:v6s:a:1:0"]
    g = got[0]
    assert g["tokens"][3] == "hrs" and g["spans"][0] == dict(i=2, j=4, leaf="DATETIME", s="DATETIME.default") and g["langs"][2:4] == ["en", "en"]


def test_slash_date_swap():
    r = mk("paisa 5 Aug tak bhariye".split(), [(1, 3, "DATETIME")], id="v5s:a:1")
    out = CD.slash_date(r, rng_for("t", "slash"))
    assert out["tokens"][1] in ("5/8", "05/08") and out["tokens"][2] == "tak" and out["spans"][0]["j"] == 2


def test_surgery_skips_heldout_abbrevs():
    SG.DOTTED.keys = None
    assert SG.DOTTED.match("Supdt.") and SG.DOTTED.match("Vill.")
    assert not SG.DOTTED.match("Ave.") and not SG.DOTTED.match("Blk.") and not SG.DOTTED.match("Mfg.")


def test_hrs_rule_leaves_vehicle_numbers_alone():
    import collections
    r = mk("phir apni car HR 26 SK 3344 enter karein".split(), [(3, 7, "ID")])
    SG.fix_hrs(r, collections.Counter())
    assert r["spans"][0]["leaf"] == "ID"
    late = mk("train 3344 hrs pe".split(), [(1, 3, "MEASURE")])            # not a time: 33:44
    SG.fix_hrs(late, collections.Counter())
    assert late["spans"][0]["leaf"] == "MEASURE"
    ok = mk("flight 1430 hrs pe".split(), [(1, 3, "MEASURE")])
    SG.fix_hrs(ok, collections.Counter())
    assert ok["spans"][0]["leaf"] == "DATETIME"


def test_unit_symbol_swap():
    from dataset_generation.data.final_v7 import swaps as S
    S._HELD["symbols"] = ["m³", "℃", "℉", "km²", "mm³"]
    r = mk("aaj 36 degree celsius tapmaan hai".split(), [(1, 4, "MEASURE")], id="v5s:a:1")
    assert S.c_unit_symbol(r) == [(0, None)]
    seen = set()
    for n in range(12):
        new, (i, j) = S.a_unit_symbol(r, 0, None, rng_for("t", "us", str(n)))
        assert new["spans"][0]["leaf"] == "MEASURE" and S.consistent(new)
        seen.add(" ".join(new["tokens"][i:j]))
    assert seen <= {"36°C", "36°"} and "℃" not in " ".join(seen)
    flat = mk("plot 1200 sqft ka hai".split(), [(1, 3, "MEASURE")], id="v5s:b:1")
    new, (i, j) = S.a_unit_symbol(flat, 0, None, rng_for("t", "us2"))
    assert new["tokens"][i:j] in (["1200ft²"], ["1200", "ft²"])
    assert S.c_unit_symbol(mk("5 kg chawal".split(), [(0, 2, "MEASURE")])) == []
    S._HELD["symbols"] = []


def test_unit_symbol_swap_edges():
    from dataset_generation.data.final_v7 import swaps as S
    import pytest
    r = mk("gallery (50 मीटर) लंबा है".split(), [(1, 3, "MEASURE")], id="v5s:c:1")
    for n in range(40):                                                        # m² is thinned at random: retry seeds
        try: new, (i, j) = S.a_unit_symbol(r, 0, None, rng_for("t", "us3", str(n))); break
        except ValueError: continue
    assert new["tokens"][j - 1].endswith(")")
    nm = mk("280 newton metre torque".split(), [(0, 3, "MEASURE")], id="v5s:d:1")
    with pytest.raises(ValueError): S.a_unit_symbol(nm, 0, None, rng_for("t", "us4"))
