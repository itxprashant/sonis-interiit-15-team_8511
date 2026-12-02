"""G4 for the generated languages: the shared helper code (langlib, core_engine) gives byte-identical output to the modules
that each carried their own copy (golden digests of a fixed probe grid), and the emitter writes exactly the committed data-only
files from their own data."""
import importlib
import json
import pathlib
import re

import pytest

from frontend.questionnaire.tests import probe_langlib as P

HERE = pathlib.Path(__file__).parent
GOLDEN = json.loads((HERE / "langlib_golden.json").read_text(encoding="utf-8"))
GEN = HERE.parent / "generated"


@pytest.mark.parametrize("code", P.LANGS)
def test_probe_output_unchanged(code):
    got = P.digest(P.run(code))
    bad = [k for k, v in GOLDEN[code].items() if got.get(k) != v]
    assert not bad, bad
    assert set(got) == set(GOLDEN[code])


@pytest.mark.parametrize("code", P.LANGS)
def test_generated_modules_are_data_only(code):
    for kind in ("core", "functions"):
        text = (GEN / f"{code}_{kind}.py").read_text(encoding="utf-8")
        assert not re.search(r"^def ", text, re.MULTILINE), f"{code}_{kind}.py carries code"
        assert not re.search(r"^[A-Z_]+ = [\{\[(]", text, re.MULTILINE), f"{code}_{kind}.py carries a data literal (it is {code}_{kind}.json)"
        assert (GEN / f"{code}_{kind}.json").is_file()


@pytest.mark.parametrize("code", P.LANGS)
def test_emitter_writes_the_committed_files(code):
    """the emitter's text for each language's own data equals the committed .py and .json, to the byte"""
    emit = importlib.import_module("eval.experiments.questionnaire.langgen.emit")
    core_gen = importlib.import_module("eval.experiments.questionnaire.langgen.core")
    from eval.experiments.questionnaire.langgen.spec import LANGS
    from frontend.questionnaire import langdata
    core = importlib.import_module(f"frontend.questionnaire.generated.{code}_core")
    fn = importlib.import_module(f"frontend.questionnaire.generated.{code}_functions")
    ftext = (GEN / f"{code}_functions.py").read_text(encoding="utf-8")
    models = re.search(r"answers \((.*?)\)", ftext, re.DOTALL).group(1).replace("\n", " ")
    name = LANGS[code].name
    assert emit.functions_module(code, name, models) == ftext
    data = emit.functions_data(fn.WORDS, fn.PARTS, fn.PART_FIRST, fn.YEAR, fn.BLOCK, fn.JOINS, fn.MARKS, fn.ENGLISH_MARKS)
    assert langdata.dumps(data) == (GEN / f"{code}_functions.json").read_text(encoding="utf-8")
    assert core_gen.module_text(code, name, models) == (GEN / f"{code}_core.py").read_text(encoding="utf-8")
    assert langdata.dumps(core.T) == (GEN / f"{code}_core.json").read_text(encoding="utf-8")


def test_langdata_roundtrip_keeps_types_and_order():
    from frontend.questionnaire import langdata
    x = {"b": (1, "x"), "a": [{3: "c", 1: "a"}, None, True, 2.5], "é": {"k": ("p", "")}}
    y = langdata.loads(langdata.dumps(x))
    assert y == x and type(y["b"]) is tuple and list(y) == ["a", "b", "é"] and list(y["a"][0]) == [1, 3]
    with pytest.raises(TypeError):
        langdata.dumps({"s": {1, 2}})


def test_langlib_on_a_fixture_language():
    """A tiny made-up language, built straight from langlib and core_engine (no generated file)."""
    from frontend.questionnaire import core_engine, langlib
    T = {"num": {str(i): w for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"])},
         "group": {}, "comb": {}, "rule": {}, "followed": "final", "half": {}, "half_rule": None, "quarter": None,
         "three_quarter": None, "ordinal": {}, "ord_rule": None, "point": "dot", "decimal": "digits", "code": "xx"}
    for i in range(10, 100):
        T["num"][str(i)] = f"n{i}"
    c = core_engine.build(T)
    assert c["cardinal"](7) == "seven" and c["digits"]("42") == "four two" and c["quantity"](2.5).startswith("two dot")

    from types import SimpleNamespace
    Core = SimpleNamespace(T=T, NUM=c["NUM"], cardinal=c["cardinal"], digits=c["digits"], quantity=c["quantity"], ordinal=c["ordinal"])
    f = langlib.build(Core, {"month.3": "March", "sheet.thousand": "k"}, {8: "morning", 20: "night"}, ["night"], "cardinal",
                      (0x900, 0x97F), {"gt": ("", "above")}, {"approx": ("about", "")}, {"ab": "c"})
    assert f["lg_month"](3) == "March" and f["lg_scale"]("thousand") == "k" and f["lg_mult"]("lakh") == 10 ** 5
    assert f["lg_mark"]("gt", False, 1) == "above" and f["lg_mark"](None, True, 0) == "about"
    assert f["lg_part"](9, "am") == "" and f["tidy"]("x ab y") == "x c y"
    assert f["lg_code"]("a12") == "A one two"
