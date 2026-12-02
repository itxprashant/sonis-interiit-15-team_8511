"""E7: ``frontend/data/lang/<code>/<table>.tsv`` adds a language to the shared tables without editing them."""
import shutil

import pytest

from frontend.common import lexicon
from frontend.common.reading import tables
from frontend.renderer import lexicons


@pytest.fixture
def overlay(tmp_path, monkeypatch):
    lang = tmp_path / "lang" / "xx"
    lang.mkdir(parents=True)
    w = lambda n, text: (lang / n).write_text(text, encoding="utf-8")
    w("scale_readings.tsv", "scale\txx\nlakh\tXLAKH\n")
    w("currencies.tsv", "code\txx_major\txx_minor\tsurfaces\nINR\tXRUP\tXPAISA\tXR\nZZZ\tXZ\tXZM\tzzz\n")
    w("units.tsv", "written\txx\nkg\tXKILO\n")
    w("symbol_words.tsv", "symbol\txx\n%\tXPCT\n")
    w("month_names.tsv", "month\txx\n1\tXJAN\n")
    w("weekdays.tsv", "day\txx\tshort\n1\tXMON\txmo\n")
    w("month_surfaces.tsv", "surface\tmonth\tenglish\nxjan\t1\t0\n")
    w("measure_units.tsv", "key\tsurfaces\txx_singular\txx_plural\nkg\txkg\tXKILO\tXKILOS\n")
    w("titles.tsv", "Xr\txx\tXmister\t0\tnote\n")
    monkeypatch.setattr(tables, "LANG_DIR", tmp_path / "lang")
    shutil.copy(tables.DATA / "titles.tsv", tmp_path / "titles.tsv")
    monkeypatch.setattr(lexicon, "DIR", tmp_path)
    for f in (tables.scale_word, tables.currency_names, tables.symbol_words, tables.month_names, tables.weekdays, tables.month_surfaces,
              tables.currencies, tables.units, tables._unit_rows, lexicons._measure_rows, lexicon.titles):
        f.cache_clear()
    yield
    monkeypatch.undo()
    for f in (tables.scale_word, tables.currency_names, tables.symbol_words, tables.month_names, tables.weekdays, tables.month_surfaces,
              tables.currencies, tables.units, tables._unit_rows, lexicons._measure_rows, lexicon.titles):
        f.cache_clear()


def test_no_overlay_means_shared_rows():
    assert tables.overlay_paths("units") == [] or all(p.parent.name != "xx" for p in tables.overlay_paths("units"))


def test_overlay_merges(overlay):
    assert tables.scale_word("lakh", "xx") == "XLAKH" and tables.scale_word("lakh", "hi") == "लाख"
    names = tables.currency_names("xx")
    assert names["INR"] == ("XRUP", "XPAISA") and names["ZZZ"] == ("XZ", "XZM") and names["USD"] == ("", "")
    assert tables.currencies()[1]["XR"] == "INR" and tables.currencies()[1]["zzz"] == "ZZZ"
    assert tables.unit_name("kg", "xx", False) == "XKILO" and tables.unit_name("kg", "hi", False)
    assert tables.symbol_words()["xx"]["%"] == "XPCT"
    assert tables.month_names()["xx"][1] == "XJAN" and tables.month_names()["xx"][2] == ""
    days, short, written = tables.weekdays()
    assert days[1]["xx"] == "XMON" and short["xmo"] == 1 and written["monday"] == 1
    assert tables.month_surfaces()[0]["xjan"] == 1
    assert lexicons.unit_word("kg", "xx", True) == "XKILOS" and "xkg" in {s for s, v in lexicons._units()[0].items() if v["unit"] == "kg"}
    assert ("Xr", "xx") in lexicon.titles()
