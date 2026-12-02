"""WP4: the Hindi and Tamil helper tables live in rules/{hi,ta}/tables.star."""
from frontend.renderer.engine import engine
from frontend.renderer.rules.hi import functions as H
from frontend.renderer.rules.ta import functions as T


def test_tables_declared():
    E = engine()
    assert E.table("hi", "part_word")["evening"] == "शाम"
    assert E.table("ta", "part_word")["night"] == "இரவு"
    assert E.table("hi", "ordinal_fem")["चौथा"] == "चौथी"


def test_helpers_read_tables():
    assert H.ordinal_fem(4) == "चौथी"
    assert H.part_word("night") == "रात" and H.part_word(None) == ""
    assert T.part_ta("noon") == "மதியம்" and T.part_ta("") == ""
