"""names.native: the table's spelling in the reply's script, else the word as written (never another script's form)"""
from frontend.common import names


def test_table_spelling_in_the_reply_script():
    assert names.native("Rahul Sharma", "hi") == "राहुल शर्मा"
    assert names.native("Rahul", "en") == "Rahul"


def test_missing_cell_keeps_the_word_not_another_script():
    # ritu has a Devanagari cell and no Tamil one: forms() falls back to Devanagari, native() keeps the Latin word
    assert names.forms("ritu", "ta") == ["रितु"]
    assert names.native("Ritu", "ta") == "Ritu"
    assert names.native("Ritu", "hi") == "रितु"
    assert names.native("Ritu", "bho") == "रितु"


def test_native_and_unknown_words_unchanged():
    assert names.native("राहुल Zyxw", "hi") == "राहुल Zyxw"
