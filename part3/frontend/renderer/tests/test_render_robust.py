"""render() must not crash on odd tagger spans (validation sangraha_ta:0deaea7ed884: a bare `(` tagged as its own DATETIME span)."""
from frontend.renderer.render import render


def test_bare_punctuation_span():
    raw = "இன்றைய ( 26/ 07/ 2022) பலன்களை"
    labels = ["TA", "B-DATETIME.ta", "B-DATETIME.ta", "I-DATETIME.ta", "I-DATETIME.ta", "TA"]
    out = render(raw, labels, "ta-en")
    text = out[0] if isinstance(out, tuple) else out
    assert "பலன்களை" in text and "2022" not in text


def test_word_in_a_script_with_no_book():
    """v5dev v5s:ta-en:006279:1 (Gemma wrote rupees in Malayalam): the number's ending is in a script the book has no language
    for; its full stop is a plain dot, not a KeyError"""
    raw = "ticket-க்கு 150 രൂപ extra"
    out = render(raw, ["TA", "B-MONEY.ta", "I-MONEY.ta", "TA"], "ta-en")
    text = out[0] if isinstance(out, tuple) else out
    assert "நூற்று ஐம்பது" in text and "രൂപ" in text
