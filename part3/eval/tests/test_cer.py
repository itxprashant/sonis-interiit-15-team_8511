"""The PS CER: normalisation and the edit distance."""
import pytest

from eval.scoring.cer import cer, edits, norm_text


def test_norm_text():
    assert norm_text("  Hello,   WORLD!\n") == "hello world"
    assert norm_text("नमस्ते।  आप कैसे हैं?") == "नमस्ते आप कैसे हैं"            # danda is punctuation; virama and matras stay
    assert norm_text("₹500 + 5, 50%") == "₹500 + 5 50"                         # symbols stay; % is punctuation (Po)
    assert norm_text("Cafe\u0301") == "café"                                    # NFC


def test_edits_and_cer():
    assert edits("kitten", "sitting") == 3 and edits("", "ab") == 2 and edits("ab", "ab") == 0
    assert cer("abcd", "abxd") == pytest.approx(0.25)
    assert cer("Hello, world.", "hello world") == 0.0
    assert cer("", "") == 0.0 and cer("...", "a") == 1.0
    assert cer("ab", "abcdef") == pytest.approx(2.0)                             # insertions can take CER above 1
