from frontend.common import lexicon as lx


def test_files_are_well_formed():
    assert all(r in lx.READINGS for r in (a["reading"] for a in lx.acronyms().values()))
    assert all(cost >= 0 for v in lx.titles().values() for _, cost in v)
    assert ("St.", "en") in lx.titles() and len({e for e, _ in lx.titles()[("St.", "en")]}) == 2   # Saint | Street tie


def test_acronyms_are_not_shouted_words():
    shouted = [t for t, a in lx.acronyms().items() if lx.is_shouted_word(t) and "homograph" not in a["note"]]
    assert not shouted, shouted


def test_shouted_words_detected():
    assert lx.is_shouted_word("HAI") and lx.is_shouted_word("PLEASE") and not lx.is_shouted_word("OTP")
