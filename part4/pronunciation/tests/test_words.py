"""Word matching for minimal-pair items: the cases other teams' manifests can contain."""
from pronunciation.words import pair_texts


def test_exact_target_in_text():
    tt, tc, intended, m = pair_texts("मुझे एक फल दो", "फल", "पल")
    assert (tt, tc, intended, m) == ("मुझे एक फल दो", "मुझे एक पल दो", "target", "exact")


def test_exact_beats_prefix():
    # पल is a whole word here; पलक must not be touched
    tt, tc, _, m = pair_texts("पलक झपकते ही एक पल बीत गया", "पल", "फल")
    assert m == "exact"
    assert tc == "पलक झपकते ही एक फल बीत गया"


def test_contrast_written_in_text():
    tt, tc, intended, m = pair_texts("मुझे एक पल दो", "फल", "पल")
    assert intended == "contrast" and m == "exact_c"
    assert tt == "मुझे एक फल दो" and tc == "मुझे एक पल दो"


def test_inflected_prefix():
    tt, tc, intended, m = pair_texts("उन पलों को याद करो", "पल", "फल")
    assert m == "prefix" and tc == "उन फलों को याद करो"


def test_punctuation_and_zero_width():
    tt, tc, _, m = pair_texts("क्या यह फ‍ल है?", "फल।", "पल")
    assert m == "exact" and tc == "क्या यह पल है"


def test_nukta_variant():
    # the text has ज़मीन, the manifest wrote जमीन
    tt, tc, intended, m = pair_texts("यह ज़मीन हमारी है", "जमीन", "जमींन")
    assert m == "loose_exact" and intended == "target"
    assert tc == "यह जमींन हमारी है"


def test_tamil_suffix_prefix():
    tt, tc, _, m = pair_texts("அவன் பள்ளிக்கு போனான்", "பள்ளி", "பல்லி")
    assert m == "prefix" and tc == "அவன் பல்லிக்கு போனான்"


def test_fuzzy_typo():
    # one letter off from the target, no exact or prefix hit
    tt, tc, which, m = pair_texts("वह कमल लाया", "कमला", "कामल")
    assert m in ("fuzzy", "prefix")
    assert tt != tc


def test_multiword_target():
    tt, tc, _, m = pair_texts("आज बड़ा दिन है", "बड़ा दिन", "बड़ा दीन")
    assert m == "exact" and tc == "आज बड़ा दीन है"


def test_not_found():
    assert pair_texts("कुछ और ही लिखा है", "फल", "पल")[3] == "not_found"


def test_empty_inputs():
    assert pair_texts("", "फल", "पल")[3] == "not_found"
    assert pair_texts("फल", "", "पल")[3] == "not_found"


def test_nukta_variant_inflected_keeps_the_ending():
    # the text has ज़मीनों (nukta, inflected), the manifest wrote जमीन: the ending after the matched letters is "ों"
    tt, tc, intended, m = pair_texts("इन ज़मीनों पर खेती होती है", "जमीन", "जमींन")
    assert m == "loose_prefix" and intended == "target"
    assert tt == "इन ज़मीनों पर खेती होती है" and tc == "इन जमींनों पर खेती होती है"
    # the other way round: the manifest has the nukta, the text does not
    tt, tc, _, m = pair_texts("इन जमीनों पर खेती होती है", "ज़मीन", "ज़मींन")
    assert m == "loose_prefix" and tc == "इन ज़मींनों पर खेती होती है"


def test_nukta_on_the_last_matched_letter_stays_with_it():
    # सड़कें matched as सड: the nukta belongs to ड, so the kept ending is "कें", not "़कें"
    tt, tc, _, m = pair_texts("ये सड़कें नई हैं", "सड", "सर")
    assert m == "loose_prefix" and tc == "ये सरकें नई हैं"
