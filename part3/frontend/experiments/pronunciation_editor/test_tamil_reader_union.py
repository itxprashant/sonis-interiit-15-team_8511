from frontend.common.reading.pipeline import Frontend, detag

from .tamil_reader_union import features, proposals, render


def reference(raw, labels):
    tr={}; tagged,_=Frontend(lambda *a:labels).render_labels(raw,"ta-en",labels,trace=tr)
    return {"tagged": tagged,"plain": detag(tagged),"items": tr["source_items"]}


def test_role_choice_cannot_use_the_numeral_or_the_other_clause():
    a="பதிவு எண்: 00804; எண்ணிக்கை: 00804."
    b="பதிவு எண்: 97546; டிக்கெட்: 12345."
    for text, number in ((a,"00804"),(b,"97546")):
        l=text.index(number)
        fs=features(text,l,l+5,subword=True)
        assert all(not any(c.isdigit() for c in k) for k in fs)
        if text==a: first=fs
        else: assert fs==first


def test_reader_reuses_complete_practical_money_and_leaves_neighbour_and_punctuation():
    raw="தொகை ரூ.2.5 கோடி; ID 00804."
    old=reference(raw,["TA","TA","TA","EN","B-ID.en"])
    pp=proposals(raw)
    assert [(x["type"],raw[x["a"]:x["b"]]) for x in pp]==[("MONEY","ரூ.2.5 கோடி"),("integer","00804")]
    out=render(raw,old,"money",{})
    assert out["plain"].split(";")[1]==old["plain"].split(";")[1]
    assert "இரண்டரை கோடி ரூபாய்" in out["plain"] and ";" in out["plain"]


def test_no_partial_repair_of_ranges_codes_and_scaled_compounds():
    for text in ("ரூ. 2 கோடி முதல் ரூ. 4 கோடி வரை.","−ரூ. 804 கோடி.","AB-00804 உள்ளது.",
                 "விகிதம் 804:537.","எடை 804 kg.","ரூ. 2 கோடி 50 லட்சம்."):
        assert proposals(text)==[],text


def test_unseen_context_cannot_trigger_learned_override_from_bias_alone():
    from .tamil_reader_union import classify

    model = {"subword": {"intercept": -1.23, "weights": {"W:எண்ணிக்கை": 3.0}}}
    raw = "The screen shows 02341."
    (p,) = proposals(raw)
    baseline = reference(raw, ["EN", "EN", "EN", "B-CARDINAL.en"])
    assert classify(raw, p, "subword", model)[0] == "ID"
    assert render(raw, baseline, "evidence_agreement", model)["plain"] == baseline["plain"]
    known = "மீதமுள்ள எண்ணிக்கை 02341."
    (q,) = proposals(known)
    assert classify(known, q, "evidence_agreement", model)[0] == "Q"


def test_single_number_cannot_be_licensed_inside_a_spaced_postcode_or_phone():
    from .tamil_reader_union import classify, part_of_digit_group

    for a, b in (("613", "203"), ("09876", "54321")):
        for space in (" ", "\t", "\u00a0", "\u202f"):
            text = a + space + b
            for first, last in ((0, len(a)), (len(a + space), len(text))):
                assert part_of_digit_group(text, first, last)
                assert classify(text, {"a": first,"b": last}, "whole_number_supported", {}) == (None, None)
        for sep in ("; ", ", ", "\n", " முதல் ", " குறியீடு: "):
            text = a + sep + b
            assert not part_of_digit_group(text, 0, len(a))
            assert not part_of_digit_group(text, len(a+sep), len(text))
    assert not part_of_digit_group("613 2082", 0, 3)
