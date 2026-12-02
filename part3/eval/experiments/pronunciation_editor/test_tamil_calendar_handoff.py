from frontend.common.reading.pipeline import Frontend, detag


def speak_date(source, n_date):
    labels = ["B-DATETIME.ta"] + ["I-DATETIME.ta"] * (n_date - 1) + ["TA"] * (len(source.split()) - n_date)
    spoken, facts = Frontend(None).render_labels(source, "ta-en", labels)
    return detag(spoken), [f["spec"] for f in facts]


def test_year_and_month_day_remain_separate_without_double_day_noun():
    for noun in ("தேதி", "தேதியில்", "தேதிக்கு", "தேதியன்று"):
        for n_tagged in (3, 4):
            out, fs = speak_date("2016 அக்டோபர் 22ம் " + noun + ", அறிவிப்பு வந்தது.", n_tagged)
            assert out == "இரண்டாயிரத்துப் பதினாறு அக்டோபர் இருபத்திரண்டாம் " + noun + ", அறிவிப்பு வந்தது."
            assert [(f["y"], f["mo"], f["d"]) for f in fs] == [(2016, None, None), (None, 10, 22)]


def test_written_repetition_and_real_breaks_are_not_deduplicated():
    a, _ = speak_date("2016 அக்டோபர் 22ம். தேதி மாறியது.", 3)
    assert "தேதி. தேதி மாறியது." in a
    b, _ = speak_date("அக்டோபர் 22ம் தேதி, தேதி மாறியது.", 3)
    assert "தேதி, தேதி மாறியது." in b
    c, _ = speak_date("அக்டோபர் 22ம் தேதி தேதி மாறியது.", 3)
    assert "தேதி தேதி மாறியது." in c


def test_explicit_code_can_override_a_year_item_but_a_month_cannot():
    from frontend.experiments.pronunciation_editor.tamil_reader_union import render
    # Both inputs give the model strong digit-reading evidence. The practical
    # tagger has read the same 2019 as a year both times.
    m = {"subword":{"intercept":-1.23,"weights":{"W:ஆகஸ்ட்":-2., "W:எண்":-2.}},
         "support":{"heads":{"ID":["எண்"], "Q":["அளவு"]},"background":["ஆகஸ்ட்"]}}
    for raw, labels, is_code in (("2019 ஆகஸ்ட் மாதம்.", ["B-DATETIME.ta","TA","TA"], False),
                                 ("பதிவு எண்: 2019.", ["TA","TA","B-DATETIME.ta"], True)):
        tr = {}; tagged,_ = Frontend(None).render_labels(raw,"ta-en",labels,trace=tr)
        base = {"items": tr["source_items"],"tagged": tagged,"plain": detag(tagged)}
        assert render(raw,base,"whole_number_evidence",m)["plain"] != base["plain"]
        assert render(raw,base,"date_veto",m)["plain"] == base["plain"]
        out = render(raw,base,"date_licensed",m)
        assert (out["plain"] != base["plain"]) == is_code
        assert ("இரண்டு பூஜ்யம் ஒன்று ஒன்பது" in out["plain"]) == is_code


def test_external_context_model_cannot_bypass_year_or_digit_block_checks():
    from frontend.experiments.pronunciation_editor.tamil_reader_union import render
    m={"support":{"heads":{"ID":["எண்"],"Q":["அளவு"]},"background":["ஆகஸ்ட்"]}}
    for raw, labels in (("2019 ஆகஸ்ட்.",["B-DATETIME.ta","TA"]),
                        ("பதிவு எண்: 613 203.",["TA","TA","B-CARDINAL.ta","B-CARDINAL.ta"])):
        trace={};tagged,_=Frontend(None).render_labels(raw,"ta-en",labels,trace=trace)
        base={"plain": detag(tagged),"tagged": tagged,"items": trace["source_items"]}
        out=render(raw,base,"date_licensed",m,context_selector=lambda *args:("ID",0.01))
        assert out["plain"]==base["plain"]
        assert not any(d["status"]=="replaced" for d in out["decisions"])
