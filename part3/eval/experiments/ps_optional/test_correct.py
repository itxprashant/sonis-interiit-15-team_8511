"""The sound lexicon hook (``correct.sound_lexicon``) on the shipped S1 map: laptop, no models."""
from eval.experiments.ps_optional.correct import render_for, sound_lexicon


def test_lexicon_writes_by_the_map():
    hook = sound_lexicon({"Gaurav": "g au r a v", "Tamizhselvan": "t a m i zh s e l v a nn"}, base=lambda w, lang: f"<{w}>")
    # a Tamil reply: Tamil script cannot write the voicing of g, so the map writes the name in Devanagari
    assert hook("Gaurav", "ta") == render_for("g au r a v", "ta")["choice"]["text"] == "गौरव"
    # a Hindi reply: Devanagari writes Gaurav natively
    assert hook("gaurav", "hi") == "गौरव"
    # ழ in a Hindi reply: the map's choice is Latin zh
    assert hook("Tamizhselvan", "hi") == render_for("t a m i zh s e l v a nn", "hi")["choice"]["text"]
    # parts not in the lexicon go to the base path unchanged; punctuation stays
    assert hook("Dr. Gaurav", "ta") == "<Dr.> गौरव"
    assert hook("Gaurav,", "hi") == "गौरव,"


def test_bad_sounds_fail_early():
    import pytest
    with pytest.raises(ValueError):
        sound_lexicon({"X": "not a sound"})


def test_through_the_real_renderer():
    """The hook in the frontend's own renderer (labels given, no tagger): the name span is written by the map, the
    rest of the reply as without the hook."""
    from frontend.common.reading.render import render
    base = lambda w, lang: w
    hook = sound_lexicon({"Gaurav": "g au r a v"}, base=base)
    raw = "வணக்கம் Gaurav, உங்கள் முன்பதிவு உறுதி செய்யப்பட்டது."
    labels = ["TA", "B-NAME.ta", "TA", "TA", "TA", "TA"]
    plain = render(raw, labels, "ta-en", name_translit=base)
    fixed = render(raw, labels, "ta-en", name_translit=hook)
    assert "गौरव" in fixed and "गौरव" not in plain
    assert fixed.replace("गौरव", "Gaurav") == plain
