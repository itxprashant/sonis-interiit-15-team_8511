"""NAME = any proper noun (plan #9): a NAME the tagger reads in English keeps its Latin spelling; a native-language NAME is
transliterated as before."""
from frontend.renderer.pipeline import LiveXlit


class _Stub:
    def reply(self, words, need):
        return [None] * len(words)

    def name(self, part, lang):
        return f"<{part}:{lang}>"


def _names(words, labels, pair="hi-en"):
    return LiveXlit(_Stub(), name_translit=lambda core, lang: f"<{core}:{lang}>").for_reply(words, labels, pair)["names"]


def test_native_name_is_transliterated():
    assert _names(["Rahul", "ji"], ["B-NAME.hi", "HI"]) == {"Rahul": "<Rahul:hi>"}


def test_english_name_keeps_latin():
    assert _names(["Swiggy", "order"], ["B-NAME.en", "EN"]) == {}


def test_name_without_lang_is_transliterated():
    assert _names(["Kamal"], ["B-NAME"], "ta-en") == {"Kamal": "<Kamal:ta>"}


def test_english_company_ending_said_in_full():
    """the tagger keeps Ltd. inside an English NAME (2 Dec): LiveXlit keys the ending, the renderer drops its dot before ka"""
    from frontend.renderer.pipeline import _names_of
    from frontend.renderer.render import render
    words = "Reliance Industries Ltd. ka dividend aaya".split()
    labels = ["B-NAME.en", "I-NAME.en", "I-NAME.en", "HI", "HI", "HI"]
    x = LiveXlit(_Stub(), runs=True).for_reply(words, labels, "hi-en")
    assert x["names"] == {"Ltd": "Limited"}
    assert render(" ".join(words), labels, "hi-en", None, _names_of(x)) == "Reliance Industries Limited ka dividend aaya"
    assert LiveXlit(_Stub(), runs=False).for_reply(words, labels, "hi-en")["names"] == {}


def test_runs_and_stems():
    """a gazetteer phrase over the run (Anna Nagar), St before a name, the stem of a glued name (Kamal-kku -> Kamal)"""
    lx = LiveXlit(_Stub(), name_translit=lambda core, lang: f"<{core}>", runs=True)
    got = lx.for_reply(["Anna", "Nagar", "la", "Kamal-kku"], ["B-NAME.ta", "I-NAME.ta", "TA", "B-NAME.ta"], "ta-en")["names"]
    assert got == {"Anna": "அண்ணா", "Nagar": "நகர்", "Kamal-kku": "<Kamal-kku>", "Kamal": "<Kamal>"}
    got = lx.for_reply(["St.", "Mary's", "school"], ["B-NAME.hi", "I-NAME.hi", "HI"], "hi-en")["names"]
    assert got == {"St": "Saint", "Mary's": "<Mary's>"}
