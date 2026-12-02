"""Laptop checks of the sound inventory's renderers (§4.3)."""
from eval.experiments.ps_optional import inventory as I
from eval.experiments.ps_optional import pairs as P


def test_renderers():
    assert I.render("bh a r a t", "D") == "भरत"
    assert I.render("bh a r a t", "T1") == "பரத்"
    assert I.render("bh a r a t", "T2") == "ப⁴ரத்"
    assert I.render("t a m i zh", "T0") == "தமிழ்"
    assert I.render("t a m i zh", "L0") == "Tamizh"
    assert I.render("m oo h a n", "T0") == "மோகன்"
    assert I.render("m oo h a n", "T1") == "மோஹன்"
    assert I.render("dh r u v", "D") == "ध्रुव"
    assert I.render("c a n d a n", "T1") == "சந்தன்"
    assert I.render("f a r ii d", "T1") == "ஃபரீத்"


def test_pairs_flip_one_property():
    for c in P.contrasts():
        assert len(I.flip(c["a"], c["b"])) == 1, c


def test_ipa_in_recogniser_vocabulary():
    vocab = {"aːi", "aːu", "b", "bʰ", "c", "cʰ", "d̪", "d̪ʰ", "eː", "f", "g", "gʰ", "h", "i", "iː", "j", "k", "kʰ", "l", "m", "n", "oː", "p", "pʰ", "q", "r", "s", "t̪", "t̪ʰ", "u", "uː", "v", "x", "z", "ŋ", "ɑː", "ɕ", "ɖ", "ɖʰ", "ə", "ɟ", "ɟʰ", "ɣ", "ɦ", "ɲ", "ɳ", "ɽ", "ɽʱ", "ɾ", "ʂ", "ʈ", "ʈʰ", "|"}
    for s in P.names():
        assert set(I.ipa(s)) <= vocab, s


def test_script_parsers():
    assert I.deva_symbols("भरत") == ["bh", "a", "r", "a", "t"]
    assert I.deva_symbols("धर्मेंद्र") == ["dh", "a", "r", "m", "ee", "n", "d", "r", "a"]
    assert I.deva_symbols("कमला") == ["k", "a", "m", "l", "aa"]
    assert I.tamil_symbols("அழகு") == ["a", "zh", "a", "g", "u"]
    assert I.tamil_symbols("தமிழ்செல்வன்") == ["t", "a", "m", "i", "zh", "s", "e", "l", "v", "a", "nn"]
