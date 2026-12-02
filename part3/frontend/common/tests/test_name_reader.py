"""The name reader (frontend/common/name_reader.py) over a stand-in transliterator: each step's own case, the run readings, the
English company ending and the shipped gazetteer tables' shape."""
import re
import unicodedata

import pytest

from frontend.common import name_reader as nr
from frontend.common import scripts


class Stub:
    """IndicXlit stand-in: ``name`` wraps the word, ``nbest`` gives the spellings of ``NBEST`` (else the wrapped word)"""
    NBEST = {"om": ["ओएम", "ओम"], "sai": ["साई", "सै"]}

    def name(self, text, lang):
        return f"<{text}>"

    def nbest(self, word, lang):
        return self.NBEST.get(word.lower(), [f"<{word}>"])


def read(core, lang="hi", tl=None):
    return nr.make_reader(tl or Stub())(core, lang)


@pytest.mark.parametrize("core,lang,want", [
    ("Rahul", "hi", "राहुल"),                       # the names table
    ("Rahul", "ta", "ராகுல்"),
    ("Rahul's", "hi", "राहुल्स"),                    # possessive: the stem and an s
    ("Nagar", "hi", "नगर"),                          # the gazetteer lexicon
    ("Salai", "ta", "சாலை"),
    ("Dr", "hi", "Doctor"),                          # a title
    ("Bank of Baroda", "hi", "<Bank> of बड़ौदा"),    # an English function word stays; Baroda: the lexicon; Bank: a common word, IndicXlit
    ("Pvt", "hi", "Private"),                        # an English short form
    ("ICICI", "ta", "I C I C I"),                    # a spelled acronym
    ("MG", "hi", "M G"),                             # no vowel, IndicXlit's word does not spell it
    ("J", "hi", "J"),                                # an initial
    ("R.Zorvik", "hi", "R <Zorvik>"),                # glued pieces
    ("om", "hi", "ओम"),                              # a short piece: the n-best candidate that does not spell O M
    ("Zorvík", "hi", "<Zorvik>"),                    # diacritics folded
    ("राहुल", "hi", "राहुल"),                          # native letters as written
])
def test_steps(core, lang, want):
    assert read(core, lang) == want


def test_word_acronym_spelled_by_xlit():
    class Spells:
        def name(self, text, lang):
            return "एआईएमएस" if text == "aims" else "एम्स"
    assert read("AIIMS", "hi", Spells()) == "एम्स"     # IndicXlit spells the word form's letters: the acronym as written


@pytest.mark.parametrize("word,own", [("Ltd.", True), ("Co", True), ("Jr.", True), ("Pvt", True), ("St.", True),
                                      ("Kumar.", False), ("Infosys", False), ("4.", False)])
def test_own_dot(word, own):
    assert nr.own_dot(word) is own


def test_letter_guard_needs_nbest():
    class NoNbest:
        def name(self, text, lang):
            return "यूएक्स"
    assert read("ux", "hi", NoNbest()) == "यूएक्स"       # a transliterator without n-best: IndicXlit's top-1


def test_steps_switch_off():
    assert nr.make_reader(Stub(), steps=tuple(s for s in nr.STEPS if s != "en_abbr"))("Pvt", "hi") == "P V T"   # no vowel
    assert nr.make_reader(Stub(), lexicon={})("Nagar", "hi") == "<Nagar>"


def test_run_readings():
    ph = nr.phrase_table()
    assert nr.run_readings(["Anna", "Nagar"], "ta", ph) == ["அண்ணா", "நகர்"]
    assert nr.run_readings(["St", "Mary's"], "hi", ph) == ["Saint", None]
    assert nr.run_readings(["Park", "St"], "hi", ph) == [None, "Street"]
    assert nr.run_readings(["Gate", "No", "4"], "hi", ph, ["Gate", "No.", "4"]) == [None, "Number", None]
    assert nr.run_readings(["Ravi", "Kumar"], "hi", {}) == [None, None]


@pytest.mark.parametrize("words,i,want", [
    ("Reliance Industries Ltd. ka".split(), 2, "Limited"),
    ("Sharma Traders Pvt Ltd".split(), 2, "Private"),
    ("Mehta & Sons Co. ka".split(), 3, "Company"),
    ("Samsung Galaxy Tab".split(), 2, None),          # a brand word that is also a short form
    ("Google Docs".split(), 1, None),
    ("Infosys".split(), 0, None),
])
def test_english_ending(words, i, want):
    assert nr.english_ending(words, i) == want


def test_gap_guard():
    from frontend.data.build_name_lexicon import chat_words, common_english, gap_guard
    ref = {"hi": {"bank": "बैंक", "hume": "ह्यूम"}}
    filled = {"hi": {"bank": "बैंक", "hume": "ह्यूम", "hame": "हामे", "ram": "राम", "ji": "जी"}}
    chat = {"hi": {"hame": "हमें", "hume": "हमें", "ji": "जी"}}
    # a Gemma-only key a chat word spells otherwise goes; a reference key and an agreeing spelling stay
    assert gap_guard(ref, filled, chat) == {"hi": {"bank": "बैंक", "hume": "ह्यूम", "ram": "राम", "ji": "जी"}}
    # a Gemma-only common English word goes too (pay: पाय, a foreign name's Pay); a reference key stays though it is common
    filled["hi"]["pay"] = "पाय"
    assert gap_guard(ref, filled, chat, frozenset({"pay", "bank"})) == {"hi": {"bank": "बैंक", "hume": "ह्यूम", "ram": "राम", "ji": "जी"}}
    assert chat_words()["hi"]["ji"] == "जी" and {"pay", "date"} <= common_english()
    lex = nr.word_table()["hi"]
    assert not {"hame", "bahar", "pay", "date"} & set(lex)          # the shipped tables are guarded


def test_audit_drop():
    from frontend.data.build_name_lexicon import audit_drop, audit_drops, common_english
    ref = {"hi": {"sanjay date": "संजय दाते"}}
    filled = {"hi": {"sanjay date": "संजय दाते", "phone pay": "फोन पाय", "hay": "हाय", "ram": "राम"}}
    drops = frozenset({("hi", "pay", "पाय"), ("hi", "hay", "हाय"), ("hi", "date", "दाते")})
    # a Gemma-only row that spells a listed word so goes, a lexicon key or one word of a phrase; a reference row stays
    assert audit_drop(ref, filled, drops) == {"hi": {"sanjay date": "संजय दाते", "ram": "राम"}}
    assert ("hi", "pay", "पाय") in audit_drops()
    shipped = {(lang, w, s) for lang, d in nr.phrase_table().items() for k, v in d.items() for w, s in zip(k.split(), v.split())}
    assert ("hi", "pay", "पाय") not in shipped                  # the shipped phrases are audited (Pratibha Ray राय: Wikidata, kept)
    common = common_english()
    assert not any(all(w in common for w in k.split()) for t in (nr.word_table(), nr.phrase_table()) for d in t.values() for k in d)


@pytest.mark.parametrize("load", [nr.word_table, nr.phrase_table])
def test_tables(load):
    t = load()
    assert set(t) == {"hi", "ta"} and all(len(d) > 1000 for d in t.values())
    for lang, d in t.items():
        code = scripts.WRITTEN_AS.get(lang, lang)
        for k, v in d.items():
            assert k == k.lower() and re.search("[a-z]", k) and v == unicodedata.normalize("NFC", v), (lang, k, v)
            assert all(scripts.is_native(w, code) for w in v.split()), (lang, k, v)
            if load is nr.phrase_table:
                assert len(k.split()) == len(v.split()) >= 2, (lang, k, v)
