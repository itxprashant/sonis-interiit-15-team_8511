"""The engine API of docs/plans/rules_decoupling.md WP1 (E1 to E8): cue lookups with provenance, phrase lookups, language
policies and terms, tables, the numerals adapter, the script builtins and the language registry. Small rule roots are written
to a temporary folder, so no test depends on the shipped words."""
import json

import pytest

from frontend.common import scripts as SC
from frontend.renderer import book as B
from frontend.renderer.book import RuleError
from frontend.renderer.engine import Context, Engine, engine

LANG = 'language(name = "{n}")\n'


def make_root(tmp_path, files):
    root = tmp_path / "rules"
    if root.exists():
        import shutil
        shutil.rmtree(root)
    (root / "common").mkdir(parents=True, exist_ok=True)
    (root / "index.star").write_text('languages("en", "hi", "ta", "te")\n', encoding="utf-8")
    for code in ("en", "hi", "ta", "te"):
        (root / code).mkdir()
        (root / code / "language.star").write_text(LANG.format(n=code), encoding="utf-8")
    for rel, text in files.items():
        (root / rel).write_text(text, encoding="utf-8")
    return root


def small(tmp_path, files):
    data = B._evaluate(make_root(tmp_path, files))
    return Engine(json.loads(json.dumps(data, ensure_ascii=False)))         # through JSON, as a cached book is


@pytest.fixture
def E(tmp_path):
    return small(tmp_path, {
        "en/cues.star": 'lexicon("cue_a", ["Road", "pin"])\nlexicon("cue_b", {"statement": {"x": 1}})\n'
                        'lexicon_stems("cue_s", {"manee": {"stem": 1}})\n',
        "hi/cues.star": 'lexicon("cue_a", ["सड़क", "pin", "पता"])\nlexicon("cue_ph", {"घंटे": {"unit": "hour"}, "घंटे बाद": {"unit": "later"}})\n'
                        'lexicon_stems("cue_s", {"घंट": {"stem": 2}})\n',
        "te/cues.star": 'lexicon("cue_a", ["రోడ్డు", "ten"])\nlexicon("cue_ph", {"గంటలు": {"unit": "hour"}})\n',
        "ta/cues.star": 'lexicon("cue_ph", {"மணி நேரம்": {"unit": "hour", "style": "time"}, "மணி": {"unit": "hour"}})\n'
                        'lexicon("cue_a", ["முகவரி", "delivery-க்கு"])\n',
    })


# ------------------------------------------------------------------------------------------------------ E1 cue
def test_cue_without_langs_is_lexicon_has(E):
    for name in ("cue_a", "cue_b", "cue_s", "cue_ph", "missing"):
        for w in ("road", "ROAD", "pin", "सड़क", "statement", "ten", "மணி", "nope", "", "घंटों"):
            assert E.cue(name, w) == (bool(w) and E.lexicon_has(name, w))


def test_cue_lowercases_rows_and_words(E):
    assert E.cue("cue_a", "road") and E.cue("cue_a", "Road")


def test_cue_langs_scope(E):
    assert E.cue("cue_a", "road", langs={"en"})
    assert not E.cue("cue_a", "road", langs={"hi", "ta"})
    assert E.cue("cue_a", "pin", langs={"hi"}) and E.cue("cue_a", "pin", langs={"en"})   # declared by two languages
    assert not E.cue("cue_a", "pin", langs={"ta"})
    assert not E.cue("cue_a", "ten", langs={"en", "hi", "ta"})                           # a te row, invisible to the others
    assert E.cue("cue_a", "ten", langs={"te"})


def test_pair_union_keeps_today_and_hides_a_new_language(E):
    hi, ta, te = E.cue_langs("hi-en"), E.cue_langs("ta-en"), E.cue_langs("te-en")
    assert hi == {"en", "hi", "ta"} and ta == hi and te == hi | {"te"}
    assert E.cue("cue_a", "முகவரி", langs=hi) and E.cue("cue_a", "सड़क", langs=ta)        # Hindi words count in a Tamil reply
    assert not E.cue("cue_a", "రోడ్డు", langs=hi) and E.cue("cue_a", "రోడ్డు", langs=te)


def test_declared_stems_and_their_scope(E):
    assert E.cue("cue_s", "घंटों") and E.cue("cue_s", "manees")
    assert E.cue("cue_s", "घंटों", langs={"hi"}) and not E.cue("cue_s", "घंटों", langs={"en"})


def test_stem_flag_is_the_native_prefix_rule(E):
    assert not E.cue("cue_a", "முகவரிக்கு") and E.cue("cue_a", "முகவரிக்கு", stem=True)
    assert E.cue("cue_a", "delivery-க்குள்", stem=True)                                 # a mixed row is non-ASCII too
    assert not E.cue("cue_a", "roads", stem=True)                                       # Latin words never match by prefix
    assert not E.cue("cue_a", "पताका", stem=False) and E.cue("cue_a", "पताका", stem=True)


def test_stem_flag_matches_cues_stem_in():
    from frontend.planner import cues as C
    engine()
    E2 = Engine.__new__(Engine)                                                          # the shipped book has no cue lexicons yet:
    E2.lexicons = {"t": ({w: {} for w in C.ADDRESS}, {})}                               # fill one with a planner set and compare
    E2._by_lang, E2._cue_views = {}, {}
    for w in ("पता", "पते", "வீட்டில்", "முகவரிக்கு", "road", "roads", "க", "கி", "डॉ", "xyz", "delivery-க்குள்", "मकानों"):
        assert E2.cue("t", w, stem=True) == C.stem_in(w, C.ADDRESS), w


def test_short_native_rows_are_exact_only(tmp_path):
    E = small(tmp_path, {"ta/s.star": 'lexicon("u", ["ரூ"])\n'})
    assert E.cue("u", "ரூ", stem=True) and not E.cue("u", "ரூபாய்", stem=True)


# ------------------------------------------------------------------------------------------------------ E2 phrase
def test_phrase_longest_row_first(E):
    got = E.phrase("cue_ph", ["மணி", "நேரம்", "ஆகும்"], 0)
    assert got == ({"unit": "hour", "style": "time"}, 2)
    assert E.phrase("cue_ph", ["மணி", "ஆகும்"], 0) == ({"unit": "hour"}, 1)
    assert E.phrase("cue_ph", ["x", "घंटे", "बाद"], 1) == ({"unit": "later"}, 2)
    assert E.phrase("cue_ph", ["x", "घंटे", "लगेंगे"], 1) == ({"unit": "hour"}, 1)


def test_phrase_misses_and_bounds(E):
    assert E.phrase("cue_ph", ["nothing"], 0) is None
    assert E.phrase("cue_ph", ["मणि"], 5) is None and E.phrase("cue_ph", [], 0) is None
    assert E.phrase("nope", ["a"], 0) is None


def test_phrase_langs_and_stem(E):
    assert E.phrase("cue_ph", ["மணி", "நேரம்"], 0, langs={"hi"}) is None
    assert E.phrase("cue_ph", ["மணி", "நேரம்"], 0, langs={"ta"})[1] == 2
    assert E.phrase("cue_ph", ["மணிக்கு"], 0) is None
    assert E.phrase("cue_ph", ["மணிக்கு"], 0, stem=True) == ({"unit": "hour"}, 1)       # a native word + case ending
    assert E.phrase("cue_ph", ["மணி", "நேரம்தான்"], 0, stem=True)[1] == 2


def test_phrase_declared_stem_takes_one_word(E):
    assert E.phrase("cue_s", ["घंटों"], 0) == ({"stem": 2}, 1)


# ------------------------------------------------------------------------------------------------------ book: by_lang, tables, keys
def test_book_records_by_lang(tmp_path):
    data = B._evaluate(make_root(tmp_path, {"en/a.star": 'lexicon("c", ["x", "y"])\n', "hi/a.star": 'lexicon("c", ["y", "z"])\n'}))
    assert data["lexicons"]["c"]["by_lang"] == {"x": ["en"], "y": ["en", "hi"], "z": ["hi"]}
    assert data["format"] == B.FORMAT_VERSION >= 3


def test_first_language_keeps_the_value(tmp_path):
    E = small(tmp_path, {"en/a.star": 'lexicon("c", {"y": {"v": 1}})\n', "hi/a.star": 'lexicon("c", {"y": {"v": 2}})\n'})
    assert E.lexicon_value("c", "y") == {"v": 1} and E.cue("c", "y", langs={"hi"})


def test_table_declaration(tmp_path):
    E = small(tmp_path, {"hi/t.star": 'table("parts", {"morning": "सुबह", "slots": [[5, "a"], [12, "b"]], "n": 3, "ok": True, "no": None})\n',
                         "ta/t.star": 'table("parts", {"morning": "காலை"})\n'})
    assert E.table("hi", "parts")["morning"] == "सुबह" and E.table("ta", "parts") == {"morning": "காலை"}
    assert E.tables["hi"]["parts"]["slots"] == [[5, "a"], [12, "b"]]
    assert E.table("en", "parts", {}) == {} and E.tables["en"] == {}
    with pytest.raises(KeyError):
        E.table("en", "parts")


def test_table_errors(tmp_path):
    with pytest.raises(RuleError, match="twice"):
        B._evaluate(make_root(tmp_path, {"hi/t.star": 'table("a", 1)\ntable("a", 2)\n'}))
    with pytest.raises(RuleError, match="strings"):
        B._evaluate(make_root(tmp_path, {"hi/t.star": 'table("a", {1: "x"})\n'}))
    with pytest.raises(RuleError, match="language folder"):
        B._evaluate(make_root(tmp_path, {"common/t.star": 'table("a", 1)\n'}))


def test_table_in_expressions(tmp_path):
    E = small(tmp_path, {"hi/t.star": 'table("w", {"a": "x"})\nreader("number", cases = [case(say = \'{table_get("w", v)}\')], args = ["v"])\n'
                                      'reader("t2", cases = [case(value = \'table("w")\')], args = ["v"])\n'})
    assert E.readers["hi"]["t2"]("a") == {"a": "x"}
    assert E._functions["hi"]["table_get"]("w", "a") == "x" and E._functions["hi"]["table_get"]("w", "b", "d") == "d"


def test_language_policies_and_defaults(tmp_path):
    E = small(tmp_path, {"hi/p.star": 'language(full_stop = "।", translit = True, duration_style = "time", letter_names = {"B": "bee"})\n'
                                      'language(terms = {"minute_word": "मिनट"})\n',
                         "ta/p.star": 'language(sentence_marks = ".!")\n'})
    assert E.policy("hi", "translit") is True and E.policy("en", "translit") is False
    assert E.policy("hi", "duration_style") == "time" and E.policy("en", "duration_style") == "measure"
    assert E.policy("hi", "letter_names") == {"B": "bee"} and E.policy("en", "letter_names") == {}
    assert E.policy("hi", "sentence_marks") == "।." and E.policy("en", "sentence_marks") == "." and E.policy("ta", "sentence_marks") == ".!"
    assert E.sentence_marks() == ".।!" and E.term("hi", "minute_word") == "मिनट"
    with pytest.raises(KeyError):
        E.term("en", "minute_word")


def test_language_key_errors(tmp_path):
    with pytest.raises(RuleError, match="duration_style"):
        B._evaluate(make_root(tmp_path, {"hi/p.star": 'language(duration_style = "x")\n'}))
    with pytest.raises(RuleError, match="unknown language"):
        B._evaluate(make_root(tmp_path, {"hi/p.star": 'language(bogus = 1)\n'}))


def test_format_version_changes_the_cache_key(tmp_path):
    root = make_root(tmp_path, {})
    assert B.source_hash(root) != __import__("hashlib").sha1(b"format 2").hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------ E5 numerals
@pytest.mark.parametrize("code,digit7,card21", [("en", "seven", "twenty one"), ("hi", "सात", "इक्कीस"),
                                                ("ta", "ஏழு", "இருபத்தொன்று"), ("te", "ఏడు", "ఇరవై ఒకటి")])
def test_numerals_adapter(code, digit7, card21):
    from frontend.renderer import codes
    n = engine().numerals(code)
    assert n.digit(7) == digit7 and n.cardinal(21) == card21 and n.code == code
    assert n.plus == engine().term(code, "plus") == codes._plus(code)
    assert n.digits("77") == f"{digit7} {digit7}" and n.has("ordinal") and n.has("quantity")
    assert [n.digit(d) for d in range(10)] == [codes._digit(code, d) for d in range(10)]


def test_numerals_adapter_matches_codes_tables():
    from frontend.renderer import codes
    for code in ("en", "hi", "ta"):
        n = engine().numerals(code)
        assert all(n.digit(d) == codes._digit(code, d) for d in range(10))
        assert all(n.cardinal(v) == codes._card(code)(v) for v in (0, 5, 99, 100, 1234, 100000))


def test_numerals_without_module(E):
    with pytest.raises(KeyError):
        E.numerals("en")


# ------------------------------------------------------------------------------------------------------ E6 scripts
@pytest.mark.parametrize("text,native,script", [("hello", False, "en"), ("नमस्ते", True, "hi"), ("வணக்கம்", True, "ta"),
                                                 ("తెలుగు", True, "te"), ("ಕನ್ನಡ", True, "kn"), ("₹500", False, None), ("a क", True, "hi"),
                                                 ("", False, None), ("12", False, None)])
def test_script_builtins(text, native, script):
    assert SC.is_native(text) is native and SC.script_of(text) == script


def test_is_native_one_script():
    assert SC.is_native("क a", "hi") and not SC.is_native("क a", "ta") and SC.is_native("ಕ", "kn")


def test_builtins_in_expressions(tmp_path):
    E = small(tmp_path, {"hi/t.star": 'reader("number", cases = [case(when = \'is_native(w) and script_of(w) == "hi"\', say = "yes"), case(say = "no")], args = ["w"])\n'})
    assert E.readers["hi"]["number"]("क") == "yes" and E.readers["hi"]["number"]("k") == "no"


# ------------------------------------------------------------------------------------------------------ E8 registry
def test_registry_is_the_rule_book():
    reg = SC.registry()
    assert list(reg) == ["en", "hi", "ta", "te"]
    assert reg["hi"].block == SC.SCRIPTS["hi"] == (0x0900, 0x097F) and reg["hi"].digit_zero == 0x0966
    assert reg["en"].block is None and reg["en"].full_stop == "."
    assert reg["hi"].sentence_marks == "।." and reg["hi"].native and not reg["en"].native


def test_registry_and_scripts_agree():
    assert SC.disagreements() == []


def test_of_pair_and_labels():
    assert SC.of_pair("hi-en") == "hi" and SC.of_pair("ta-en") == "ta"
    assert SC.label_set("hi-en") == ("HI", "EN") and SC.label_set() == ("EN", "HI", "TA", "TE")
    assert SC.sentence_marks() == ".।"


def test_context_still_builds():                                                         # the engine module imports scripts
    assert Context(["a"]).word(0) == "a"
