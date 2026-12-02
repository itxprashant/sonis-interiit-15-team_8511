"""The parse-only fallback without a GPU: which spans are sent (parse failures only), grammar validity (xgrammar, when
installed), the option lists code makes, and ``FakeProposer`` end to end through ``render_tagging``."""
import pytest

from frontend.fallback import Escalator, build, leaks, spans
from frontend.fallback.escalator import join_failed
from frontend.fallback.propose import FakeProposer, Proposer


class ListProposer(Proposer):
    """Returns fixed candidates (for routing/apply tests)."""
    def __init__(self, table):
        self.table = table

    def propose(self, reqs):
        return [self.table.get(" ".join(r["words"][r["start"]:r["end"]]), [("x", 0.0)]) for r in reqs]


def test_spans():
    assert spans(["HI", "B-MONEY.hi", "I-MONEY.hi", "EN"]) == [(0, 1, "PLAIN", "hi"), (1, 3, "MONEY", "hi"), (3, 4, "PLAIN", "en")]


def test_only_parse_failures_are_sent():
    esc = Escalator(ListProposer({}))
    words = ["Aapka", "Rcpt.", "ID", "TXN4521", "ka", "refund", "3-5", "din", "me", "aayega"]
    labels = ["HI", "EN", "B-LETTERS.en", "B-ID.en", "HI", "EN", "B-RANGE.hi", "I-RANGE.hi", "HI", "HI"]
    assert not esc.decide(words, labels, "hi-en")                      # the rules parsed everything: nothing is sent
    reqs = esc.decide(words, labels, "hi-en", parse_fail=[(6, 8, "RANGE"), (3, 4, "ID"), (1, 2, "PLAIN")])
    assert [(r["start"], r["end"], r["reason"], r["tag"], r["lang"]) for r in reqs] == [(6, 8, "parse", "RANGE", "hi")]   # ID and plain words never
    assert esc.stats["sent"] == 1


def test_leaks():
    assert leaks("teen 5 din") and leaks("३ din") and not leaks("तीन से पाँच दिन")


def test_grammar_text():
    g = build("RANGE", "hi", "hi-en")
    assert "root ::=" in g and '"से"' in g and "tamil" not in g.split("word ::=")[1].split("\n")[0]
    assert "spelled" in build("LETTERS", "en", "hi-en")
    g = build(None, None, "ta-en")
    assert "num_en" in g and "num_ta" in g and "deva" not in g.split("word ::=")[1].split("\n")[0]


def test_grammar_compiles_and_blocks_numerals():
    xgr = pytest.importorskip("xgrammar", reason="xgrammar not installed")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained("google/muril-base-cased", local_files_only=True)
    except OSError:
        pytest.skip("MuRIL tokenizer not cached")
    info = xgr.TokenizerInfo.from_huggingface(tok, stop_token_ids=[tok.sep_token_id])
    comp = xgr.GrammarCompiler(info)

    def ok(cg, s):
        m = xgr.GrammarMatcher(cg)
        return m.accept_string(s) and m.accept_token(tok.sep_token_id) and m.is_terminated()
    cases = {("RANGE", "hi", "hi-en"): (["तीन से पाँच दिन", "teen se paanch din"], ["3 se 5 din", "three Days", "३ din"]),
             ("MONEY", "en", "hi-en"): (["two point five lakh rupees"], ["₹ two lakh", "दो लाख"]),
             ("MEASURE", "ta", "ta-en"): (["இரண்டரை கிலோ"], ["2.5 kilo", "two Kilo"]),
             ("LETTERS", "en", "hi-en"): (["O T P", "sim"], ["O T P hai"]),
             (None, None, "hi-en"): (["transaction number", "ट्रांज़ैक्शन नंबर"], ["txn-4521", "நாலரை"])}
    for (tag, lang, pair), (good, bad) in cases.items():
        cg = comp.compile_grammar(build(tag, lang, pair))
        assert all(ok(cg, s) for s in good), (tag, lang)
        assert not any(ok(cg, s) for s in bad), (tag, lang)



def test_a_failed_range_across_a_language_change_is_one_span():
    labels = ["B-RANGE.hi", "B-RANGE.en", "HI"]
    assert join_failed(spans(labels), {(0, 2): "RANGE"}) == [(0, 2, "RANGE", "hi"), (2, 3, "PLAIN", "hi")]
    reqs = Escalator(ListProposer({})).decide(["5", "to", "ok"], labels, "hi-en", parse_fail=[(0, 2, "RANGE")])
    assert [(r["start"], r["end"], r["reason"]) for r in reqs] == [(0, 2, "parse")]


def _opts(surface, pair="hi-en", hint=None):
    from frontend.fallback.choices import options
    w = surface.split()
    return options({"words": w, "start": 0, "end": len(w), "pair": pair, "tag": None, "hint": hint})


def test_bare_number_is_whole_not_digits():
    opts = _opts("4821")
    assert "चार हज़ार आठ सौ इक्कीस" in opts and "चार आठ दो एक" not in opts


def test_leading_zero_and_long_numbers_are_digits_only():
    assert _opts("0091") == ["शून्य शून्य नौ एक", "zero zero nine one"]
    assert all(" " in o and len(o.split()) == 9 for o in _opts("123456789"))


def test_amount_has_one_number_and_no_digit_reading():
    opts = _opts("₹62,179", "ta-en", "MONEY")
    assert opts and all("ஆறு இரண்டு" not in o for o in opts)


def test_plain_decimal_offers_no_rupees_or_dates():
    assert not [o for o in _opts("1.5") if "रुपये" in o or "May" in o]


def test_number_then_words_locks_the_number():
    from frontend.fallback.choices import FREE, Template
    assert _opts("4din") == Template((["चार", "four"], (FREE, 3)), ("4", "din"))      # a short word may be a short form: up to 3 words
    assert _opts("12 parathe") == Template((["बारह", "twelve"], (FREE, 1)), ("12", "parathe"))
    assert _opts("2-3 working days.") == ["two to three working days"]   # a table unit in English: no model
    assert _opts("3 yrs") == ["three years", "तीन साल"] and _opts("140kmh")[0] == "one hundred forty kilometers per hour"
    assert _opts("5 kg") == ["पाँच किलो", "five kilos", "five kilo"]       # not the scorer's "five K G"
    assert _opts("70 किमी") == ["सत्तर किलोमीटर"]                  # a unit short form is expanded
    assert _opts("2 बार") == ["दो बार"]                            # Indic words kept as written: no model
    assert _opts("2-3 din").parts[0][0] == "दो से तीन"
    for other in ("Sec377", "10+2 pass", "3D", "COVID-19"):        # letters first, two numbers, letter names: the rules
        assert _opts(other) == []


def test_written_endings_and_signs_survive():
    assert _opts("13वें") == ["तेरहवें"] and _opts("12 वीं") == ["बारहवीं"]
    assert _opts("20 परसेंट") == ["बीस परसेंट"]
    assert all(o.startswith("ஒன்றாம்") for o in _opts("1ஆம் தேதி", "ta-en"))
    assert any("லட்சம்" in o for o in _opts("₹25லட்சம்", "ta-en", "MONEY"))
    assert all("माइनस" in o or "minus" in o for o in _opts("-7.3%"))
    assert "दो हज़ार आठ सौ रुपये" in _opts("Rs 2,800/-", hint="MONEY")


def test_table_acronyms_skip_the_model():
    assert _opts("UPI", hint="LETTERS") == ["U P I"]               # the table spells it
    assert _opts("(ISRO)", hint="LETTERS") == ["isro"]
    assert _opts("SIM", hint="LETTERS").parts == (["S I M", "sim"],)   # the table allows both: the model picks
    assert _opts("XQZW", hint="LETTERS").parts == (["X Q Z W", "xqzw"],)   # not in the table: letters or the word, never anything else
    assert _opts("JBL, ZTE", hint="LETTERS").parts == (["J B L", "jbl"], ["Z T E", "zte"])
    assert _opts("UPI ID", hint="LETTERS") == ["U P I I D"] and _opts("c.b.I.", hint="LETTERS") == ["C B I"]
    assert _opts("upi", hint="LETTERS").parts == (["U P I", "upi"],)   # lowercase may be a word: the model picks
    assert _opts("(ISRO) HQ", hint="LETTERS").parts == (["isro"], ["H Q", "hq"])
    assert _opts("#GST", hint="LETTERS") == ["G S T"] and _opts("BS6", hint="LETTERS") != ["B S"]
    assert _opts("आर डी", hint="LETTERS") == ["आर डी"] and _opts("दूसरी", hint="ORDINAL") == []   # already as it is said
    assert _opts("yrs", hint="MEASURE") is None                    # a Latin word without digits: the model writes


def test_words_stay_free():
    assert _opts("bahut", hint="CARDINAL") is None


def test_read_never_asks_the_model_when_code_decides():
    from frontend.fallback.escalator import Escalator

    class Spy:
        def __init__(self):
            self.reqs = []

        def propose(self, reqs):
            self.reqs += reqs
            return [[(r["choices"][0] if r.get("choices") else "kuch", -1.0)] for r in reqs]

    spy = Spy()
    base = {"pair": "hi-en", "tag": None, "lang": None, "reason": "parse", "lang_hint": None}
    out = Escalator(spy).read([
        dict(base, words=["UPI", "se"], start=0, end=1, hint="LETTERS"),
        dict(base, words=["(ISRO)", "ne"], start=0, end=1, hint="LETTERS"),
        dict(base, words=["bhai", "4821"], start=1, end=2, hint="CARDINAL"),
        dict(base, words=["accha", "hai"], start=0, end=1, hint="CARDINAL")])
    assert [r["reading"] for r in out[:2]] == ["U P I", "isro"]
    assert len(spy.reqs) == 2 and spy.reqs[0].get("choices") and not spy.reqs[1].get("choices")
    assert out[2]["reading"] == spy.reqs[0]["choices"][0]


def test_lists_keep_what_training_rows_say():
    """Cases found by running the 70k training rows through ``options`` (the list must hold the gold reading)."""
    assert _opts("₹10 लाख", hint="MONEY")[0] == "दस लाख रुपये"       # the scale word is kept, the rupees still come last
    assert _opts("27 फीसदी", hint="MEASURE") == ["सत्ताईस फीसदी"]
    assert "one rupee" in _opts("1 rupee", hint="MONEY")
    assert _opts("500 500")[:2] == ["पाँच सौ पाँच सौ", "five hundred five hundred"]   # two numbers, not five lakh
    assert "तीन बजे" in _opts("3", hint="DATETIME") and "तीन बजे" not in _opts("3", hint="CARDINAL")
    assert "पाँच हज़ार रुपये" in _opts("5000", hint="MONEY") and _opts("5000", hint="CARDINAL") == ["पाँच हज़ार", "five thousand"]
    assert _opts("4.5/5") == []                                      # the verbaliser raises on it: the rules read it, no crash


def test_tamil_ordinal_ending_stays_in_the_span():
    from frontend.fallback.escalator import split_suffix
    req = {"words": ["12-வது", "padam"], "start": 0, "end": 1, "pair": "ta-en", "tag": "ORDINAL", "lang": "ta"}
    assert split_suffix(req) == (req, "")
    from frontend.fallback.choices import options
    assert options(req) == ["பன்னிரண்டாவது", "twelfth"]              # never "twelve"
    q, suf = split_suffix(dict(req, words=["11:30-க்கு", "vaanga"]))
    assert suf == "க்கு" and q["words"][:2] == ["11:30", "க்கு"]


def test_fake_proposer_end_to_end_through_render_tagging():
    """A span no rule parses reaches the reader and comes back through the ``llm`` link; a span the rules parse is never
    sent; ``reader=None`` gives the rules' text."""
    from frontend.renderer.render import render_tagging
    from frontend.renderer.spans import from_labels

    def run(text, labels, reader):
        return render_tagging(from_labels(text.split(), labels.split(), "hi-en"), reader=reader)

    parsed = Escalator(FakeProposer())
    assert run("12 parathe mile", "B-CARDINAL.hi HI HI", parsed)[0] == run("12 parathe mile", "B-CARDINAL.hi HI HI", None)[0]
    assert parsed.stats["sent"] == 0                                    # confident and parsed: never sent

    bad = "B-MONEY.hi HI HI".replace("B-MONEY.hi HI HI", "HI B-MONEY.hi HI")
    off, _ = run("bhai 2x3y kal", bad, None)
    reader = Escalator(FakeProposer())
    on, recs = run("bhai 2x3y kal", bad, reader)
    money = next(r for r in recs if r["leaf"] == "MONEY")
    assert off.startswith("<hi>bhai") and reader.stats["sent"] == 1
    assert money["link"] == "llm" and money["llm_reason"] == "parse" and money["llm_ms"] >= 0
    assert money["llm_reading"] and money["llm_reading"] in on


def test_a_glued_ending_or_word_is_said_once():
    """The reader reads the span's words as written (the Tamil ending split off and put back by the escalator, a native word
    glued before the number kept), so the renderer adds neither again: `two days-ல` was said `இரண்டு நாட்கள் லல`."""
    from frontend.renderer.render import render_tagging
    from frontend.renderer.spans import from_labels

    def said(text, labels, table):
        _tagged, recs = render_tagging(from_labels(text.split(), labels.split(), "ta-en"), reader=Escalator(ListProposer(table)))
        return [r["text"] for r in recs if r.get("link") == "llm"]

    assert said("இன்னும் two days-ல update வரும்", "TA B-MEASURE.ta I-MEASURE.ta EN TA",
                {"two days": [("இரண்டு நாட்கள்", 0.0)]}) == ["இரண்டு நாட்கள் ல"]
    # this range is now read by the renderer itself (the `parts` link for a joiner that is not a range word) before the
    # fallback: the point of the test, the glued word said once, holds whichever link reads it
    _tagged, recs = render_tagging(from_labels(["லாபம்", "ரூ.1,250", "கோடியிலிருந்து", "8%", "கூடியது"], ["TA", "B-RANGE.ta", "I-RANGE.ta", "I-RANGE.ta", "TA"], "ta-en"),
                                  reader=Escalator(ListProposer({"ரூ.1,250 கோடியிலிருந்து 8%": [("ரூ ஆயிரத்து இருநூற்று ஐம்பது கோடியிலிருந்து எட்டு சதவீதம்", 0.0)]})))
    assert [r["text"] for r in recs if r.get("leaf") == "RANGE"] == ["ரூ ஆயிரத்து இருநூற்று ஐம்பது கோடியிலிருந்து எட்டு சதவீதம்"]


def test_unsure_trim_and_unresolved_short_escalate_with_safe_fallback():
    from frontend.common.sanitize import sanitize
    from frontend.planner.plan import repair_shapes
    from frontend.renderer.render import render_tagging
    from frontend.renderer.spans import from_labels

    # 1. Unsure ASCII trim ("5th of last month" tagged DATETIME.hi) escalates to E4B instead of emitting mixed Hindi+English
    esc = Escalator(ListProposer({"5th of last month": [("fifth of last month", 0.0)]}))
    tagged, recs = render_tagging(
        from_labels(["5th", "of", "last", "month"], ["B-DATETIME.hi"] + ["I-DATETIME.hi"] * 3, "hi-en"),
        reader=esc,
    )
    assert esc.stats["sent"] == 1 and recs[0]["link"] == "llm" and "fifth of last month" in tagged

    # If the reader abstains (returns empty), deferred trim still runs cleanly on pass 2 instead of baseline
    empty_esc = Escalator(ListProposer({"5th of last month": []}))
    tagged_fb, recs_fb = render_tagging(
        from_labels(["5th", "of", "last", "month"], ["B-DATETIME.hi"] + ["I-DATETIME.hi"] * 3, "hi-en"),
        reader=empty_esc,
    )
    assert empty_esc.stats["sent"] == 1 and recs_fb[0]["link"] == "trim"

    # Single native-script trailing postposition ("15/09 தேதியில") stays fast deterministic trim (0 LLM calls)
    native_esc = Escalator(ListProposer({}))
    _, recs_nat = render_tagging(
        from_labels(["15/09", "தேதியில"], ["B-DATETIME.ta", "I-DATETIME.ta"], "ta-en"),
        reader=native_esc,
    )
    assert native_esc.stats["sent"] == 0 and recs_nat[0]["link"] == "trim"

    # 2. Unresolved SHORT ("No.", "Exp.") escalates with reason="abbr", whereas [A-Z]{2,6} ("AY") stays deterministic
    short_esc = Escalator(ListProposer({"No.": [("number", 0.0)]}))
    _, recs_sh = render_tagging(from_labels(["CIF", "No.", "IV"], ["B-LETTERS.en", "B-SHORT.en", "B-CARDINAL.en"], "hi-en"), reader=short_esc)
    assert short_esc.stats["sent"] == 1 and [r["text"] for r in recs_sh if r["leaf"] == "SHORT"] == ["number"]

    ay_esc = Escalator(ListProposer({}))
    _, recs_ay = render_tagging(from_labels(["AY", "2025"], ["B-SHORT.en", "B-DATETIME.en"], "hi-en"), reader=ay_esc)
    assert ay_esc.stats["sent"] == 0 and recs_ay[0]["text"] == "A Y"

    # 3. Broken non-code ID ("13 Pro+") escalates instead of leaving raw digits in baseline
    code_esc = Escalator(ListProposer({"13 Pro+": [("thirteen pro plus", 0.0)]}))
    _, recs_id = render_tagging(from_labels(["13", "Pro+", "hai"], ["B-ID.en", "I-ID.en", "HI"], "hi-en"), reader=code_esc)
    assert code_esc.stats["sent"] == 1 and recs_id[0]["text"] == "thirteen pro plus"

    # 4. Glued letter+currency+digit split & split vehicle registration ID bridge
    assert sanitize("minimum wage$17 per hour") == "minimum wage $17 per hour"
    repaired, _ = repair_shapes(["DL", "3C", "AB", "4567"], ["B-ID.en", "I-ID.en", "HI", "B-ID.en"], "hi-en")
    assert repaired == ["B-ID.en", "I-ID.en", "I-ID.en", "I-ID.en"]
