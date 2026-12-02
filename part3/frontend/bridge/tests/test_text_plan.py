"""CPU tests of the bridge's text side: marks, groups, glue, cuts, sentences. No model."""
import itertools

import pytest

from frontend.bridge import plan as P
from frontend.bridge import text as T
from frontend.bridge.arrangement import ARRANGEMENTS

HI = "आपका appointment कल सुबह confirm हो गया है, कृपया थोड़ा पहले आइए। धन्यवाद!"
TRACE = {"tagged": "<hi>आपका</hi> <en>OTP</en><hi>क्के</hi> <hi>है</hi> <en>K L K,</en> <hi>नौ</hi> <hi>शून्य।</hi>",
             "rendered": [{"leaf": "ID", "text": "K L K"}, {"leaf": "MONEY", "text": "नौ शून्य"}]}


def test_marks_from_punctuation():
    r = T.from_text(HI)
    marks = [b.mark for b in r.boundaries()]
    assert marks.count("minor") == 1 and marks.count("major") == 1
    assert T.strength("),") == "minor" and T.strength(")") == "none" and T.strength("?") == "major" and T.strength("।") == "major"


def test_text_roundtrip_changes_no_word():
    r = T.from_text(HI)
    assert r.text() == HI
    assert T.letters(r.text()) == T.letters(HI)


def test_render_trace_gives_glue_and_groups():
    r = T.from_render(TRACE)
    assert r.source == "render" and r.unlocated == 0
    assert r.text(joined=True) == "आपका OTPक्के है K L K, नौ शून्य।"      # the ending is written onto its stem
    assert r.text(joined=False) == "आपका OTP क्के है K L K, नौ शून्य।"
    kinds = {t.core: r.group_kinds[t.group] for t in r.tokens if t.group is not None}
    assert kinds["K"] == "code" and kinds["नौ"] == "fact"


def test_unlocated_record_is_counted_not_fatal():
    r = T.from_render({"tagged": "", "rendered": [{"leaf": "MONEY", "text": "not in the text"}]}, "एक दो।")
    assert r.unlocated == 1 and all(t.group is None for t in r.tokens)


def test_voice_guard_text_keeps_groups_when_words_match():
    r = T.from_render(TRACE, "आपका OTP क्के है K L K, नौ शून्य।")
    assert r.unlocated == 0 and any(t.group is not None for t in r.tokens)
    assert T.from_render(TRACE, "OTP क्के है").text() == "OTP क्के है"       # other words than the tagged text: no glue is trusted


def test_cuts_never_inside_a_protected_group():
    # a comma inside a code's reading: K L, K
    trace = {"tagged": "<hi>कोड</hi> <en>K L,</en> <en>K Z</en> <hi>है</hi> <hi>ठीक</hi> <hi>बात,</hi> <hi>सुनो</hi> <hi>अब</hi>",
                 "rendered": [{"leaf": "ID", "text": "K L, K Z"}]}
    r = T.from_render(trace)
    ph = P.phrases(r, "hi")
    words = r.words()
    group_words = {n for n, ti in enumerate(words) if r.tokens[ti].group is not None}
    for p in ph[:-1]:
        assert p.words[1] not in group_words or p.words[1] + 1 not in group_words
    assert len(ph) == 2 and ph[0].end_mark == "minor"


def test_min_words_guard_drops_one_word_islands():
    r = T.from_text("हाँ, ठीक है, मैं कल आऊँगा, ठीक।")
    ph = P.phrases(r, "hi")
    assert all(p.words[1] - p.words[0] + 1 >= 2 for p in ph if p.end_mark != "major")
    assert next(p.words[0] for p in ph) == 0


def test_every_word_in_exactly_one_phrase_in_order():
    r = T.from_text(HI)
    for name, arr in ARRANGEMENTS.items():
        ph = P.phrases(r, arr.lang, floor_rate=arr.floor_rate, code_floor=arr.code_floor)
        spoken = " ".join(p.text for p in ph)
        assert T.letters(spoken) == T.letters(HI), name
        assert next(p.words for p in ph)[0] == 0 and ph[-1].words[1] == len(r.words()) - 1
        assert all(a.words[1] + 1 == b.words[0] for a, b in itertools.pairwise(ph))


def test_pauses_by_mark_and_sentences():
    ph = P.phrases(T.from_text(HI), "hi")
    assert [(p.end_mark, p.pause_after_s) for p in ph] == [("minor", 0.3), ("major", 0.5), ("end", 0.0)]
    assert P.sentences(ph) == [[0, 1], [2]]


def test_hindi_floor_and_code_floor_flags():
    r = T.from_render(TRACE)
    ph = P.phrases(r, "hi", floor_rate=5.93, code_floor=True)
    assert all(p.min_seconds and p.min_seconds > P.EDGE_S for p in ph)
    assert any(p.served_floor for p in ph) and not any(p.served_floor for p in P.phrases(r, "hi", floor_rate=5.93))


def test_as_reply_accepts_string_reply_and_trace():
    assert T.as_reply("एक दो।").text() == "एक दो।"
    r = T.as_reply(TRACE)
    assert T.as_reply(r) is r and r.source == "render"
    with pytest.raises(TypeError):
        T.as_reply(3)
