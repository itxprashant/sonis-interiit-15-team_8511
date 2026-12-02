"""CPU tests: the arrangement choice, the length rule, the tightened prompt and the voice's own pause."""
import numpy as np
import pytest

from frontend.bridge import audio as A
from frontend.bridge import prompt as PR
from frontend.bridge.arrangement import ARRANGEMENTS, BY_LANGUAGE, THRESHOLD, choose

RATE = 24000


def test_choose_threshold_and_table():
    assert THRESHOLD == 0.070
    assert choose(0.063, "hi") == "S4X42p" and choose(0.063, "ta") == "Pj"
    assert choose(0.0699, "hi") == "S4X42p" and choose(0.070, "hi") == "StW331pkc"
    assert choose(0.081, "ta") == "HtW331" and choose(0.120, "hi") == "StW331pkc"
    assert all(ARRANGEMENTS[n].lang == lang for lang, d in BY_LANGUAGE.items() for n in d.values())
    with pytest.raises(ValueError):
        choose(0.06, "en")


def test_arrangements_say_what_the_study_found():
    a = ARRANGEMENTS
    assert a["S4X42p"].split == (4.0, 2.0) and a["S4X42p"].first_cap_s == 5.0 and a["S4X42p"].hold == "short" and not a["S4X42p"].tight
    assert a["Pj"].kind == "phrases" and a["Pj"].hold is None
    assert a["StW331pkc"].tight and a["StW331pkc"].carry and a["StW331pkc"].code_floor and a["StW331pkc"].split == (3.0, 3.0, 1.0)
    assert a["HtW331"].kind == "hold" and a["HtW331"].tight and not a["HtW331"].code_floor


def test_length_rule_weights():
    assert PR.text_weight("ab") == 2.0 and PR.text_weight("a b") == 2.2
    assert PR.text_weight("क") == 1.8 and PR.text_weight("कि") == 1.8        # a vowel sign weighs nothing
    assert PR.text_weight("क्") == 1.8                                       # nor the virama
    assert PR.text_weight("a,") == 1.5
    assert PR.seconds_per_weight("a" * 100, 250, 25.0) == pytest.approx(0.1)


def speech(seconds, rate=RATE, hz=220.0):
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def clip(pauses):
    parts = [np.zeros(int(0.2 * RATE), np.float32)]
    for p in pauses:
        parts += [speech(0.4), np.zeros(int(p * RATE), np.float32)]
    parts += [speech(0.4), np.zeros(int(0.2 * RATE), np.float32)]
    return np.concatenate(parts)


def test_tighten_keeps_speech_and_shortens_pauses():
    w = clip([0.6, 0.08, 0.5])
    t, cuts = PR.tighten(w, RATE)
    assert len(cuts) == 2                                                     # the 0.08 s pause is under the cap: kept
    assert (len(w) - len(t)) / RATE == pytest.approx(0.5 + 0.4, abs=0.03)      # (0.6 - 0.1) + (0.5 - 0.1)
    inner = [e - s for s, e in A.silences(t, RATE) if s > 0 and e < len(t) / RATE - 1e-6]
    assert max(inner) < 0.2 and len(inner) == 3
    loud = lambda x: np.sum(np.abs(x) > 0.2)
    assert loud(t) >= 0.97 * loud(w)                                          # speech is neither dropped nor reordered
    assert PR.tighten(speech(1.0), RATE)[1] == []                             # no pause, nothing cut


def test_tighten_leaves_edge_silence():
    w = clip([0.6])
    t, _ = PR.tighten(w, RATE)
    s0, e0 = A.speech_span(w, RATE)
    s1, e1 = A.speech_span(t, RATE)
    assert s1 == pytest.approx(s0, abs=0.01) and (len(t) / RATE - e1) == pytest.approx(len(w) / RATE - e0, abs=0.01)


def test_own_pause_takes_the_longest_inner_silence():
    hop = 960
    w = clip([0.6])
    n = len(w) // hop
    tokens = np.arange(8 * n).reshape(8, n)
    found = PR.own_pause([("a", tokens, w, RATE)], hop)
    assert found["inside"] and found["trimmed"]
    a, b = found["frames"]
    assert 0.4 <= (b - a) * hop / RATE <= 0.6
    assert found["columns"].shape == (8, b - a)


def test_own_pause_with_no_silence_raises():
    with pytest.raises(ValueError):
        PR.own_pause([("a", np.zeros((8, 50), int), speech(1.0), RATE)], 960)


def test_seed_is_deterministic():
    assert PR.seed_for("a", "b") == PR.seed_for("a", "b") != PR.seed_for("a", "c")
    assert PR.calibration_texts("hi") and PR.calibration_texts("ta")


def test_join_segments_places_the_planned_pause():
    parts = [clip([]), clip([])]
    w = A.join_segments(parts, RATE, [0.5])
    inner = [e - s for s, e in A.silences(w, RATE) if s > 0.5 and e < len(w) / RATE - 0.5]
    assert any(abs(x - 0.5) < 0.05 for x in inner)
