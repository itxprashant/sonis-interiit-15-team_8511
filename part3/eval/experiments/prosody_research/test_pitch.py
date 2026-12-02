"""The numpy pitch tracker on tones, and the phrase-end comparison on made-up rows."""
import numpy as np
import pytest

from eval.experiments.prosody_research import pitch as P

RATE = 24000


def tone(hz, seconds, level=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * (np.sin(2 * np.pi * hz * t) + 0.4 * np.sin(4 * np.pi * hz * t) + 0.2 * np.sin(6 * np.pi * hz * t))).astype(np.float32)


@pytest.mark.parametrize("hz", [90.0, 140.0, 220.0, 310.0])
def test_a_harmonic_tone_is_tracked_within_a_twentieth_of_a_semitone(hz):
    f0 = P.track(tone(hz, 0.6), RATE)
    voiced = f0[np.isfinite(f0)]
    assert voiced.size > 40 and abs(12 * np.log2(np.median(voiced) / hz)) < 0.05


def test_silence_and_noise_are_unvoiced_and_a_step_in_pitch_is_seen():
    rng = np.random.default_rng(4)
    assert not np.isfinite(P.track(np.zeros(RATE // 2, dtype=np.float32), RATE)).any()
    assert np.isfinite(P.track((0.1 * rng.standard_normal(RATE)).astype(np.float32), RATE)).mean() < 0.1
    wave = np.concatenate([tone(200.0, 0.5), np.zeros(int(0.1 * RATE), dtype=np.float32), tone(160.0, 0.5)])
    st = P.semitones(P.track(wave, RATE))
    first, second = P.level(st, 0.1, 0.4), P.level(st, 0.7, 1.0)
    assert first - second == pytest.approx(12 * np.log2(200 / 160), abs=0.1)
    assert P.level(st, 0.50, 0.58) is None                               # too few voiced frames to say


def test_loudness_is_the_level_of_the_loud_frames_and_a_step_is_seen():
    wave = np.concatenate([tone(200.0, 0.5, level=0.3), np.zeros(int(0.2 * RATE), dtype=np.float32), tone(200.0, 0.5, level=0.15)])
    first, second = P.loudness(wave, RATE, 0.0, 0.5), P.loudness(wave, RATE, 0.7, 1.2)
    assert second - first == pytest.approx(-6.02, abs=0.2)
    padded = np.concatenate([tone(200.0, 0.3), np.zeros(int(0.2 * RATE), dtype=np.float32)])       # silence in the window is not counted
    assert P.loudness(padded, RATE, 0.0, 0.5) == pytest.approx(P.loudness(wave, RATE, 0.0, 0.3), abs=0.3)
    assert P.loudness(wave, RATE, 0.0, 0.05) is None


def test_the_comparison_pairs_the_same_mark_of_the_same_reply_and_repeat():
    found = []
    for case, shift in (("r1", -2.0), ("r2", -1.0), ("r3", -3.0)):
        for rep in range(2):
            found.append({"case": case, "arm": "A", "rep": rep, "boundary": 3, "before": 0.5, "reset": 1.0, "reply_end": -4.0})
            found.append({"case": case, "arm": "Pj", "rep": rep, "boundary": 3, "before": 0.5 + shift, "reset": 1.0 - shift, "reply_end": -4.0})
    found.append({"case": "r4", "arm": "A", "rep": 0, "boundary": 1, "before": 0.0, "reset": None, "reply_end": -3.0})      # no partner: left out
    got = P.compare(found, "A", "Pj")
    assert got["before"]["n"] == 3 and got["before"]["mean"] == pytest.approx(-2.0) and got["before"]["marks"] == 6
    assert got["reset"]["mean"] == pytest.approx(2.0)
    assert "| Pj | 6 |" in P.table(found, ["A", "Pj"])
