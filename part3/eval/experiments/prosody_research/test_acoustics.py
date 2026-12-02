"""Silences, CTC alignment and boundary gaps on signals whose answer is known."""
import numpy as np
import pytest

from eval.experiments.prosody_research import acoustics as A

RATE = 24000


def tone(seconds, level=0.3, hz=180.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def quiet(seconds, level=1e-4, seed=4):
    return (level * np.random.default_rng(seed).standard_normal(int(seconds * RATE))).astype(np.float32)


def test_silences_are_found_to_within_a_frame():
    wave = np.concatenate([quiet(0.2), tone(0.5), quiet(0.3), tone(0.4), quiet(0.05), tone(0.3), quiet(0.1)])
    found = A.silences(wave, RATE)
    assert len(found) == 4
    for (s, e), (ws, we) in zip(found, [(0.0, 0.2), (0.7, 1.0), (1.4, 1.45), (1.75, 1.85)]):
        assert abs(s - ws) < 0.02 and abs(e - we) < 0.02
    assert A.speech_span(wave, RATE) == pytest.approx((0.2, 1.75), abs=0.02)


def test_a_stretch_25_db_below_speech_is_not_silence_but_45_db_is():
    wave = np.concatenate([tone(0.5), tone(0.3, level=0.3 * 10 ** (-25 / 20)), tone(0.5), tone(0.3, level=0.3 * 10 ** (-45 / 20)), tone(0.5)])
    found = A.silences(wave, RATE)
    assert len(found) == 1 and abs(found[0][0] - 1.3) < 0.02 and abs(found[0][1] - 1.6) < 0.02


def emissions(sequence, frames_of, total, n_symbols=6, peak=0.9):
    """log-probabilities for symbols 0..n-1 (+ blank as the last column) with ``sequence[k]`` peaked at ``frames_of[k]``."""
    p = np.full((total, n_symbols + 1), (1 - peak) / n_symbols)
    p[:, n_symbols] = peak
    for sym, frames in zip(sequence, frames_of):
        for t in frames:
            p[t] = (1 - peak) / n_symbols
            p[t, sym] = peak
    return np.log(p)


def align(sequence, frames_of, total):
    lp = emissions(sequence, frames_of, total)
    return A.forced_align(lp[:, sequence], lp[:, -1], list(sequence))


def test_forced_alignment_recovers_the_frames_of_every_symbol():
    spans, score = align([0, 1, 2, 3], [[3, 4], [10], [11, 12], [30]], 40)
    assert spans == [(3, 4), (10, 10), (11, 12), (30, 30)]
    assert score > np.log(0.8)


def test_a_repeated_symbol_needs_a_blank_between_its_two_copies():
    spans, _ = align([2, 2, 5], [[5, 6], [9, 10], [20]], 25)
    assert spans == [(5, 6), (9, 10), (20, 20)]
    lp = emissions([2], [[5, 6, 7, 8]], 12)                         # one long run cannot be two copies without a blank frame
    spans, _ = A.forced_align(lp[:, [2, 2]], lp[:, -1], [2, 2])
    assert spans[0][1] < spans[1][0] - 1


def test_alignment_refuses_more_symbols_than_frames():
    with pytest.raises(ValueError):
        A.forced_align(np.zeros((2, 3)), np.zeros(2), [0, 1, 2])


def test_word_times_use_the_first_and_last_symbol_frame_and_skip_separators():
    times = A.word_times([(3, 4), (10, 10), (15, 15), (20, 22)], [0, 0, -1, 1], 0.02)
    assert times == [pytest.approx((0.06, 0.22)), pytest.approx((0.40, 0.46))]


def test_boundary_gap_is_the_silent_time_between_two_words():
    words = [(0.10, 0.50), (0.80, 1.20), (1.22, 1.60), (2.30, 2.60)]
    sil = [(0.0, 0.08), (0.52, 0.78), (1.30, 1.36), (1.62, 1.80), (1.90, 2.28)]       # the last pause has a breath inside it
    assert A.boundary_gaps(words, sil) == pytest.approx([0.26, 0.0, 0.56])
    assert A.boundary_gaps(words, sil, mode="longest") == pytest.approx([0.26, 0.0, 0.38])
    assert A.boundary_gaps(words, sil, mode="span") == pytest.approx([0.26, 0.0, 0.66])
    assert A.boundary_gaps(words, sil, window="centres", mode="longest") == pytest.approx([0.26, 0.06, 0.38])
    assert A.unassigned_silences(words, sil) == [(1.30, 1.36)]        # a closure inside the third word


def test_join_segments_puts_the_planned_silence_between_speech_and_speech():
    a = np.concatenate([quiet(0.25), tone(0.6), quiet(0.4)])
    b = np.concatenate([quiet(0.3), tone(0.5), quiet(0.2)])
    joined = A.join_segments([a, b], RATE, [0.35])
    found = A.silences(joined, RATE)
    assert len(found) == 3
    assert found[1][1] - found[1][0] == pytest.approx(0.35, abs=0.03)
    assert found[0][1] == pytest.approx(0.1, abs=0.03)
    assert len(joined) / RATE == pytest.approx(0.1 + 0.6 + 0.35 + 0.5 + 0.1, abs=0.05)
    with pytest.raises(ValueError):
        A.join_segments([a, b], RATE, [])


def test_a_later_phrase_loses_its_quiet_opening_sound_and_the_first_phrase_keeps_it():
    breath = lambda seconds: tone(seconds, level=0.3 * 10 ** (-28 / 20), hz=900.0)       # 28 dB under the speech
    first = np.concatenate([quiet(0.1), breath(0.2), quiet(0.15), tone(0.6), quiet(0.2)])
    later = np.concatenate([quiet(0.1), breath(0.2), quiet(0.15), tone(0.5), quiet(0.2)])
    assert A.loud_onset(later, RATE) == pytest.approx(0.45, abs=0.02)
    joined = A.join_segments([first, later], RATE, [0.3])
    inner = [s for s in A.silences(joined, RATE) if s[0] > 0.05 and s[1] < len(joined) / RATE - 0.05]
    # the first phrase still opens with its breath and the silence after it; the join holds only the planned pause
    assert len(inner) == 2
    assert inner[0][1] - inner[0][0] == pytest.approx(0.15, abs=0.03)
    assert inner[1][1] - inner[1][0] == pytest.approx(0.3 + 0.06, abs=0.04)             # the pause plus the kept onset margin
    assert len(joined) / RATE == pytest.approx(0.1 + 0.2 + 0.15 + 0.6 + 0.3 + 0.06 + 0.5 + 0.1, abs=0.06)
    kept = A.join_segments([first, later], RATE, [0.3], onset_db=60.0)                   # no trimming: the breath comes back
    assert len(kept) > len(joined) + int(0.25 * RATE)


def test_tightening_cuts_the_long_silences_inside_a_clip_and_nothing_else():
    wave = np.concatenate([quiet(0.3), tone(0.5), quiet(0.6), tone(0.5, hz=220.0), quiet(0.08), tone(0.3, hz=260.0), quiet(0.25)])
    tight, cuts = A.tighten(wave, RATE)
    assert len(cuts) == 1 and abs(cuts[0][0] - 0.8) < 0.02 and abs(cuts[0][1] - 1.4) < 0.02
    removed = (wave.size - tight.size) / RATE
    assert removed == pytest.approx(0.5, abs=0.02)                          # 0.6 s of silence keeps 0.1 s
    found = A.silences(tight, RATE)
    total = tight.size / RATE
    inner = [e - s for s, e in found if s > 0.0 and e < total - 1e-9]
    assert len(inner) == 2 and max(inner) <= A.TIGHT_CAP_S + 0.03           # the cut pause and the short one, which stays
    assert found[0][1] == pytest.approx(0.3, abs=0.02) and total - found[-1][0] == pytest.approx(0.25, abs=0.02)      # both ends stay
    assert np.array_equal(tight[:int(0.8 * RATE)], wave[:int(0.8 * RATE)])  # speech before the cut, sample for sample
    assert np.array_equal(tight[int(1.4 * RATE) - (wave.size - tight.size):], wave[int(1.4 * RATE):])                 # and after it
    again, _more = A.tighten(tight, RATE)
    assert (tight.size - again.size) / RATE < 0.02                          # nothing left to take


def test_a_clip_with_no_long_inner_silence_is_returned_as_it_is():
    wave = np.concatenate([quiet(0.4), tone(0.5), quiet(0.09), tone(0.5), quiet(0.4)])
    tight, cuts = A.tighten(wave, RATE)
    assert not cuts and np.array_equal(tight, wave)


def test_pause_stats_count_only_the_pauses_inside_a_clip():
    wave = np.concatenate([quiet(0.3), tone(0.5), quiet(0.4), tone(0.5), quiet(0.08), tone(0.3), quiet(0.2), tone(0.3), quiet(0.5)])
    got = A.pause_stats(wave, RATE)
    assert got["pauses"] == 2 and got["pause_seconds"] == pytest.approx(0.6, abs=0.04) and got["longest_pause"] == pytest.approx(0.4, abs=0.02)
    assert A.pause_stats(A.tighten(wave, RATE)[0], RATE)["pauses"] == 0

