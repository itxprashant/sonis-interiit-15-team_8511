"""card.py on synthetic audio: harmonic tones as words with known F0 glides and known silences."""
import numpy as np

from eval.experiments.prosody_goal import card

SR = 16000


def synth(durations, gaps, st_of_t=None, lead=0.2, trail=0.2):
    """Words as harmonic tones. ``durations[i]``: seconds of word i, ``gaps[i]``: silence after word i (len = words - 1).
    F0 follows ``st_of_t(voiced seconds so far)`` semitones above 100 Hz. -> wave, [(start, end)]."""
    st_of_t = st_of_t or (lambda t: 7.0 + 0 * t)
    parts, times, t, voiced = [np.zeros(int(lead * SR))], [], lead, 0.0
    for i, d in enumerate(durations):
        n = int(d * SR)
        tt = voiced + np.arange(n) / SR
        f0 = 100 * 2 ** (st_of_t(tt) / 12)
        phase = 2 * np.pi * np.cumsum(f0) / SR
        env = np.minimum(1, np.minimum(np.arange(n), n - 1 - np.arange(n)) / (0.01 * SR))
        parts.append(0.3 * env * sum(np.sin(k * phase) / k for k in range(1, 6)) / 2)
        times.append((t, t + d))
        t += d
        voiced += d
        if i < len(gaps):
            parts.append(np.zeros(int(gaps[i] * SR)))
            t += gaps[i]
    parts.append(np.zeros(int(trail * SR)))
    return np.concatenate(parts), times


def words_of(times, langs=None, syl=2, **extra):
    langs = langs or ["en"] * len(times)
    return [dict(start=a, end=b, lang=l, mark="none", syllables=syl, **extra) for (a, b), l in zip(times, langs)]


def test_pitch_span_recovered():
    wave, times = synth([0.4] * 5, [0.03] * 4, lambda t: 12.0 * t / 2.0)       # 12 st over 2 s of voiced time
    row = card.clip_features(wave, SR, words_of(times))
    assert abs(row["pitch_span_st"] - 0.9 * 12.0) < 0.5
    assert row["n_phrases"] == 1


def test_phrases_split_at_marks_and_cuts():
    wave, times = synth([0.4] * 6, [0.03] * 5)
    w = words_of(times)
    w[1]["mark"] = "minor"
    w[3]["cut"] = True
    assert card._phrases(w) == [(0, 1), (2, 3), (4, 5)]
    assert card.clip_features(wave, SR, w)["n_phrases"] == 3


def test_switch_pause_counted_at_a_300ms_gap():
    wave, times = synth([0.3] * 6, [0.02, 0.02, 0.30, 0.02, 0.02])
    langs = ["ta", "ta", "ta", "en", "en", "en"]
    row = card.clip_features(wave, SR, words_of(times, langs))
    assert (row["n_switch"], row["n_switch_pause"]) == (1, 1)
    assert (row["n_plain"], row["n_plain_pause"]) == (4, 0)
    row = card.clip_features(wave, SR, words_of(times, langs, sure=False))       # nothing admitted, nothing counted
    assert row["n_switch"] == row["n_plain"] == 0
    w = words_of(times, langs)
    w[2]["cut"] = True                                                              # planned: not an unplanned switch pause
    assert card.clip_features(wave, SR, w)["n_switch"] == 0


def test_rushed_index():
    wave, times = synth([0.3] * 9, [0.05] * 8)
    assert abs(card.clip_features(wave, SR, words_of(times))["rushed_index"] - 1) < 0.1
    wave, times = synth([0.12] * 3 + [0.3] * 6, [0.05] * 8)
    assert card.clip_features(wave, SR, words_of(times))["rushed_index"] > 1.5


def test_pauses_removed_from_rate():
    wave, times = synth([0.3] * 9, [0.05, 0.05, 0.5, 0.05, 0.05, 0.5, 0.05, 0.05])
    assert abs(card.clip_features(wave, SR, words_of(times))["rushed_index"] - 1) < 0.15


def test_set_excess_deterministic_and_counts():
    rows = [{"case": f"c{k}", "n_switch": 3, "n_switch_pause": k % 4, "n_plain": 4, "n_plain_pause": k % 2} for k in range(30)]
    rows.append({"case": "few", "n_switch": 1, "n_switch_pause": 1, "n_plain": 3, "n_plain_pause": 0})
    a, b = card.set_excess(rows, "t"), card.set_excess(rows, "t")
    assert a == b and a["n"] == 30 and a["replies"] == 31 and a["replies_with_2_switches"] == 30
    assert a["lo"] <= a["mean"] <= a["hi"]


def _native(i, pause_at_switch):
    gap, times, t = (0.3 if pause_at_switch else 0.02), [], 0.2
    for k in range(6):
        times.append([t, t + 0.3])
        t += 0.3 + (gap if k in (0, 2, 4) else 0.02)
    sil = [[0.0, 0.2]] + [[times[k][1], times[k + 1][0]] for k in range(5)] + [[t - 0.02, t + 0.2]]
    return {"id": f"u{i}", "speaker": "s", "language": "ta", "words": list("abcdef"), "marks": ["none"] * 6, "syllables": [2] * 6, "times": times,
                "confidence": [1.0] * 6, "lang": ["ta", "en", "en", "ta", "ta", "en"], "silences": sil, "seconds": t + 0.2}


def test_reference_and_z():
    rows = [card.native_row(_native(i, i % 2 == 0)) for i in range(20)]
    ref = card.build_reference(rows, "ta")
    ex = ref["features"]["switch_excess"]
    assert ex["n"] == 20 and abs(ex["mean"] - 0.5) < 1e-9
    sd = ref["features"]["switch_diff"]["sd"]
    assert abs(card.z_set({"n": 5, "mean": 0.5 + sd}, ref) - 1.0) < 1e-9
    assert ref["features"]["pitch_span_st"]["n"] == 0                      # no waveform: audio features absent, not zero
    z = card.z_row(rows[0], ref)
    assert set(z) >= {"rate_all", "rushed_index"}
