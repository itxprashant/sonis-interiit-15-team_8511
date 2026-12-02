"""Bench operators on synthetic audio: harmonic tones as words, a -50 dB noise floor as room tone."""
import numpy as np
import pytest

from eval.experiments.prosody_goal import bench_ops as B
from eval.experiments.prosody_research.acoustics import silences

SR = 24000
FLOOR_RMS = 10 ** (-50 / 20)


def tone_word(dur, f0=150.0, f1=None, rms=0.25):
    t = np.arange(int(dur * SR)) / SR
    f = np.linspace(f0, f1 if f1 is not None else f0, t.size)
    ph = 2 * np.pi * np.cumsum(f) / SR
    x = sum(np.sin(k * ph) / k for k in range(1, 6))
    x *= np.minimum(1, np.minimum(t, dur - t) / 0.01)
    return x * rms / np.sqrt(np.mean(x ** 2))


def clip(gaps, word_s=0.3, seed=0):
    """8 words separated by ``gaps`` (7 values) -> wave, word_times."""
    rng = np.random.default_rng(seed)
    noise = lambda d: rng.standard_normal(int(d * SR)) * FLOOR_RMS
    parts, words, t = [noise(0.4)], [], 0.4
    langs = ["hi", "hi", "hi", "en", "en", "hi", "hi", "hi"]
    marks = ["none", "none", ",", "none", "none", "none", "none", "none"]
    groups = [None, None, None, None, None, None, "g1", "g1"]
    for k in range(8):
        parts.append(tone_word(word_s, 130 + 10 * k))
        words.append({"word": f"w{k}", "start": t, "end": t + word_s, "lang": langs[k], "mark_after": marks[k], "group": groups[k]})
        t += word_s
        if k < 7:
            parts.append(noise(gaps[k]))
            t += gaps[k]
    parts.append(noise(0.4))
    return np.concatenate(parts).astype(np.float32), words


GAPS = [0.10, 0.10, 0.40, 0.10, 0.10, 0.10, 0.10]


def f0_span_st(x):
    import librosa
    f0, voiced, _ = librosa.pyin(x.astype(np.float32), fmin=70, fmax=400, sr=SR, frame_length=2048)
    f = f0[voiced & ~np.isnan(f0)]
    return float(12 * np.log2(np.percentile(f, 95) / np.percentile(f, 5)))


def test_room_tone_level_and_never_zero():
    wav, words = clip(GAPS)
    tone = B.room_tone(wav, SR, words)
    seg = tone(SR)
    assert abs(20 * np.log10(np.sqrt(np.mean(seg ** 2))) - (-50)) < 1.0
    assert np.abs(seg).min() >= 0 and np.count_nonzero(seg) == seg.size
    assert tone(10, 5).tolist() == tone(10, 5).tolist()


def test_room_tone_refuses_digital_zeros():
    wav, words = clip(GAPS)
    z = wav.copy()
    z[wav.size - int(0.4 * SR):] = 0
    z[:int(0.4 * SR)] = 0
    zero_words = [dict(w, start=w["start"], end=w["end"]) for w in words]
    with pytest.raises(ValueError):
        B.room_tone(z * 0, SR, zero_words)


@pytest.mark.parametrize("ms", [150, 300, 600])
def test_insert_pause_length_and_floor(ms):
    wav, words = clip(GAPS)
    tone = B.room_tone(wav, SR, words)
    at = (words[3]["end"] + words[4]["start"]) / 2
    out, rec = B.insert_pause(wav, SR, at, ms, tone)
    assert abs((out.size - wav.size) / SR - ms / 1000) < 0.005
    a, b = rec["fill_start"], rec["fill_end"]
    mid = out[a + int(0.02 * SR):b - int(0.02 * SR)]
    assert np.count_nonzero(mid) == mid.size
    assert abs(20 * np.log10(np.sqrt(np.mean(mid ** 2))) - (-50)) < 1.5
    assert np.array_equal(out[:a - rec["xfade_samples"]], wav[:a - rec["xfade_samples"]])
    assert rec["out_samples"] == out.size


def test_insert_pause_dose0_twin_same_length():
    wav, words = clip(GAPS)
    tone = B.room_tone(wav, SR, words)
    at = (words[3]["end"] + words[4]["start"]) / 2
    out, rec = B.insert_pause(wav, SR, at, 0, tone)
    assert abs(out.size - wav.size) / SR < 0.001
    assert rec["inserted_samples"] == 0
    assert np.abs(out[:rec["at_sample"] - 300] - wav[:rec["at_sample"] - 300]).max() == 0


@pytest.mark.parametrize("res", [100, 50, 30])
def test_cut_pause_residual(res):
    wav, words = clip(GAPS)
    gs, ge = words[2]["end"], words[3]["start"]
    out, rec = B.cut_pause(wav, SR, gs, ge, res)
    assert abs(rec["residual_seconds"] - res / 1000) < 0.005
    assert abs((wav.size - out.size) / SR - (ge - gs - res / 1000)) < 0.005
    # the silence around the cut is now about the residual long
    sil = [(s, e) for s, e in silences(out, SR, min_s=0.02) if s < words[2]["end"] + 0.05 and e > words[2]["end"] - 0.02]
    assert sil and abs((sil[0][1] - sil[0][0]) - res / 1000) < 0.03


def test_cut_pause_ineligible_and_twin():
    wav, words = clip(GAPS)
    with pytest.raises(ValueError):
        B.cut_pause(wav, SR, words[0]["end"], words[1]["start"], 30)
    gs, ge = words[2]["end"], words[3]["start"]
    out, _rec = B.cut_pause(wav, SR, gs, ge, (ge - gs) * 1000)
    assert abs(out.size - wav.size) / SR < 0.001


def test_wsola_zero_percent_is_identity_and_20_percent_shortens():
    w = tone_word(1.5, 120, 180)
    same = B.wsola(w, SR, 1.0)
    assert same.size == w.size
    snr = 10 * np.log10(np.sum(w ** 2) / max(np.sum((w - same) ** 2), 1e-20))
    assert snr > 30
    fast = B.wsola(w, SR, 1 / 0.8)
    assert abs(fast.size / w.size - 0.8) < 0.01
    assert abs(np.sqrt(np.mean(fast ** 2)) - np.sqrt(np.mean(w ** 2))) / np.sqrt(np.mean(w ** 2)) < 0.1


def test_rush_start_only_first_third():
    wav, words = clip(GAPS)
    out, rec = B.rush_start(wav, SR, words, 20)
    cut = rec["span_end_sample"]
    assert rec["words_in_span"] == 3
    assert abs(rec["span_out_samples"] / cut - 0.8) < 0.01
    assert np.array_equal(out[rec["span_out_samples"]:], wav[cut:])
    assert abs((wav.size - out.size) / SR - 0.2 * cut / SR) < 0.02
    twin, _trec = B.rush_start(wav, SR, words, 0)
    assert twin.size == wav.size and np.abs(twin - wav).max() < 1e-4


@pytest.mark.parametrize("keep", [0.6, 0.4, 0.2])
def test_flatten_pitch_span(keep):
    x = tone_word(2.0, 120, 180).astype(np.float32)
    base = f0_span_st(x)
    out, rec = B.flatten_pitch(x, SR, keep)
    assert out.size == x.size and "pyworld" in rec["engine"]
    assert abs(f0_span_st(out) / base - keep) < 0.1


def test_flatten_identity_keeps_span():
    x = tone_word(2.0, 120, 180).astype(np.float32)
    out, _rec = B.flatten_pitch(x, SR, 1.0)
    assert abs(f0_span_st(out) / f0_span_st(x) - 1.0) < 0.1
    assert B.world_identity(x, SR)[1]["op"] == "world_identity"


def test_join_step():
    wav, words = clip(GAPS)
    at = (words[3]["end"] + words[4]["start"]) / 2
    out, rec = B.join_step(wav, SR, at, 2, 2)
    i = rec["at_sample"]
    r = lambda a, b: np.sqrt(np.mean(out[a:b] ** 2)) / np.sqrt(np.mean(wav[a:b] ** 2))
    assert abs(20 * np.log10(r(i + 2000, i + 6000)) - 2) < 1.5      # level step (WORLD itself keeps level within ~1 dB)
    twin, trec = B.join_step(wav, SR, at, 0, 0)
    assert twin.size == wav.size and trec["f0_ratio"] == 1.0


def test_nulls():
    wav, _words = clip(GAPS)
    up, _ = B.gain(wav, 1)
    dn, _ = B.gain(wav, -1)
    lv = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)))
    assert abs(lv(up) - lv(wav) - 1) < 1e-3 and abs(lv(dn) - lv(wav) + 1) < 1e-3
    st, rec = B.stretch(wav, SR, 1.03)
    assert abs(st.size / wav.size - 1 / 1.03) < 0.005 and rec["engine"] == "wsola"
    op, rec = B.opus_roundtrip(wav, SR, 32)
    if rec["skipped"]:
        assert op is None and rec["reason"]
    else:
        assert op.size == wav.size and abs(lv(op) - lv(wav)) < 1.5


def test_choose_sites_deterministic_and_eligible():
    _wav, words = clip(GAPS)
    r = lambda: B.site_rng("clipA")
    assert B.choose_sites(words, "D1", r()) == B.choose_sites(words, "D1", r())
    d1 = B.choose_sites(words, "D1", r())
    assert d1["boundary"] == 4
    assert words[d1["boundary"]]["lang"] != words[d1["boundary"] + 1]["lang"]
    assert B.choose_sites(words, "D2", r())["boundary"] == 6
    d3 = B.choose_sites(words, "D3", r())
    assert d3["boundary"] == 2 and d3["gap_s"] >= 0.25
    d6 = B.choose_sites(words, "D6", r())
    assert d6["boundary"] == 2
    short = [dict(w, mark_after="none") for w in words]
    assert B.choose_sites(short, "D3", r()) is None and B.choose_sites(short, "D6", r()) is None
    flat = [dict(w, lang="hi") for w in words]
    assert B.choose_sites(flat, "D1", r()) is None
