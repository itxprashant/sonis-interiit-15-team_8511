"""Delivery evaluator: syllable counting, pace, rise direction and the CLI contract (no model, synthetic audio)."""
import numpy as np
import pandas as pd
import soundfile as sf

from delivery.core import final_rise, pace, syllables
from delivery.score import main

SR = 16000


def tone(f0_start, f0_end, dur=1.5, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    f = np.linspace(f0_start, f0_end, len(t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    return 0.3 * (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph))


def test_syllables():
    assert syllables("कमल", "Hindi") == (3, 0)          # ka-ma-la
    assert syllables("पत्ता", "Hindi") == (2, 0)        # pat-taa: the virama consonant is not a syllable
    assert syllables("அம்மா", "Tamil") == (2, 0)        # a-mmaa: the pulli consonant is not a syllable
    assert syllables("abc 12", "Hindi")[1] == 5


def test_pace_ignores_padding():
    y = np.concatenate([tone(150, 150, 0.4), np.zeros(SR // 50), tone(150, 150, 0.4)])
    noise = np.random.default_rng(0).normal(0, 1e-3, len(y))
    a = pace(y + noise, SR, "कमल कमल", "Hindi")
    b = pace(np.concatenate([np.zeros(SR), y + noise, np.zeros(SR)]), SR, "कमल कमल", "Hindi")
    assert abs(a["articulation_rate"] - b["articulation_rate"]) / a["articulation_rate"] < 0.05


def test_rise_direction():
    flat_then_up = np.concatenate([tone(150, 150, 1.0), tone(150, 220, 0.25)])
    flat_then_down = np.concatenate([tone(150, 150, 1.0), tone(150, 110, 0.25)])
    assert final_rise(flat_then_up, SR) > 2
    assert final_rise(flat_then_down, SR) < 0.5


def test_cli_contract(tmp_path):
    (tmp_path / "audio").mkdir()
    sf.write(tmp_path / "audio/q.wav", np.concatenate([tone(150, 150, 1.0), tone(150, 220, 0.25)]), SR)
    sf.write(tmp_path / "audio/s.wav", np.concatenate([tone(150, 150, 1.0), tone(150, 110, 0.25)]), SR)
    pd.DataFrame(dict(clip_id=["q", "s", "bad"], audio_path=["audio/q.wav", "audio/s.wav", "audio/missing.wav"],
                      language=["Hindi", "Tamil", "Hindi"], text=["क्या तुम आए?", "நான் வந்தேன்.", "कमल"])
                 ).to_csv(tmp_path / "manifest.csv", index=False)
    main(["--input_manifest", str(tmp_path / "manifest.csv"), "--output", str(tmp_path / "out.csv")])
    out = pd.read_csv(tmp_path / "out.csv")
    assert list(out.clip_id) == ["q", "s", "bad"]                       # one row per clip, manifest order
    assert out.set_index("clip_id").loc["q", "question_expected"] == 1
    assert out.set_index("clip_id").loc["q", "ends_high"] == 1
    assert out.set_index("clip_id").loc["s", "ends_high"] == 0
    assert str(out.set_index("clip_id").loc["bad", "note"]).startswith(("LibsndfileError", "RuntimeError", "FileNotFoundError", "Error"))
