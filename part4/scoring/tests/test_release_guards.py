"""Release-day guards of the Part 4 runners (no models, no network): any released seed works, a criterion and language
whose every clip fell back to the neutral score stops the run, and the UTMOS22 baseline scores the waveform as is."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from scoring import run_part4
from scoring import run_part4_baseline as rb


def test_any_released_seed_gives_a_valid_python_hash_seed():
    for seed, want in ((0, "0"), (12345, "12345"), (2**32 - 1, "4294967295"), (2**32, "0"), (10**30, str(10**30 % 2**32))):
        assert run_part4.python_hash_seed(seed) == want
    big = 10**30
    ok = subprocess.run([sys.executable, "-c", "pass"], env={"PYTHONHASHSEED": run_part4.python_hash_seed(big)})
    raw = subprocess.run([sys.executable, "-c", "pass"], env={"PYTHONHASHSEED": str(big)}, capture_output=True)
    assert ok.returncode == 0 and raw.returncode != 0          # the raw seed is what used to stop every stage


def _rows(n_hi=6, n_ta=6):
    rows = [{"clip_id": f"h{i}", "language": "Hindi", "text": "पल", "reference_audio_path": "r.wav"} for i in range(n_hi)]
    rows += [{"clip_id": f"t{i}", "language": "Tamil", "text": "கடை", "reference_audio_path": ""} for i in range(n_ta)]
    return rows


def test_neutral_clips_from_the_scorers_logs():
    lines = {"naturalness": ["[fallback] h0: audio shorter than 0.25s -> 3.0", "[e52->e31_raw] h1: no aux; scored with e31_raw"],
             "speaker_similarity": ["[speaker_similarity] h2: fallback neutral score 0.5 (clip unusable)"]}
    got = run_part4.neutral_clips(lines, [{"clip_id": "t3", "reason": "fallback"}])
    assert got == {"naturalness": {"h0"}, "speaker_similarity": {"h2"}, "pronunciation": {"t3"}}   # e52->e31_raw is a real score


def test_whole_language_neutral_is_detected():
    rows = _rows()
    hi = {f"h{i}" for i in range(6)}
    counts, dead = run_part4.neutral_counts(rows, {"naturalness": hi, "pronunciation": {"t0"}, "speaker_similarity": set()})
    assert dead == ["naturalness/hindi: all 6 scorable clips got the neutral fallback score"]
    assert counts["pronunciation"]["tamil"] == {"neutral": 1, "scorable": 6}
    assert "tamil" not in counts["speaker_similarity"]                    # no reference audio: nothing to score
    _, dead = run_part4.neutral_counts(rows[:4], {"naturalness": hi, "pronunciation": set(), "speaker_similarity": set()})
    assert dead == []                                                     # fewer than MIN_CLIPS_DEAD clips: no verdict


def test_baseline_stops_when_a_whole_language_is_neutral(monkeypatch, tmp_path):
    man = tmp_path / "manifest.csv"
    rows = _rows()
    with open(man, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["clip_id", "audio_path", "language", "text", "reference_audio_path", "target_word", "contrast"])
        w.writeheader()
        w.writerows({**r, "audio_path": "a.wav", "target_word": "", "contrast": ""} for r in rows)

    def fake_stage(label, cmd, log_path, env):
        out = Path(cmd[cmd.index("--output_scores") + 1])
        with open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "criterion", "score"] + (["predicted_word"] if label == "pronunciation" else []))
            for r in rows:
                w.writerow([r["clip_id"], label, "3.0"] + ([""] if label == "pronunciation" else []))
        fb = [f"[fallback] {r['clip_id']}: x -> 3.0" for r in rows if label == "naturalness" and r["language"] == "Hindi"]
        return 0, fb

    monkeypatch.setattr(rb, "run_stage", fake_stage)
    monkeypatch.setattr(rb, "utmos_checkpoint", lambda: tmp_path / "missing.pt")
    monkeypatch.setattr(rb, "sha256_file", lambda p: rb.UTMOS22_SHA256 if str(p).endswith(".pt") else "x" * 64)
    out = tmp_path / "base"
    assert rb.main(["--input_manifest", str(man), "--output_dir", str(out), "--no_lock", "--skip_validate"]) == 1
    assert not (out / rb.OUTPUT_CSV).exists()


def test_utmos_baseline_scores_the_waveform_as_is(monkeypatch, tmp_path):
    """No edge trim and no discontinuity penalty on the declared baseline (the system keeps both)."""
    from naturalness import score as ns
    sr = 16000
    t = np.arange(sr) / sr
    wave = np.concatenate([np.zeros(sr // 2), 0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(sr // 2)]).astype(np.float32)
    wave[sr: sr + 400] = 0.0                                   # a hard drop-out: the system's jitter penalty fires on it
    sf.write(tmp_path / "a.wav", wave, sr)
    (tmp_path / "m.csv").write_text("clip_id,audio_path,language\nc1,a.wav,Hindi\n", encoding="utf-8")
    seen = []

    class FakeUtmos:
        def score(self, w):
            seen.append(len(w))
            return 4.0

    monkeypatch.setattr(ns, "UtmosScorer", FakeUtmos)
    monkeypatch.setattr(sys, "argv", ["score", "--input_manifest", str(tmp_path / "m.csv"),
                                      "--output_scores", str(tmp_path / "out.csv"), "--model", "utmos"])
    ns.main()
    got = list(csv.DictReader(open(tmp_path / "out.csv", encoding="utf-8")))
    assert seen == [len(wave)] and got[0]["score"] == "4.0000"
    trimmed = ns._trim_edge_silence(wave)                       # what the system's path would do to this clip
    assert len(trimmed) < len(wave) and ns._discontinuity_penalty(trimmed) > 0.0
