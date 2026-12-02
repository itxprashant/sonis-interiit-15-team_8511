"""The PS automatic measures in the bench (FAKE, no models): the voice folder, the voice-change guard, stages `asr whisper_v3` and `sv`,
their columns in `score`, section 11 of the report, and the Appendix A CIs."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from eval.runner import audio, report
from eval.scoring import appendix_a

STAGES = ("items", "tag", "xlit e2e", "run spans e2e", "tts")


def bench(out, st, **env):
    e = dict(os.environ, FAKE="1", N_ITEMS="2", OUT_DIR=str(out), AUDIO="spans@e2e+oracle", PYTHONPATH=".", RIME_BRIDGE="0", **{"TTS_VOICE": "omnivoice", **env})
    return subprocess.run([sys.executable, "-m", "eval.runner.bench", *st.split()], env=e, capture_output=True, text=True, timeout=300, check=False)


def run(out, stages, **env):
    for st in stages:
        p = bench(out, st, **env)
        assert p.returncode == 0, (st, p.stderr[-1500:])


def voice_folder(d, seed=0):
    d.mkdir(parents=True, exist_ok=True)
    for lang in ("hi", "ta"):
        sf.write(d / f"{lang}.wav", np.full(1600, 0.01 * (seed + 1), dtype=np.float32), 16000)
        (d / f"{lang}.txt").write_text(f"prompt {lang}\n", encoding="utf-8")
    return d


def test_voice_dir_picks_the_files(tmp_path, monkeypatch):
    d = voice_folder(tmp_path / "v")
    monkeypatch.setattr(audio, "VOICE_DIR", str(d))
    wav, text = audio._ref_voice("ta-en")
    assert wav == d / "ta.wav" and text == "prompt ta"
    assert audio._voice_info()["sha256"]["hi-en"] == hashlib.sha256((d / "hi.wav").read_bytes()).hexdigest()
    monkeypatch.setattr(audio, "VOICE_DIR", "")
    monkeypatch.setenv("REF_DIR", str(tmp_path / "ref"))
    monkeypatch.setattr(audio, "env_path", lambda n: os.environ[n])
    assert audio._voice_files("hi-en")[0] == tmp_path / "ref" / "ref_hi.wav"


def test_a_run_keeps_one_voice(tmp_path):
    out, v1, v2 = tmp_path / "out", voice_folder(tmp_path / "v1", 0), voice_folder(tmp_path / "v2", 1)
    run(out, STAGES, VOICE_DIR=str(v1))
    tts = json.loads((out / "tts.json").read_text(encoding="utf-8"))
    assert tts["voice"]["dir"] == str(v1) and set(tts["voice"]["sha256"]) == {"hi-en", "ta-en"}
    assert bench(out, "tts", VOICE_DIR=str(v1)).returncode == 0
    p = bench(out, "tts", VOICE_DIR=str(v2))
    assert p.returncode != 0 and "another voice" in p.stderr + p.stdout


def test_ps_stages_columns_and_section(tmp_path):
    out, v, enroll = tmp_path / "out", voice_folder(tmp_path / "v"), voice_folder(tmp_path / "e", 5)
    run(out, STAGES + ("score",), VOICE_DIR=str(v))                                   # no PS files yet: nothing breaks, no columns
    with open(out / "rows" / "replies.csv", encoding="utf-8") as handle:
        cols = handle.readline()
    assert "ps_cer_tts" not in cols and "sv" not in cols.split(",")
    rep = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "## 11. PS automatic measures" in rep and "CER vs TTS text: not run" in rep and "speaker similarity: not run" in rep
    run(out, ("asr whisper_v3", "sv", "score"), VOICE_DIR=str(v), VOICE_ENROLL=str(enroll))
    sv = json.loads((out / "sv.json").read_text(encoding="utf-8"))
    assert sv["failed"] == {} and set(sv["sim"].values()) == {audio.FAKE_SV}
    assert sv["enroll"][str(enroll / "hi.wav")]["sha256"] and sv["enroll"][str(enroll / "ta.wav")]["sha256"]
    import pandas as pd
    R = pd.read_csv(out / "rows" / "replies.csv")
    spans = R[R.system == "spans@e2e"]
    assert (spans.ps_cer_tts == 0).all() and (spans.sv == audio.FAKE_SV).all()      # FAKE ASR echoes the TTS text
    assert spans.ps_cer_gold.notna().all() and R[R.system == "raw"].sv.isna().all()  # not sent to audio: no value
    gold = R[R.system == "oracle"]
    assert (gold.ps_cer_gold == 0).all()
    rep = (out / "REPORT.md").read_text(encoding="utf-8")
    sec = rep[rep.index("## 11. PS automatic measures"):]
    assert "not run" not in sec and "| spans@e2e | hi-en |" in sec and "| oracle | ta-en |" in sec
    row = next(l for l in sec.splitlines() if l.startswith("| oracle | hi-en |"))
    assert "0.0 (0.0–0.0)" in row and "50.0 (50.0–50.0)" in row


def test_report_ci_is_appendix_a():
    x = {f"r{i}": v for i, v in enumerate([0.0, 1.0, 0.5, 0.25, 1.0, 0.75, 0.0, 0.5])}
    m, lo, hi = appendix_a.ci(4, "reply_score/spans@e2e", x)
    assert report.ci(x, "reply_score/spans@e2e") == f"{100 * m:.1f} ({100 * lo:.1f}–{100 * hi:.1f})"
    assert report.ci({**x, "nan": float("nan")}, "reply_score/spans@e2e") == report.ci(x, "reply_score/spans@e2e")   # NaNs dropped
    assert report.ci({}, "k") == "—"


def test_paired_ci_uses_one_set_of_draws():
    x = {f"r{i}": (i % 5) / 4 for i in range(12)}
    b = {k: v - 0.1 for k, v in x.items()}
    b["only_b"], b["x_nan"] = 0.3, 0.2
    x["x_nan"] = float("nan")
    common = {k: v for k, v in x.items() if k in b and k != "x_nan"}
    m, lo, hi = appendix_a.paired_ci(4, "reply_score/a-b", common, {k: b[k] for k in common})
    assert report.paired(x, b, "reply_score/a-b") == f"{100 * m:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})"   # ids in both, NaNs dropped
    assert lo == pytest.approx(0.1) and hi == pytest.approx(0.1)                                              # identical draws: a constant gap has no spread
