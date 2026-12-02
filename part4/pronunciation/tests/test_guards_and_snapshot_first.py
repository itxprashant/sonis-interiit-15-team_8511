"""Input guards give explicit fallback statuses (both languages, incl. Tamil P6); the Tamil gated snapshot is checked first."""
import csv
import json

import numpy as np
import pytest
import soundfile as sf

import pronunciation.p6_tamil as P
import pronunciation.score as S
from pronunciation.gop_core import GUARDS, validate_speech_audio

SR = 16000


def speechlike(seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * seconds)) / SR
    env = np.clip(np.sin(2 * np.pi * 2.5 * t), 0, None) ** 2 + 0.02
    return (0.2 * env * np.sin(2 * np.pi * 180 * t) + 0.005 * rng.standard_normal(len(t))).astype("float32")


BAD = {
    "zero": lambda: np.zeros(SR * 2, "float32"),
    "near_silence": lambda: (1e-6 * np.random.default_rng(1).standard_normal(SR * 2)).astype("float32"),
    "white_noise": lambda: (0.3 * np.random.default_rng(2).standard_normal(SR * 2)).astype("float32"),
    "short_50ms": lambda: speechlike(0.05),
    "nan": lambda: np.full(SR * 2, np.nan, "float32"),
}


def test_validator_accepts_speechlike_and_rejects_bad():
    validate_speech_audio(speechlike())
    for name, make in BAD.items():
        with pytest.raises(ValueError):
            validate_speech_audio(make())


class FakeModel:
    """Stands in for a Tamil CTC model: like the real ones, its logp reads the audio through the guarded _wav16."""
    conv = object()

    def __init__(self, device):
        pass

    def logp(self, path):
        P._wav16(path)
        return "lp"


def make_manifest(tmp_path, lang):
    rows = [["ok", "ok.wav", lang, "x"]]
    sf.write(tmp_path / "ok.wav", speechlike(), SR)
    for name, make in BAD.items():
        sf.write(tmp_path / f"{name}.wav", np.nan_to_num(make(), nan=0.0) if name == "nan" else make(), SR)
        rows.append([name, f"{name}.wav", lang, "x"])
    man = tmp_path / "m.csv"
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "audio_path", "language", "text"])
        w.writerows(rows)
    return man


def test_tamil_p6_path_flags_bad_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ic_assets_dir", lambda: tmp_path)
    monkeypatch.setattr(P, "LOADERS", {m: FakeModel for m in P.MODELS})

    class Eng(P.TamilP6Engine):
        def score(self, path, text, how="worst1", explain=False):
            for m in P.MODELS:
                self._lp(m, path)
            return 0.8, 4, []

    monkeypatch.setattr(P, "TamilP6Engine", Eng)
    res = S.score_manifest(make_manifest(tmp_path, "Tamil"), tamil_method="p6", log=lambda m: None)
    det = {d["clip_id"]: d for d in res["details"]}
    assert det["ok"]["status"] == "ok" and det["ok"]["route"] == "tamil:p6"
    for name in ("zero", "near_silence", "white_noise", "short_50ms"):
        assert det[name]["status"].startswith("fallback: ValueError"), (name, det[name]["status"])
        assert det[name]["route"] == "tamil:p6"
    assert {f["clip_id"] for f in res["info"]["fallbacks"]} >= {"zero", "near_silence", "white_noise", "short_50ms"}
    assert all(np.isfinite(float(r["score"])) for r in res["rows"])


def test_hindi_path_flags_bad_inputs(tmp_path, monkeypatch):
    class HindiEng:
        def score(self, path, text, how="worst1", explain=False):
            import soundfile
            x, _ = soundfile.read(path, dtype="float32")
            validate_speech_audio(x)                      # the call IndicConformerEngine.logp makes first
            return 0.9, 3, []

    monkeypatch.setattr(S.Engines, "get", lambda self, lang: (HindiEng(), "Hindi_ic"))
    res = S.score_manifest(make_manifest(tmp_path, "Hindi"), log=lambda m: None)
    det = {d["clip_id"]: d for d in res["details"]}
    assert det["ok"]["status"] == "ok" and det["ok"]["route"] == "hindi:optionc"
    for name in ("zero", "near_silence", "white_noise", "short_50ms"):
        assert det[name]["status"].startswith("fallback: ValueError") and det[name]["route"] == "hindi:optionc"
        assert float(det[name]["score"]) == S.NEUTRAL_DEFAULT           # the neutral fallback, 0.5


def test_run_info_records_routing_and_guards(tmp_path, monkeypatch):
    monkeypatch.setattr(S.Engines, "get", lambda self, lang: (type("E", (), {"score": lambda *a, **k: (0.5, 1, [])})(), "x"))
    res = S.score_manifest(make_manifest(tmp_path, "Hindi"), log=lambda m: None)
    info = res["info"]
    assert info["routing"]["Hindi"].startswith("option C") and info["routing"]["Tamil"] == "p6"
    assert info["input_guards"]["min_seconds"] == 0.1 and info["input_guards"]["min_rms"] == 1e-4
    assert info["input_guards"]["stationarity"] == GUARDS["stationarity"]
    json.dumps(info)


def test_tamil_snapshot_checked_before_any_model_loads(tmp_path, monkeypatch, capsys):
    built = []

    class Tracker:
        def __init__(self, device):
            built.append("loaded")

    monkeypatch.setattr(P, "LOADERS", {m: Tracker for m in P.MODELS})
    monkeypatch.setattr(P, "ic_assets_dir", lambda: (_ for _ in ()).throw(
        P.ModelUnavailable(f"the Tamil P6 scorer needs a local snapshot of the gated model {P.IC_ID}; "
                           "or run with --tamil_method optionc")))
    man = make_manifest(tmp_path, "Tamil")
    out = tmp_path / "s.csv"
    with pytest.raises(SystemExit) as e:
        S.main(["--input_manifest", str(man), "--output_scores", str(out)])
    msg = str(e.value)
    assert built == []                                    # MMS / cdac never loaded
    assert P.IC_ID in msg and "--tamil_method optionc" in msg and "hf_" not in msg
    assert not out.exists()                               # no silent fallback, no scores file


def test_real_missing_snapshot_message_has_no_token(monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("x")))
    monkeypatch.delenv(P.IC_ENV, raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETSECRETSECRET")
    with pytest.raises(P.ModelUnavailable) as e:
        P.TamilP6Engine("cpu")
    assert "SECRETSECRET" not in str(e.value) and "--tamil_method optionc" in str(e.value) and P.IC_ID in str(e.value)
