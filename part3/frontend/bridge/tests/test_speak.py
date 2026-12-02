"""CPU tests of ``bridge.speak``: the off switch is exactly one ``model.generate`` call; on, the arrangement follows the prompt's speed."""
import numpy as np
import pytest

from frontend import bridge
from frontend.bridge import generate as G

SPOKEN = "आपका appointment कल सुबह confirm हो गया है, कृपया थोड़ा पहले आइए। धन्यवाद!"


class MockModel:
    sampling_rate = 24000

    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        self.calls.append(kw)
        return [np.ones(2400, dtype=np.float32)]


class FakeVoice:
    calibration_seconds = 0.0

    def __init__(self, spw):
        self.seconds_per_weight = spw


@pytest.fixture
def ran(monkeypatch):
    seen = {}

    def fake_run(model, voice, plan, arr, language, **kw):
        seen.update(arr=arr, plan=plan, language=language, kw=kw)
        return np.zeros(4800, np.float32), [{"phrases": [0], "generation_seconds": 0.9}], None
    monkeypatch.setattr(G, "run", fake_run)
    return seen


def test_on_by_default_and_env_switch(monkeypatch):
    monkeypatch.delenv("RIME_BRIDGE", raising=False)
    assert bridge.ENABLED is True and bridge.is_enabled()
    for v in ("0", "off", "OFF", "false"):
        monkeypatch.setenv("RIME_BRIDGE", v)
        assert not bridge.is_enabled()
    monkeypatch.setenv("RIME_BRIDGE", "1")
    assert bridge.is_enabled() and bridge.is_enabled(True) and not bridge.is_enabled(False)
    monkeypatch.setenv("RIME_BRIDGE", "0")
    assert bridge.is_enabled(True)                                           # the argument wins over the environment


@pytest.mark.parametrize("how", ["env", "arg"])
def test_disabled_is_one_generate_call_on_the_plain_text(monkeypatch, how):
    m = MockModel()
    if how == "env":
        monkeypatch.setenv("RIME_BRIDGE", "0")
        wav, info = bridge.speak(m, SPOKEN, "ref.wav", "ref text", "hi")
    else:
        wav, info = bridge.speak(m, SPOKEN, "ref.wav", "ref text", "hi", enabled=False)
    assert len(m.calls) == 1 and m.calls[0] == {"text": SPOKEN, "language": "hi", "ref_audio": "ref.wav", "ref_text": "ref text"}
    assert info["enabled"] is False and info["arrangement"] is None and wav.shape == (2400,)


def test_unsupported_language_is_one_call_too(monkeypatch):
    monkeypatch.delenv("RIME_BRIDGE", raising=False)
    m = MockModel()
    _, info = bridge.speak(m, "hello there, friend.", "r.wav", "t", "en")
    assert len(m.calls) == 1 and info["arrangement"] is None


@pytest.mark.parametrize("spw,lang,name", [(0.063, "hi", "S4X42p"), (0.063, "ta", "Pj"), (0.09, "hi", "StW331pkc"), (0.09, "ta", "HtW331")])
def test_enabled_picks_the_arrangement_by_prompt_speed(monkeypatch, ran, spw, lang, name):
    monkeypatch.delenv("RIME_BRIDGE", raising=False)
    m = MockModel()
    _wav, info = bridge.speak(m, SPOKEN, "ref.wav", "t", lang + "-en", voice=FakeVoice(spw))
    assert m.calls == [] and info["arrangement"] == name and info["voice_type"] == ("fast" if spw < 0.07 else "slow")
    assert ran["arr"].name == name and ran["language"] == lang and ran["kw"]["seed"] == info["seed"]
    assert info["first_audio_seconds"] == 0.9 and info["phrases"] == len(ran["plan"]) == 3
    assert [c["pause_s"] for c in info["cuts"]] == [0.3, 0.5]


def test_the_text_handed_over_is_the_same_in_every_arrangement(monkeypatch, ran):
    words = []
    for name in bridge.ARRANGEMENTS:
        lang = bridge.ARRANGEMENTS[name].lang
        bridge.speak(MockModel(), SPOKEN, "r", "t", lang, voice=FakeVoice(0.06), arrangement=name)
        words.append("".join("".join(p.text.split()) for p in ran["plan"]))
    assert len(set(words)) == 1 and words[0] == "".join(SPOKEN.split())


def test_dry_run_needs_no_model():
    d = bridge.dry_run(SPOKEN, "ta-en")
    assert d["arrangement"] == "Pj" and d["phrases"] == 3 and d["sentences"] == 2
    assert bridge.dry_run(SPOKEN, "hi", kind="slow")["arrangement"] == "StW331pkc"


def test_off_path_hands_omnivoice_a_str_or_a_tensor_pair():
    """OmniVoice's create_voice_clone_prompt unpacks anything that is not a str as (waveform, rate): a Path must become a str."""
    from pathlib import Path

    from frontend.bridge import _ref_audio
    assert _ref_audio(Path("ref.wav")) == "ref.wav" and _ref_audio("ref.wav") == "ref.wav"
    torch = pytest.importorskip("torch")
    import numpy as np
    wav, sr = _ref_audio((np.zeros(160, dtype=np.float32), 16000))
    assert isinstance(wav, torch.Tensor) and tuple(wav.shape) == (1, 160) and sr == 16000
