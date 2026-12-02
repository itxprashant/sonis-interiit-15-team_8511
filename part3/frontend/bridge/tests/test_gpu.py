"""GPU checks against the real model. Skipped without CUDA or without ``RIME_OMNIVOICE`` (the model folder).

    RIME_OMNIVOICE=<models/omnivoice> pytest frontend/bridge/tests/test_gpu.py

They run the parity checks the study ran inside its jobs: with nothing held the grid loop equals ``OmniVoice._generate_iterative``
sample for sample, every arrangement returns audio for a reply with a code in it, and the bridge on and off both run."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("omnivoice")
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("RIME_OMNIVOICE")), reason="needs CUDA and RIME_OMNIVOICE")

from frontend import bridge
from frontend.bridge import generate as G
from frontend.bridge import prompt as PR
from shared.paths import REF_VOICES

REPLY = {"hi": "आपका order confirm हो गया है, कृपया कोड K L K, नौ शून्य बताइए। धन्यवाद, आपका दिन शुभ हो!",
         "ta": "உங்கள் order confirm ஆகிவிட்டது, தயவுசெய்து code K L K, ஒன்பது பூஜ்யம் சொல்லுங்கள். நன்றி!"}


@pytest.fixture(scope="module")
def model():
    from omnivoice import OmniVoice
    return OmniVoice.from_pretrained(os.environ["RIME_OMNIVOICE"], device_map="cuda:0", dtype=torch.float16, load_asr=False).eval()


def ref(lang):
    return REF_VOICES / f"ref_{lang}.wav", (REF_VOICES / f"ref_{lang}.txt").read_text(encoding="utf-8").strip()


@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_fill_equals_the_package_sample_for_sample(model, lang):
    wav, text = ref(lang)
    voice = PR.Voice(model, wav, text, lang)
    got = G.parity(model, REPLY[lang], lang, voice.served, G.default_config(), frames=150, seed=4)
    assert got["fill_equals_package"] and got["repeat_equals"]


@pytest.mark.parametrize("lang", ["hi", "ta"])
@pytest.mark.parametrize("name", list(bridge.ARRANGEMENTS))
def test_every_arrangement_makes_audio(model, lang, name):
    if bridge.ARRANGEMENTS[name].lang != lang:
        pytest.skip("other language")
    wav, text = ref(lang)
    audio, info = bridge.speak(model, REPLY[lang], wav, text, lang, enabled=True, arrangement=name)
    assert audio.size > model.sampling_rate and np.isfinite(audio).all() and info["arrangement"] == name
    assert info["first_audio_seconds"] > 0 and not any(c.get("unspoken") for c in info["calls"])


def test_off_is_one_call(model, monkeypatch):
    wav, text = ref("hi")
    n = []
    real = model.generate
    monkeypatch.setattr(model, "generate", lambda **kw: n.append(kw) or real(**kw))
    audio, info = bridge.speak(model, REPLY["hi"], wav, text, "hi", enabled=False, seed=4)
    assert len(n) == 1 and info["enabled"] is False and audio.size > 0


def test_tightened_prompt_has_the_same_transcript_and_shorter_pauses(model):
    wav, text = ref("ta")
    v = PR.Voice(model, wav, text, "ta")
    t = v.prompt(True)
    assert t.ref_text == v.served.ref_text and t.ref_audio_tokens.size(-1) <= v.served.ref_audio_tokens.size(-1)
