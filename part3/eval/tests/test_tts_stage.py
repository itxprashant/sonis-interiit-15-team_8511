"""eval.runner.audio.stage_tts past the FAKE early return: a stub OmniVoice (and, bridge on, a stub bridge.speak) so the model path
writes its clips and tts.json on a CPU. FAKE runs return before that code, so a slip there showed only on the GPU."""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import frontend.bridge.prompt as bridge_prompt
from eval.runner import audio, store
from frontend import bridge

RATE = 24000


class _Model:
    sampling_rate = RATE

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()

    def generate(self, text, **k):
        return [np.full(RATE // 10, 0.1, dtype=np.float32) for _ in text]


@pytest.mark.parametrize("on", [True, False])
def test_stage_tts_writes_clips_and_settings(tmp_path, monkeypatch, on):
    pytest.importorskip("torch")
    sf = pytest.importorskip("soundfile")
    ref = tmp_path / "ref.wav"
    sf.write(ref, np.zeros(1600, dtype=np.float32), 16000)
    rows = [{"id": "a", "pair": "hi-en", "system": "spans@e2e", "text": "namaste", "key": "k_hi"},
            {"id": "b", "pair": "ta-en", "system": "spans@e2e", "text": "vanakkam", "key": "k_ta"}]
    monkeypatch.setitem(sys.modules, "omnivoice", types.SimpleNamespace(OmniVoice=_Model))
    monkeypatch.setattr(store, "OUT", tmp_path)
    for name, value in {"WAV": tmp_path / "wav", "FAKE": False, "TTS_VOICE": "omnivoice", "BRIDGE": on, "STRICT": True, "env_path": lambda k: f"/models/{k}",
                            "audio_rows": lambda: rows, "_ref_voice": lambda pair: (ref, "ref text"),
                            "_voice_info": lambda: {"dir": "/voices/x", "sha256": {}},
                            "_bridge_inputs": lambda rs: {r["key"]: r["text"] for r in rs}}.items():
        monkeypatch.setattr(audio, name, value)
    monkeypatch.setattr(bridge_prompt, "voice_for", lambda *a, **k: types.SimpleNamespace(calibration_seconds=0.5))
    calls = []

    def speak(model, text, *a, **k):
        calls.append(dict(text=text, **k))
        return np.full(RATE // 10, 0.1, dtype=np.float32), {"arrangement": "B" if k["enabled"] else None, "phrases": 1, "calls": [{}],
                                                               "first_audio_seconds": 0.1, "generation_seconds": 0.1}
    monkeypatch.setattr(bridge, "speak", speak)

    audio.stage_tts()

    got = json.loads((tmp_path / "tts.json").read_text(encoding="utf-8"))
    assert set(got["clips"]) == {"k_hi", "k_ta"} and not got["failed"]
    assert got["settings"]["voice"] == "/voices/x" and got["settings"]["bridge"] is on
    assert (tmp_path / "wav" / "k_hi.wav").is_file() and (tmp_path / "wav" / "k_ta.wav").is_file()
    assert [c["enabled"] for c in calls] == [on, on] and [c["seed"] for c in calls] == [audio._clip_seed("k_hi"), audio._clip_seed("k_ta")]
    assert got["settings"]["seed"] == audio.TTS_SEED
    if on:
        assert got["calibration_seconds"] == {"hi-en": 0.5, "ta-en": 0.5}
    else:                                                         # off: generate's plain call, the plain text, no prepared voice
        assert [c["text"] for c in calls] == ["namaste", "vanakkam"] and all(c["voice"] is None for c in calls)


def test_tts_seed_moves_every_clip_seed(monkeypatch):
    before = audio._clip_seed("k_hi")
    monkeypatch.setattr(audio, "TTS_SEED", 5)
    assert audio._clip_seed("k_hi") != before


def _voices(n):
    return {lang: [{"speaker": f"{lang}_{i}", "enroll": f"/enroll/{lang}_{i}.wav", "enroll_text": "e", "anchor": f"/anchor/{lang}_{i}.wav",
                        "anchor_text": "a"} for i in range(n)] for lang in ("hi", "ta")}


def test_part2_speakers_rotate_per_reply():
    rows = [{"id": f"r{i}", "pair": "hi-en", "system": s, "text": f"{s} {i}", "key": f"{s}_{i}"} for i in range(16) for s in ("ours", "base")]
    spk = audio.part2_speakers(rows, _voices(8))
    for i in range(16):                                            # both systems speak a reply in the same voice
        assert spk[f"ours_{i}"] is spk[f"base_{i}"]
    from collections import Counter
    assert sorted(Counter(spk[f"ours_{i}"]["speaker"] for i in range(16)).values()) == [2] * 8


def test_stage_tts_part2_writes_speaker_and_enrollment(tmp_path, monkeypatch):
    """TTS_VOICE=part2: the job list goes to Part 2's env (stubbed here), tts.json gets each clip's speaker and enrollment"""
    sf = pytest.importorskip("soundfile")
    rows = [{"id": "a", "pair": "hi-en", "system": "spans@e2e", "text": "namaste", "key": "k_hi"},
            {"id": "b", "pair": "ta-en", "system": "spans@e2e", "text": "vanakkam", "key": "k_ta"}]
    monkeypatch.setattr(store, "OUT", tmp_path)
    for name, value in {"WAV": tmp_path / "wav", "FAKE": False, "TTS_VOICE": "part2", "STRICT": True, "audio_rows": lambda: rows,
                            "_part2_voices": lambda: ({"ckpt": "/ckpt", "lora_beta": 0.75, "infer": {"mode": "guide4"}}, _voices(2)),
                            "_sha256": lambda path: f"sha:{path}"}.items():
        monkeypatch.setattr(audio, name, value)
    seen = {}

    def run(cmd, env, check=False):
        jobs, wav, res = map(Path, cmd[2:5])
        seen.update(json.loads(jobs.read_text(encoding="utf-8")))
        for j in seen["jobs"]:
            sf.write(wav / f"{j['key']}.wav", np.full(RATE // 10, 0.1, dtype=np.float32), RATE)
        res.write_text(json.dumps({"sr": RATE, "clips": {j["key"]: {"dur": 0.1, "chunks": 1, "generation_seconds": 0.2} for j in seen["jobs"]}, "failed": {}}))
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(audio.part2_voice.subprocess, "run", run)

    audio.stage_tts()

    got = json.loads((tmp_path / "tts.json").read_text(encoding="utf-8"))
    assert set(got["clips"]) == {"k_hi", "k_ta"} and not got["failed"] and got["bridge"] is False
    assert got["clips"]["k_hi"]["speaker"].startswith("hi_") and got["clips"]["k_ta"]["enroll"].startswith("/enroll/ta_")
    assert [j["seed"] for j in seen["jobs"]] == [audio._clip_seed("k_hi"), audio._clip_seed("k_ta")]
    assert seen["system"]["lora_beta"] == 0.75 and got["settings"]["system"] == audio.P2_SYSTEM
    assert audio._enroll_file("hi-en", got["clips"]["k_hi"]) == Path(got["clips"]["k_hi"]["enroll"])


def test_stage_tts_part2_frozen_through_the_submitted_script(tmp_path, monkeypatch):
    """TTS_VOICE=part2_frozen: one batch to Part 2's submitted run_inference.sh (a stand-in here, the one test_generate uses): the
    enrollment copied beside the batch, a reply's clips share one batch key across systems, tts.json gets each clip's speaker and
    enrollment; a rerun asks Part 2 for nothing"""
    sf = pytest.importorskip("soundfile")
    from eval.tests.test_generate import STUB
    root = tmp_path / "part2"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts/run_inference.sh").write_text(STUB, encoding="utf-8")
    monkeypatch.setenv("P2_REPO", str(root))
    monkeypatch.setenv("STUB_PY", sys.executable)
    monkeypatch.setenv("P2C", str(tmp_path))                               # Part 2's development folder: its dev enrollees speak
    voices = _voices(2)
    for vs in voices.values():
        for v in vs:
            v["enroll"] = str(tmp_path / f"{v['speaker']}.wav")
            sf.write(v["enroll"], np.zeros(1600, dtype=np.float32), 16000)
    rows = [{"id": "a", "pair": "hi-en", "system": "spans@e2e", "text": "namaste", "key": "k_hi"},
            {"id": "a", "pair": "hi-en", "system": "baseline@e2e", "text": "namaste ji", "key": "k_hi_b"},
            {"id": "b", "pair": "ta-en", "system": "spans@e2e", "text": "vanakkam", "key": "k_ta"}]
    monkeypatch.setattr(store, "OUT", tmp_path)
    for name, value in {"WAV": tmp_path / "wav", "FAKE": False, "TTS_VOICE": "part2_frozen", "STRICT": True, "audio_rows": lambda: rows,
                        "_part2_voices": lambda: (None, voices)}.items():
        monkeypatch.setattr(audio, name, value)
    (tmp_path / "wav").mkdir()

    audio.stage_tts()

    got = json.loads((tmp_path / "tts.json").read_text(encoding="utf-8"))
    assert set(got["clips"]) == {"k_hi", "k_hi_b", "k_ta"} and not got["failed"] and got["bridge"] is False
    assert got["voice"]["dir"] == "part2_frozen:final" and got["settings"]["voice"] == "part2_frozen"
    assert got["clips"]["k_hi"]["speaker"] == got["clips"]["k_hi_b"]["speaker"] and got["clips"]["k_hi"]["dur"] == 0.5
    batch = list(__import__("csv").DictReader(open(tmp_path / "part2_frozen/items.csv", encoding="utf-8")))
    keys = {r["out"]: r["key"] for r in batch}
    assert keys["k_hi.wav"] == keys["k_hi_b.wav"] != keys["k_ta.wav"]          # one seed per reply, every system
    assert all(r["enrollment"].startswith("enroll/") and r["enroll_lang"] == r["lang"] for r in batch)
    calls = (root / "scripts/calls.txt").read_text().splitlines()
    audio.stage_tts()                                                           # every clip made: Part 2 is not called again
    assert (root / "scripts/calls.txt").read_text().splitlines() == calls
    monkeypatch.setattr(audio, "TTS_VOICE", "omnivoice")
    with pytest.raises(SystemExit, match="another voice"):
        audio.stage_tts()


def test_part2_frozen_without_p2c_speaks_in_the_shipped_reference_voices(tmp_path, monkeypatch):
    """TTS_VOICE=part2_frozen (the default) with no P2C (Part 2's development folder is not shipped): one speaker per language,
    the shipped reference voices (REF_DIR ref_<lang>.wav), recorded as such in tts.json"""
    sf = pytest.importorskip("soundfile")
    from eval.tests.test_generate import STUB
    root = tmp_path / "part2"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts/run_inference.sh").write_text(STUB, encoding="utf-8")
    ref = tmp_path / "ref"
    ref.mkdir()
    for lang in ("hi", "ta"):
        sf.write(ref / f"ref_{lang}.wav", np.zeros(1600, dtype=np.float32), 16000)
        (ref / f"ref_{lang}.txt").write_text("a reference sentence", encoding="utf-8")
    for k, v in {"P2_REPO": str(root), "STUB_PY": sys.executable, "REF_DIR": str(ref)}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("P2C", raising=False)
    rows = [{"id": "a", "pair": "hi-en", "system": "spans@e2e", "text": "namaste", "key": "k_hi"},
            {"id": "b", "pair": "ta-en", "system": "spans@e2e", "text": "vanakkam", "key": "k_ta"}]
    monkeypatch.setattr(store, "OUT", tmp_path)
    for name, value in {"WAV": tmp_path / "wav", "FAKE": False, "TTS_VOICE": "part2_frozen", "STRICT": True, "audio_rows": lambda: rows,
                        "_part2_voices": lambda: pytest.fail("P2C is not set: Part 2's development folder must not be read")}.items():
        monkeypatch.setattr(audio, name, value)
    (tmp_path / "wav").mkdir()

    audio.stage_tts()

    got = json.loads((tmp_path / "tts.json").read_text(encoding="utf-8"))
    assert set(got["clips"]) == {"k_hi", "k_ta"} and not got["failed"] and got["settings"]["speakers"] == "ref_voices"
    assert got["clips"]["k_hi"]["speaker"] == "ref_hi" and got["clips"]["k_hi"]["enroll"] == str(ref / "ref_hi.wav")
    assert got["clips"]["k_ta"]["speaker"] == "ref_ta"


def test_the_default_voice_is_part2s_submitted_inference(monkeypatch):
    import importlib

    from eval.runner import config
    monkeypatch.delenv("TTS_VOICE", raising=False)
    assert importlib.reload(config).TTS_VOICE == "part2_frozen"
    importlib.reload(config)
