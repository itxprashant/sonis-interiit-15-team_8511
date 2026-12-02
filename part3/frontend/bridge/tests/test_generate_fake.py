"""The grid path against a tiny fake model (torch on the CPU, the package's own sampler code): held frames stay, the arrangements
lay out and join what they should, and with nothing held the loop equals the package's own ``_generate_iterative``.
The real model is checked in ``test_gpu.py``."""
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
omni = pytest.importorskip("omnivoice.models.omnivoice")

from frontend.bridge import generate as G
from frontend.bridge import plan as P
from frontend.bridge import text as T
from frontend.bridge.arrangement import ARRANGEMENTS

C, V, MASK, HOP, RATE = 2, 12, 11, 480, 24000


class FakeModel:
    """Enough of OmniVoice for the loop: a forward pass that depends on every row's content, tokens, a decoder."""
    sampling_rate = RATE
    device = torch.device("cpu")
    config = types.SimpleNamespace(num_audio_codebook=C, audio_mask_id=MASK)
    audio_tokenizer = types.SimpleNamespace(config=types.SimpleNamespace(hop_length=HOP, frame_rate=25), device=torch.device("cpu"))
    _predict_tokens_with_scoring = omni.OmniVoice._predict_tokens_with_scoring
    config_scale = 7

    def eval(self):
        return self

    def _estimate_target_tokens(self, text, ref_text, n, speed=1.0):
        return max(1, int(len(text) * 1.5 / speed))

    def _preprocess_all(self, text, language, voice_clone_prompt, preprocess_prompt, speed, duration, normalize_text):
        n = int(duration * 25) if duration else self._estimate_target_tokens(text, None, 0)
        return omni.GenerationTask(1, [text], [n], [language], [None], [voice_clone_prompt.ref_text], [voice_clone_prompt.ref_audio_tokens],
                                   [voice_clone_prompt.ref_rms])

    def _prepare_inference_inputs(self, text, T_, ref_text=None, ref_audio_tokens=None, lang=None, instruct=None, denoise=True):
        head = len(text) + (len(ref_text) if ref_text else 0) + (ref_audio_tokens.size(-1) if ref_audio_tokens is not None else 0)
        ids = torch.full((C, head + T_), 3, dtype=torch.long)
        ids[:, :len(text)] = torch.tensor([ord(c) % 7 for c in text] or [0])[:len(text)].view(1, -1) if text else ids[:, :0]
        ids[:, head:] = MASK
        audio = torch.zeros(head + T_, dtype=torch.bool)
        audio[head:] = True
        return {"input_ids": ids.unsqueeze(0), "audio_mask": audio.unsqueeze(0)}

    def __call__(self, input_ids, audio_mask, attention_mask):
        B, _, L = input_ids.shape
        out = torch.zeros(B, C, L, V)
        for b in range(B):
            seed = int(input_ids[b][input_ids[b] != MASK].sum()) % 1000
            gen = torch.Generator().manual_seed(seed + int(input_ids[b].size(-1)))
            out[b] = torch.randn(C, L, V, generator=gen) + input_ids[b].unsqueeze(-1).clamp(max=V - 1).float() * 0.01
        return types.SimpleNamespace(logits=out)

    _generate_iterative = omni.OmniVoice._generate_iterative              # the package's own loop, on the fake's forward pass

    def _generate_chunked(self, task, cfg):
        return [[self._generate_iterative(task, cfg)[0]]]

    def _post_process_audio(self, a, ref_rms, gen_config):
        return np.asarray(a, dtype=np.float32).reshape(1, -1)


class FakeTokenizer:
    pass


def decode_fake(model, tokens):
    """tokens -> a tone per frame: silence for the pause code 0, speech otherwise."""
    frames = []
    for t in range(tokens.size(-1)):
        loud = int(tokens[0, t]) != 0
        frames.append((0.3 * np.sin(2 * np.pi * 200 * np.arange(HOP) / RATE) if loud else np.zeros(HOP)).astype(np.float32))
    return np.concatenate(frames)[None, :]


@pytest.fixture(autouse=True)
def fake_decode(monkeypatch):
    monkeypatch.setattr(G, "decode", decode_fake)


def prompt():
    return types.SimpleNamespace(ref_text="hello there.", ref_audio_tokens=torch.ones(C, 60, dtype=torch.long), ref_rms=0.2)


def cfg():
    return omni.OmniVoiceGenerationConfig(num_step=8, position_temperature=0.0)


def voice():
    p = prompt()
    return types.SimpleNamespace(prompt=lambda tight=False: p, served=p, pause=lambda tight=False: torch.zeros(C, 4, dtype=torch.long))


def test_fill_with_nothing_held_is_the_packages_loop():
    """The sample-for-sample parity: with nothing held and the package's guidance, ``fill`` writes the tokens the package's own
    ``_generate_iterative`` writes for the same seed."""
    m, c, p = FakeModel(), cfg(), prompt()
    task = G.task_for(m, "abcdefgh", "hi", p, c)
    for frames in (30, 75):
        task.target_lens = [frames]
        empty = torch.full((C, frames), MASK, dtype=torch.long)
        torch.manual_seed(4)
        theirs = m._generate_iterative(task, c)[0]
        torch.manual_seed(4)
        mine = G.fill(m, task, c, empty)
        assert torch.equal(theirs, mine) and not bool((mine == MASK).any())
    c2 = omni.OmniVoiceGenerationConfig(num_step=8, position_temperature=5.0)       # the package's default sampler noise: same draws
    task.target_lens = [40]
    torch.manual_seed(4)
    theirs = m._generate_iterative(task, c2)[0]
    torch.manual_seed(4)
    assert torch.equal(theirs, G.fill(m, task, c2, torch.full((C, 40), MASK, dtype=torch.long)))


def test_three_row_path_with_equal_pushes_has_the_packages_guidance():
    m, c = FakeModel(), cfg()
    task = G.task_for(m, "abcdefgh", "hi", prompt(), c)
    task.target_lens = [20]
    empty = torch.full((C, 20), MASK, dtype=torch.long)
    first = G.fill(m, task, c, empty, split=(c.guidance_scale, c.guidance_scale))
    assert first.shape == (C, 20) and not bool((first == MASK).any())


def test_fill_keeps_every_held_cell():
    m, c = FakeModel(), cfg()
    task = G.task_for(m, "abcdefgh", "hi", prompt(), c)
    task.target_lens = [30]
    grid = torch.full((C, 30), MASK, dtype=torch.long)
    grid[:, 10:14] = torch.tensor([[0] * 4, [0] * 4])
    for split in (None, (4.0, 2.0), (3.0, 3.0, 1.0)):
        out = G.fill(m, task, c, grid, split, served=prompt())
        assert torch.equal(out[:, 10:14], grid[:, 10:14]) and not bool((out == MASK).any())


def test_voice_push_needs_the_served_prompt():
    m, c = FakeModel(), cfg()
    task = G.task_for(m, "abcdefgh", "hi", prompt(), c)
    task.target_lens = [10]
    with pytest.raises(ValueError):
        G.fill(m, task, c, torch.full((C, 10), MASK, dtype=torch.long), (3.0, 3.0, 1.0))


TEXT = "यह पहला हिस्सा है, यह दूसरा हिस्सा है। और यह तीसरा वाक्य है, यह अंत है।"


@pytest.mark.parametrize("name", list(ARRANGEMENTS))
def test_every_arrangement_runs_and_keeps_the_plan(name):
    m, arr = FakeModel(), ARRANGEMENTS[name]
    plan = P.phrases(T.from_text(TEXT), arr.lang, floor_rate=arr.floor_rate, code_floor=arr.code_floor)
    assert len(plan) == 4
    wave, calls, fallback = G.run(m, voice(), plan, arr, arr.lang, seed=4, cfg=cfg())
    assert wave.dtype == np.float32 and np.isfinite(wave).all() and wave.size > 0 and fallback is None
    if arr.kind == "phrases":
        assert len(calls) == 4
    elif arr.kind == "sentences":
        assert [c["phrases"] for c in calls] == [[0, 1], [2, 3]]
    else:
        assert len(calls) == 1 and calls[0]["phrases"] == [0, 1, 2, 3]
    same = G.run(m, voice(), plan, arr, arr.lang, seed=4, cfg=cfg())[0]
    assert np.array_equal(wave, same)                                       # same seed, same audio


def test_first_call_is_plain_and_later_calls_split_and_carry():
    plan = P.phrases(T.from_text(TEXT), "hi", floor_rate=None)
    _wave, calls = G.sentence_calls(FakeModel(), plan, "hi", prompt(), prompt(), cfg(), ARRANGEMENTS["StW331pkc"], torch.zeros(C, 4, dtype=torch.long))
    assert calls[0]["split"] is None and calls[1]["split"] == [3.0, 3.0, 1.0] and "carried_frames" in calls[1] and "carried_frames" not in calls[0]
    _wave2, calls2 = G.sentence_calls(FakeModel(), plan, "hi", prompt(), prompt(), cfg(), ARRANGEMENTS["S4X42p"], torch.zeros(C, 4, dtype=torch.long))
    assert calls2[0]["split"] is None and calls2[1]["split"] == [4.0, 2.0] and "carried_frames" not in calls2[1]


def test_one_phrase_is_one_plain_call():
    plan = P.phrases(T.from_text("एक छोटा वाक्य है।"), "hi")
    assert len(plan) == 1
    wave, calls, _ = G.run(FakeModel(), voice(), plan, ARRANGEMENTS["S4X42p"], "hi", seed=4, cfg=cfg())
    assert len(calls) == 1 and wave.size > 0


def test_held_silences_are_silent_in_the_output():
    m, _arr = FakeModel(), ARRANGEMENTS["HtW331"]
    plan = P.phrases(T.from_text("यह पहला हिस्सा है, यह दूसरा हिस्सा है।"), "ta")
    assert len(plan) == 2
    budget = [G.phrase_frames(m, prompt(), ph, 25.0) for ph in plan]
    _final, raw, tokens, lay = G.synth(m, plan, "hi", prompt(), cfg(), budget, torch.zeros(C, 4, dtype=torch.long), "full")
    s, e = lay["holds"][0]
    assert e - s == 8 and bool((tokens[:, s:e] == 0).all())
    assert float(np.abs(raw[s * HOP:e * HOP]).max()) == 0.0


def test_over_long_reply_falls_back_to_sentences():
    long_text = " ".join(["यह एक बहुत लंबा वाक्य है, जिसमें कई शब्द हैं, और यह चलता रहता है।"] * 12)
    plan = P.phrases(T.from_text(long_text), "ta")
    _, calls, fallback = G.run(FakeModel(), voice(), plan, ARRANGEMENTS["HtW331"], "ta", seed=4, cfg=cfg())
    assert fallback == "sentences" and len(calls) > 1
