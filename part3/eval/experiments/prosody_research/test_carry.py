"""The ninth stage's eleventh line: the sentence architecture with the last phrase of a call carried into the next
(``infill.by_sentence`` with ``carry=1``), checked with a stand-in for the generator's grid call."""
from types import SimpleNamespace

import numpy as np
import pytest

from eval.experiments.prosody_research import infill as G

HOP, RATE = 960, 24000


def model():
    return SimpleNamespace(sampling_rate=RATE, audio_tokenizer=SimpleNamespace(config=SimpleNamespace(frame_rate=25.0, hop_length=HOP)))


def segments():
    marks = ["minor", "major", "minor", None]
    return [{"text": f"w{k} x{k}", "words": [2 * k, 2 * k + 1], "end_mark": marks[k], "pause_after_s": 0.5 if marks[k] == "major" else 0.3} for k in range(4)]


def fake(calls, silent_region=None):
    """A grid call: every phrase region loud, every hold silent; the tokens of a column are its call number * 1000 +
    its frame, except a prefix, which is kept."""
    def synth(model_, request, prompt, cfg, budget, silence, barred=None, prefix=None):
        lay = G.layout([n for n, _ in budget], [s.get("pause_after_s") or 0.0 for s in request["segments"]][:-1], 25.0, request["grid"]["hold"])
        n = len(calls)
        calls.append({"request": request, "budget": list(budget), "prefix": None if prefix is None else prefix.copy(), "lay": lay})
        tokens = np.tile(np.arange(lay["total"]) + 1000 * n, (8, 1))
        if prefix is not None:
            tokens[:, :prefix.shape[-1]] = prefix
        raw = np.zeros(lay["total"] * HOP, dtype=np.float32)
        t = np.arange(raw.size) / RATE
        for k, (a, b) in enumerate(lay["regions"]):
            if silent_region != (n, k):
                raw[a * HOP:b * HOP] = 0.3 * np.sin(2 * np.pi * 180 * t[a * HOP:b * HOP])
        pieces = [{"text": s["text"], "frames": int(f)} for s, (f, _) in zip(request["segments"], budget)]
        facts = {"frames": lay["total"], "pieces": pieces, "grid": dict(request["grid"], regions=lay["regions"], holds=lay["holds"], held=[])}
        return raw, raw, facts, tokens
    return synth


def run(monkeypatch, grid, silent_region=None):
    calls = []
    monkeypatch.setattr(G, "synth", fake(calls, silent_region))
    monkeypatch.setattr(G, "room_of", lambda m, request, p, c, budget: [(n + 1, f) for n, f in budget] if request["grid"].get("room") else list(budget))
    joined = []
    join = lambda parts, rate, pauses: (joined.append((parts, pauses)), np.concatenate(parts))[1]
    request = {"id": "r", "text": "", "language": "ta", "segments": segments(), "grid": grid}
    budget = [(20, False), (30, False), (25, False), (15, False)]
    _, _, facts = G.by_sentence(model(), request, SimpleNamespace(ref_rms=None), None, budget, None, join)
    return calls, joined, facts


def test_without_carry_every_call_holds_only_its_own_phrases(monkeypatch):
    calls, _joined, facts = run(monkeypatch, {"mode": "sentences", "hold": "short", "source": "own"})
    assert [c["prefix"] for c in calls] == [None, None]
    assert [[s["text"] for s in c["request"]["segments"]] for c in calls] == [["w0 x0", "w1 x1"], ["w2 x2", "w3 x3"]]
    assert [m["phrases"] for m in facts["grid"]["sentences"]] == [[0, 1], [2, 3]]


def test_a_carried_phrase_starts_the_next_call_and_leaves_its_audio(monkeypatch):
    calls, joined, facts = run(monkeypatch, {"mode": "sentences", "hold": "short", "source": "own", "carry": 1, "room": "call"})
    first, second = calls
    assert first["prefix"] is None and "carry" not in first["request"]["grid"] and first["request"]["grid"]["room"] == "call"
    assert first["budget"] == [(20, False), (30, False)]                               # the first call's room is synth's own
    assert [s["text"] for s in second["request"]["segments"]] == ["w1 x1", "w2 x2", "w3 x3"]
    assert second["request"]["text"] == "w1 x1 w2 x2 w3 x3" and "room" not in second["request"]["grid"]
    a, b = first["lay"]["regions"][-1]
    assert second["prefix"].shape == (8, b - a) and (second["prefix"][0] == np.arange(a, b)).all()   # the first call's last phrase, as written
    assert second["budget"] == [(b - a, True), (26, False), (16, False)]               # its own phrases under the room, as without the carry
    start = second["lay"]["regions"][1][0]
    parts, pauses = joined[0]
    assert parts[1].size == (second["lay"]["total"] - start) * HOP                    # cut where its own first phrase starts
    assert pauses == [0.5]
    made = facts["grid"]["sentences"]
    assert made[1]["carried_frames"] == b - a and "carried_frames" not in made[0]
    assert [p["text"] for p in facts["pieces"]] == ["w0 x0", "w1 x1", "w2 x2", "w3 x3"]  # the carried phrase is not counted twice
    assert facts["model_text"] == "w0 x0 w1 x1 || w2 x2 w3 x3"


def test_a_silent_phrase_is_found_among_the_calls_own_phrases(monkeypatch):
    _, _, facts = run(monkeypatch, {"mode": "sentences", "hold": "short", "source": "own", "carry": 1}, silent_region=(1, 2))
    assert [m["unspoken"] for m in facts["grid"]["sentences"]] == [[], [3]]
    _, _, facts = run(monkeypatch, {"mode": "sentences", "hold": "short", "source": "own", "carry": 1}, silent_region=(1, 0))
    assert [m["unspoken"] for m in facts["grid"]["sentences"]] == [[], []]           # a silent carried phrase is not this call's


def test_carry_takes_no_value_but_none_and_one(monkeypatch):
    with pytest.raises(ValueError):
        run(monkeypatch, {"mode": "sentences", "hold": "short", "source": "own", "carry": 2})
