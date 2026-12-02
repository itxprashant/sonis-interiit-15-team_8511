"""bench_native on a synthetic pulled bench folder (what ``MODE=bench`` leaves) and on a stubbed study reader."""
import json

import numpy as np
import pytest

pytest.importorskip("soundfile")
import soundfile as sf

from eval.experiments.prosody_goal import bench_build as BB
from eval.experiments.prosody_goal import bench_native as BN
from eval.experiments.prosody_goal import p_align as P


def folder(tmp_path):
    d = tmp_path / "bench"
    (d / "bench_indicvoices_r_hi").mkdir(parents=True)
    (d / "bench_mucs_hi").mkdir(parents=True)
    (d / "wav").mkdir()
    ok = {"id": "bench_indicvoices_r_hi/f:0:1", "corpus": "indicvoices_r", "lang": "hi", "speaker": "iv:S1", "words": ["a", "b", "c"], "langs": ["hi", "en", "en"],
              "times_a": [[0.1, 0.3], [0.4, 0.6], [0.7, 0.9]], "confidence_a": [0.9, 0.9, 0.9], "silences": [[0.0, 0.1]], "agree_share": 0.9}
    rows = [ok, dict(ok, id="bench_indicvoices_r_hi/f:0:2", error="aligner A: x"), dict(ok, id="bench_indicvoices_r_hi/f:0:3", times_a=[[0.1, 0.3], None, [0.7, 0.9]]),
            dict(ok, id="bench_indicvoices_r_hi/f:0:4"), dict(ok, id="bench_indicvoices_r_hi/f:0:5", agree_share=0.2)]        # :4 has no wav
    (d / "bench_indicvoices_r_hi" / "shard_0000.utterances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "bench_mucs_hi" / "shard_0000.utterances.jsonl").write_text(json.dumps(dict(ok, id="bench_mucs_hi/u1", corpus="mucs", speaker="mucs:777")) + "\n")
    bounds = [{"utt": ok["id"], "index": 0, "strength": "minor", "in_group": False}, {"utt": ok["id"], "index": 1, "strength": "none", "in_group": True}]
    for sub in ("bench_indicvoices_r_hi", "bench_mucs_hi"):
        (d / sub / "shard_0000.boundaries.jsonl").write_text("".join(json.dumps(b) + "\n" for b in bounds) if sub.endswith("r_hi") else "")
    for i in ("bench_indicvoices_r_hi/f:0:1", "bench_indicvoices_r_hi/f:0:2", "bench_indicvoices_r_hi/f:0:3", "bench_indicvoices_r_hi/f:0:5", "bench_mucs_hi/u1"):
        P.write_wav24(d / "wav" / f"{P.safe_id(i)}.wav", (0.1 * np.sin(np.arange(24000) / 10)).astype(np.float32))
    return d


def test_native_clips_from_a_pulled_bench_folder(tmp_path):
    d = folder(tmp_path)
    clips = BN.native_clips(d)
    assert [c["clip_id"] for c in clips] == ["indicvoices_r:bench_indicvoices_r_hi/f:0:1", "indicvoices_r:bench_indicvoices_r_hi/f:0:5", "mucs:bench_mucs_hi/u1"]
    c = clips[0]                                         # error, unaligned word and missing wav rows are dropped
    assert c["stratum"] == "native" and c["lang"] == "hi" and c["speaker"] == "iv:S1" and c["split"] == BB.split_of("iv:S1")
    assert c["wav_path"].endswith("bench_indicvoices_r_hi_f_0_1.wav") and sf.info(c["wav_path"]).samplerate == 24000
    assert [(w["word"], w["start"], w["end"], w["lang"]) for w in c["words"]] == [("a", 0.1, 0.3, "hi"), ("b", 0.4, 0.6, "en"), ("c", 0.7, 0.9, "en")]
    assert [w["mark_after"] for w in c["words"]] == ["minor", "none", "none"] and c["words"][1]["group"] == c["words"][2]["group"] is not None
    assert [x["clip_id"] for x in BN.native_clips(d, min_agree=0.5)] == ["indicvoices_r:bench_indicvoices_r_hi/f:0:1", "mucs:bench_mucs_hi/u1"]
    out = tmp_path / "clips.jsonl"
    BN.write(out, clips)
    assert [json.loads(l)["clip_id"] for l in out.read_text().splitlines()] == [c["clip_id"] for c in clips]


def test_native_clips_feed_bench_build(tmp_path):
    d = folder(tmp_path)
    clips = BN.native_clips(d)[:1]
    clips[0]["silences"] = [[0.0, 0.1]]
    BN.write(tmp_path / "c.jsonl", clips)
    info = BB.build(tmp_path / "c.jsonl", tmp_path / "out", families=(), log=lambda *_: None)
    assert info["clips"] == 1 and info["rows"] == 1                       # the clean 24 kHz twin: every clip reads back as a bench input


def test_tts_clips_pass_the_study_arms_and_voices(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(BB, "from_study_run", lambda out, arms, voices=None, **k: (seen.append((out, arms, voices)),
                        [{"clip_id": f"{out}-{a}", "lang": "hi", "speaker": "v", "stratum": "tts"} for a in arms])[1])
    got = BN.tts_clips(["r1", "r2"])
    assert seen == [("r1", ["HtW331", "StW331pk"], None), ("r2", ["HtW331", "StW331pk"], None)]
    assert [c["clip_id"] for c in got] == ["r1-HtW331", "r1-StW331pk", "r2-HtW331", "r2-StW331pk"]
    BN.tts_clips(["r1"], ["A"], ["member_k_pvcmix_hi"])
    assert seen[-1] == ("r1", ["A"], ["member_k_pvcmix_hi"])
