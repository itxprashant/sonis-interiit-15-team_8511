"""The listening pack is blind, paired, private-keyed, and leaves identical clips out."""
import argparse
import json

import numpy as np
import soundfile as sf

from eval.experiments.prosody_research import pack as P
from eval.experiments.prosody_research.test_measure import fake_run


def make(tmp_path):
    (tmp_path / "run").mkdir()
    run, _table = fake_run(tmp_path / "run")
    (run.out / "wav").mkdir()
    for rid in run.tts:
        sf.write(run.out / "wav" / f"{rid}.wav", np.zeros(2400, dtype=np.float32), 24000, subtype="PCM_16")
    args = argparse.Namespace(run=run.out, name="t", left="A", right="C", voice="member_k_pvcmix_ta", rep=0, kinds="fact,control", dest=tmp_path / "packs",
                              note="current handoff against source text")
    P.build(args)
    return run, tmp_path / "packs" / "t"


def test_pack_hides_arms_and_text_of_the_fact_and_keeps_a_private_key(tmp_path):
    _run, dest = make(tmp_path)
    key = json.loads((dest / "private" / "key.json").read_text(encoding="utf-8"))
    page = (dest / "public" / "index.html").read_text(encoding="utf-8")
    assert key["ratings"] == 0 and {t["trial"] for t in key["trials"]} == {"ta01", "ta06"}
    for t in key["trials"]:
        assert {v["arm"] for v in t["versions"]} == {"A", "C"}
        for v in t["versions"]:
            assert (dest / "public" / "audio" / f"{v['code']}.wav").exists()
            assert v["clip"] not in page and v["code"] in page            # the page knows codes, never clip ids or arms
    assert '"arm"' not in page and "member_k" not in page
    assert key["compares"] == "current handoff against source text" and "source text" not in page       # what is compared stays private
    assert "₹2.5 crore" in page                                           # the raw reply is there, hidden until answers are in
    assert "hidden: true" in page and "Answer the questions above first" in page
    assert P.blind("t", "x") == P.blind("t", "x") != P.blind("u", "x")


def test_scoring_counts_preferences_towards_the_right_arm(tmp_path, capsys):
    _run, dest = make(tmp_path)
    key = json.loads((dest / "private" / "key.json").read_text(encoding="utf-8"))
    answers = []
    for n, t in enumerate(key["trials"]):
        codes = [v["code"] for v in t["versions"]]
        right_side = str(1 + [v["arm"] for v in t["versions"]].index("C"))
        answers.append({"item": n, "codes": codes, "heard": ["", ""], "fluent": right_side, "pauses": "same", "same_speaker": ["yes", "yes"], "ratable": "ok", "note": ""})
    path = tmp_path / "answers.json"
    path.write_text(json.dumps({"pack": "t", "who": "x", "answers": answers}), encoding="utf-8")
    capsys.readouterr()
    P.score(argparse.Namespace(pack=dest, answers=[path]))
    out = json.loads(capsys.readouterr().out)
    assert out["listeners"] == 1 and out["fluent"]["mean"] == 1.0 and out["pauses"]["mean"] == 0.0 and out["fluent"]["n"] == 2
