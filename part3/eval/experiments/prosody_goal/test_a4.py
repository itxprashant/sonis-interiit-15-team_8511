"""A4 router code on synthetic data: the relaxed prompt builder, the router voices, the table, the prompt features, the rule (CPU).

    PYTHONPATH=/tmp/pt:. .venv-l1/bin/python -m pytest eval/experiments/prosody_goal/test_a4.py -q
"""
import csv
import json

import numpy as np
import pytest
from frontend.handoff import delivery

from eval.experiments.prosody_goal import a4_rule as A
from eval.experiments.prosody_goal import a4_voices as AV
from eval.experiments.prosody_goal import design_goal as G
from eval.experiments.prosody_goal import p_manifest as PM
from eval.experiments.prosody_research import design as D

RATE = 24000


# ------------------------------------------------------------------------------------------------------- the builder
def rows_of(speaker, durations, groups=3, scenario="read"):
    return [{"id": f"{speaker}/{i}", "speaker": speaker, "duration": d, "snr": 40.0, "scenario": scenario, "corpus": "indicvoices_r", "lang": "hi",
                 "text": "यह एक छोटा सा वाक्य है जो पढ़ा गया", "src": {"file": f"f{i % 4}.parquet", "row_group": i % groups, "row": i}} for i, d in enumerate(durations)]


def test_router_prompt_takes_utterances_from_any_row_group_in_hash_order():
    rows = rows_of("s", [6.0, 5.5, 7.0, 4.0, 8.0, 9.0, 3.5])           # scattered over files and row groups: no consecutive run exists
    got = PM.router_prompt(rows, "read")
    assert 15.0 <= got["seconds"] <= 25.0 and not got["short"]
    assert len({(r["src"]["file"], r["src"]["row_group"]) for r in got["rows"]}) > 1
    order = [r["id"] for r in sorted(rows, key=lambda r: PM.rank("router", r["id"]))]
    assert [r["id"] for r in got["rows"]] == [i for i in order if i in {r["id"] for r in got["rows"]}]          # hash order
    total = sum(r["duration"] for r in got["rows"]) + PM.ROUTER_GAP_S * (len(got["rows"]) - 1)
    assert got["seconds"] == pytest.approx(total, abs=0.01)
    assert PM.router_prompt(rows, "read") == got                                                               # deterministic


def test_router_prompt_short_and_none():
    short = PM.router_prompt(rows_of("s", [6.0, 7.0]), "read")              # 13.3 s: all that exists, kept and flagged
    assert short["short"] and short["seconds"] == pytest.approx(13.3, abs=0.01)
    assert PM.router_prompt(rows_of("s", [6.0, 3.5]), "read") is None        # 9.8 s: under 10 s
    assert PM.router_prompt(rows_of("s", [10.0, 10.0, 10.0], scenario="spontaneous"), "read") is None
    two = PM.router_prompt(rows_of("s", [12.0, 12.0, 4.0]), "read")          # 12+0.3+12 = 24.3 would pass 20 s: stops at once; never above 25 s
    assert two["seconds"] <= 25.0


# ----------------------------------------------------------------------------------------------- voices and features
def tone(seconds, freq=220.0, amp=0.3):
    t = np.arange(int(seconds * RATE)) / RATE
    return (amp * np.sin(2 * np.pi * freq * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


@pytest.fixture
def p_align(tmp_path):
    root = tmp_path / "p_align"
    (root / "router" / "router_indicvoices_r_hi").mkdir(parents=True)
    (root / "router" / "wav").mkdir()
    (root / "manifest_router").mkdir()
    prompts = {"hi": {"iv:A": {"gender": "F", "seconds": 20.0, "short": False, "ids": ["router_indicvoices_r_hi/a:0:1", "router_indicvoices_r_hi/a:0:2"], "transcripts": ["x", "y"]},
                       "iv:B": {"gender": "M", "seconds": 12.0, "short": True, "ids": ["router_indicvoices_r_hi/b:0:1"], "transcripts": ["z"]},
                       "iv:C": None}}
    (root / "manifest_router" / "router_prompts.json").write_text(json.dumps(prompts))
    utt = []
    for i, secs in (("a:0:1", 8.0), ("a:0:2", 9.0), ("b:0:1", 11.0)):
        uid = f"router_indicvoices_r_hi/{i}"
        AV.write_wav(root / "router" / "wav" / (AV.safe_id(uid) + ".wav"), tone(secs), RATE)
        utt.append({"id": uid, "speaker": "iv:A" if i[0] == "a" else "iv:B", "lang": "hi", "text": "यह एक <pause> वाक्य है {noise} अब पढ़ा गया"})
    (root / "router" / "router_indicvoices_r_hi" / "shard_0000.utterances.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in utt))
    return root


def test_build_registers_router_voices(tmp_path, p_align, monkeypatch):
    out = tmp_path / "voices"
    rep = AV.build(p_align, out)
    reg = json.loads((out / "voices.json").read_text())["voices"]
    assert sorted(reg) == ["rt_hi_1", "rt_hi_2"] and rep["rt_hi_3"]["status"].startswith("no prompt")
    a, _b = reg["rt_hi_1"], reg["rt_hi_2"]
    assert a["seconds"] == pytest.approx(17.3, abs=0.01) and not rep["rt_hi_1"]["short"] and rep["rt_hi_2"]["short"]
    assert "<pause>" not in a["text"] and "{" not in a["text"] and a["text"].count("वाक्य") == 2
    wave, rate = AV.read_wav(out / "router" / "rt_hi_1.wav")
    assert rate == RATE and wave.size / RATE == pytest.approx(17.3, abs=0.01)
    assert np.abs(wave[int(8.05 * RATE):int(8.25 * RATE)]).max() == 0.0                 # the 0.3 s of silence between the two utterances
    assert a["language"] == "hi" and a["role"] == AV.ROLE and a["sha256"] == AV.sha256_of(out / "router" / "rt_hi_1.wav")
    monkeypatch.setenv("A4_VOICES", str(out / "voices.json"))
    AV.install()
    allv = D.voices()
    assert "rt_hi_1" in allv and "member_k_pvcmix_hi" in allv and AV.router_voices("hi") == ["rt_hi_1", "rt_hi_2"]
    assert AV.voice_sets("hi")["held_out"][:3] == list(D.HELD_OUT_SLOW["hi"]) and AV.voice_sets("hi")["held_out"][3:] == ["rt_hi_1", "rt_hi_2"]
    p = AV.voice_path(a, tmp_path / "assets", tmp_path / "code")
    assert p == out.resolve() / "router" / "rt_hi_1.wav"                               # an absolute file ignores the root: job.voice_file finds it


def test_prompt_features_tell_a_slow_voice_from_a_fast_one():
    text = "यह एक छोटा सा वाक्य है जो पढ़ा गया"
    fast = np.concatenate([tone(3.0), np.zeros(int(0.05 * RATE), np.float32), tone(2.0)])
    slow = np.concatenate([tone(3.0), np.zeros(int(0.5 * RATE), np.float32), tone(2.0), np.zeros(int(0.4 * RATE), np.float32), tone(3.0)])
    f, s = AV.prompt_features(fast, RATE, text), AV.prompt_features(slow, RATE, text)
    assert f["pause_share"] == 0.0 and s["pause_share"] == pytest.approx(0.9 / 8.9, abs=0.02) and s["pauses"] == 2
    assert s["seconds_per_weight"] > f["seconds_per_weight"] and s["articulation_rate"] < f["articulation_rate"]
    assert f["weight"] == pytest.approx(__import__("frontend.handoff.backend", fromlist=["x"]).text_weight(
        __import__("frontend.handoff.backend", fromlist=["x"]).add_punctuation(text)), abs=0.01)


# ------------------------------------------------------------------------------------------------------------ table
@pytest.fixture
def registry(tmp_path, monkeypatch):
    voices = {f"rt_{lang}_{k}": {"file": f"/nowhere/rt_{lang}_{k}.wav", "language": lang, "role": AV.ROLE, "root": "voices", "sha256": "0" * 64,
                                     "text": "यह एक वाक्य है" if lang == "hi" else "இது ஒரு வாக்கியம்", "provenance": "test"} for lang in ("hi", "ta") for k in (1, 2, 3, 4, 5, 6)}
    f = tmp_path / "voices.json"
    f.write_text(json.dumps({"voices": voices}, ensure_ascii=False))
    monkeypatch.setenv("A4_VOICES", str(f))
    AV.install()
    return voices


@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_a4_table(lang, registry):
    rows = D.table(f"a4_{lang}_v1")
    voices = G.a4_voices(lang)
    assert len(voices) == 12 and voices[:3] == (D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0], f"fleurs_{lang}") and voices[3:6] == D.HELD_OUT_SLOW[lang]
    cal = [r for r in rows if r["kind"] == "calibration"]
    rep = [r for r in rows if r["kind"] == "reply"]
    assert len(cal) == 12 * 2 * 8 and len(rep) == 30 * 12 * 2
    assert {r["arm"] for r in rep} == {"F", "S"} and {r["rep"] for r in rep} == {0}
    assert {r["voice"] for r in rep} == set(voices)
    s = [r for r in rep if r["arm"] == "S"]
    assert all(r["prompt_edit"] == D.TIGHT for r in s) and all(r["prompt_edit"] is None for r in rep if r["arm"] == "F")
    multi = [r for r in s if r["segments"]]
    assert multi and all(r["grid"]["split"] == {"text": 3.0, "prompt": 3.0, "voice": 1.0, "voice_from": "served"} for r in multi)
    assert all("planned_cuts" in r for r in rep)
    f_multi = [r for r in rep if r["arm"] == "F" and r["segments"]]
    assert any(r["planned_cuts"] for r in f_multi) and all(r["planned_cuts"] == [] for r in rep if not r["segments"])
    first = D._cases(f"{lang}_a1")[:30]
    assert {r["case"] for r in rep} == {c["id"] for c in first} and all(c["kind"] in ("fact", "control") for c in first)
    assert D.table(f"a4_{lang}_v1") == rows                                                  # deterministic
    est = G.a4_estimate(rows, lang)
    assert est["clips"] == len(cal) + len(rep) and 0.5 < est["wall_hours"] < 8


def test_a4_table_needs_the_registry(monkeypatch):
    monkeypatch.delenv("A4_VOICES", raising=False)
    AV.install()
    with pytest.raises(FileNotFoundError):
        D.table("a4_hi_v1")


# ------------------------------------------------------------------------------------------------------------- rule
def make_run(tmp_path, voices, slow_better, cases=40, name="run"):
    """A measured run with arms F and S: ``slow_better[voice]`` in {"slow", "fast", "either"} sets which path hears more facts (3 of 4 vs 4 of 4 facts, 1 reply in 2)."""
    out = tmp_path / name
    (out / "measures").mkdir(parents=True)
    reqs, clips, bounds, asr = [], [], [], []
    for v in voices:
        for c in range(cases):
            for arm in ("F", "S"):
                rid = f"c{c:03d}.{arm}.{v}.r0"
                lose = (arm == "F" and slow_better[v] == "slow") or (arm == "S" and slow_better[v] == "fast")
                heard = 3 if lose and c % 2 == 0 else 4
                if slow_better[v] == "either":                                              # each path loses a fact on half of the even replies, different ones
                    heard = 3 if c % 4 == (0 if arm == "S" else 2) else 4
                reqs.append({"id": rid, "kind": "reply", "arm": arm, "voice": v, "case": f"c{c:03d}", "rep": 0, "planned_cuts": [2]})
                clips.append({"id": rid, "clip": rid, "arm": arm, "voice": v, "case": f"c{c:03d}", "rep": 0, "generation_seconds": 2.0, "first_audio_seconds": 1.0})
                asr.append({"id": rid, "arm": arm, "voice": v, "case": f"c{c:03d}", "rep": 0, "facts": 4, "facts_heard": heard})
                bounds.append({"id": rid, "arm": arm, "voice": v, "case": f"c{c:03d}", "rep": 0, "index": 2, "cls": "plain", "sure": "True", "pause": "True"})      # planned: not counted
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    for nm, rows in (("clips", clips), ("boundaries", bounds), ("asr", asr)):
        with open(out / "measures" / f"{nm}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
    return out


def feats(spw, which, pause=0.1, artic=5.0):
    return {"seconds_per_weight": spw, "pause_share": pause, "articulation_rate": artic, "set": which}


DEV = {"d_fast": feats(0.040, "dev"), "d_slow": feats(0.062, "dev"), "d_ctrl": feats(0.045, "dev")}
HELD = {"h1": feats(0.070, "held_out"), "h2": feats(0.058, "held_out"), "h3": feats(0.066, "held_out"), "h4": feats(0.041, "held_out"),
        "h5": feats(0.043, "held_out"), "h6": feats(0.050, "held_out")}


def test_labels_use_facts_and_unplanned_pauses(tmp_path):
    truth = {"d_fast": "fast", "d_slow": "slow", "d_ctrl": "either"}
    run = A.R.Run(make_run(tmp_path, list(truth), truth))
    lab = A.labels(run, "hi")
    assert {v: lab[v]["label"] for v in truth} == {"d_fast": "fast", "d_slow": "slow", "d_ctrl": "either"}
    assert lab["d_slow"]["summary"]["lo"] > 0 and lab["d_fast"]["summary"]["hi"] < 0 and lab["d_ctrl"]["summary"]["lo"] <= 0 <= lab["d_ctrl"]["summary"]["hi"]
    t = A.R.tables(run)
    assert set(A.reply_diffs(t, "d_slow").values()) == {0.0, 0.25}                      # planned cut at index 2 never counts as unplanned


def test_unplanned_pauses_weigh_a_tenth_of_a_fact_share(tmp_path):
    truth = {"v": "either"}
    out = make_run(tmp_path, ["v"], truth, cases=32)
    rows = list(csv.DictReader(open(out / "measures" / "boundaries.csv")))  # noqa: SIM115 - handle lifetime kept as written
    extra = [dict(r, index="9", id=r["id"]) for r in rows if r["arm"] == "S"]            # one unplanned pause in every S reply
    with open(out / "measures" / "boundaries.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows + extra)
    d = A.reply_diffs(A.R.tables(A.R.Run(out)), "v")
    assert statistics_mean(d) == pytest.approx(-0.1, abs=1e-9)                 # facts cancel over the 32 replies; each S reply loses 1 / 10
    assert A.label_of(A.M.bootstrap(list(d.values()), "t")) == "fast"


def statistics_mean(d):
    return sum(d.values()) / len(d)


def test_choose_prefers_the_simplest_feature_and_the_widest_gap():
    dev = {"a": {"label": "fast", "features": feats(0.040, "dev", pause=0.3, artic=6.0)}, "b": {"label": "slow", "features": feats(0.062, "dev", pause=0.1, artic=4.0)},
           "c": {"label": "fast", "features": feats(0.045, "dev", pause=0.35, artic=5.5)}}
    r = A.choose(dev)
    assert r["feature"] == "seconds_per_weight" and r["correct"] == 3 and not r["constant"]
    assert r["threshold"] == pytest.approx((0.045 + 0.062) / 2)                           # the gap between 0.045 and 0.062, its midpoint
    only_pause = {"a": {"label": "fast", "features": feats(0.050, "dev", pause=0.05)}, "b": {"label": "slow", "features": feats(0.040, "dev", pause=0.30)}}
    r2 = A.choose(only_pause)
    assert r2["feature"] == "pause_share" and r2["correct"] == 2                          # seconds/weight gets 0 or 1 of 2; pause share gets both
    assert A.choose({"a": {"label": "either", "features": feats(0.05, "dev")}}) is None
    same = {"a": {"label": "slow", "features": feats(0.05, "dev")}, "b": {"label": "slow", "features": feats(0.06, "dev")}}
    assert A.choose(same)["constant"] is True


def test_articulation_rate_slow_side_is_low():
    assert A.says_slow(4.0, "articulation_rate", 4.5) and not A.says_slow(5.0, "articulation_rate", 4.5)
    assert A.says_slow(0.07, "seconds_per_weight", 0.05) and A.says_slow(0.2, "pause_share", 0.1)


def lab_of(truth):
    return {v: {"label": l, "summary": {"n": 40, "mean": 0.0, "lo": -1.0, "hi": 1.0}} for v, l in truth.items()}


def test_decide_pass():
    truth = {"d_fast": "fast", "d_slow": "slow", "d_ctrl": "fast", "h1": "slow", "h2": "slow", "h3": "slow", "h4": "fast", "h5": "fast", "h6": "either"}
    res = A.decide("hi", lab_of(truth), {**DEV, **HELD})
    assert res["rule"]["feature"] == "seconds_per_weight" and 0.045 < res["rule"]["threshold"] < 0.062
    h = res["held_out"]
    assert h["verdict"] == "PASS" and h["correct"] == 5 and h["wrong"] == 0 and h["constants"] == {"always_fast": 2, "always_slow": 3} and h["either"] == 1


def test_decide_one_wrong_is_allowed_but_must_beat_the_constant():
    truth = {"d_fast": "fast", "d_slow": "slow", "d_ctrl": "fast", "h1": "slow", "h2": "fast", "h3": "slow", "h4": "fast", "h5": "slow", "h6": "slow"}    # h2 (0.058) wrong
    res = A.decide("hi", lab_of(truth), {**DEV, **HELD})
    h = res["held_out"]
    assert h["wrong"] >= 1 and (h["verdict"], h["correct"] > h["better_constant"]) in (("PASS", True), ("FAIL", False))
    truth2 = dict(truth, h1="fast", h3="fast")                                                      # two wrong: FAIL; also fewer than 3 slow-labelled
    res2 = A.decide("hi", lab_of(truth2), {**DEV, **HELD})
    assert res2["held_out"]["verdict"] in ("FAIL", "NOT TESTABLE")


def test_not_testable_under_three_slow_labelled_held_out_voices():
    truth = {"d_fast": "fast", "d_slow": "slow", "d_ctrl": "fast", "h1": "slow", "h2": "slow", "h3": "either", "h4": "fast", "h5": "fast", "h6": "fast"}
    res = A.decide("ta", lab_of(truth), {**DEV, **HELD})
    assert res["verdict"] == "NOT TESTABLE" and "2 slow-labelled" in res["reason"]


def test_fail_when_the_router_is_no_better_than_a_constant():
    truth = {"d_fast": "fast", "d_slow": "slow", "d_ctrl": "fast", "h1": "slow", "h2": "slow", "h3": "slow", "h4": "slow", "h5": "slow", "h6": "slow"}   # all slow: constant slow is right 6 of 6
    res = A.decide("hi", lab_of(truth), {**DEV, **HELD})
    assert res["verdict"] == "FAIL" and "better constant" in res["reason"]


def test_run_end_to_end_and_verdict_lines(tmp_path):
    truth = {"d_fast": "fast", "d_slow": "slow", "d_ctrl": "fast", "h1": "slow", "h2": "slow", "h3": "slow", "h4": "fast", "h5": "fast", "h6": "fast"}
    out = make_run(tmp_path, list(truth), truth)
    res = A.run({"hi": out}, {"hi": {**DEV, **HELD}})
    r = res["hi"]
    assert {v: d["label"] for v, d in r["labels"].items()} == truth and r["verdict"] == "PASS"
    lines = A.verdict_lines(res)
    assert lines[0].startswith("A4 hi: PASS: seconds_per_weight >= ") and "wire `delivery.ROUTER_RULE` for these languages" in lines[-1]
    md = A.markdown(res)
    assert "| h1 | held_out |" in md and "## hi: PASS" in md
    json.dumps(res)                                                                             # serialisable
    none = A.verdict_lines({"ta": {"verdict": "NOT TESTABLE", "rule": None, "reason": "x"}})
    assert none[-1].endswith("not wired")


def test_router_selection_function_is_off_by_default():
    assert delivery.ROUTER_RULE is None and delivery.select_path({"seconds_per_weight": 1.0}, "hi") == "fast"
