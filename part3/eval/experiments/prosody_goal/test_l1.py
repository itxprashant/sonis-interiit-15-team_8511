"""L1: the length model, its fit on synthetic tables, the table, the study job's hook and the rule (CPU).

    PYTHONPATH=/tmp/pt:. .venv-l1/bin/python -m pytest eval/experiments/prosody_goal/test_l1.py -q
"""
import json
import math
import random
from collections import defaultdict
from types import SimpleNamespace

import pytest
from frontend.handoff import backend as B

from eval.experiments.prosody_goal import design_goal as G
from eval.experiments.prosody_goal import l1_fit as FIT
from eval.experiments.prosody_goal import l1_length as L
from eval.experiments.prosody_goal import l1_rule as RULE
from eval.experiments.prosody_research import design as D

TRUE = {"const": 0.4, "log_spw": 3.0, "log_prompt_spw": 0.5, "ta": -0.2, "MONEY": -0.5, "DATETIME": -0.3, "ID": -1.2}


def synthetic_rows(n=3000, seed=4):
    """Phrases whose outcome follows TRUE exactly (drawn at random): the fit must find it."""
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        lang = rnd.choice(["hi", "ta"])
        classes = rnd.choice([[], ["MONEY"], ["DATETIME"], ["ID"], ["MONEY", "DATETIME"]])
        spw = rnd.uniform(0.07, 0.11)
        x = math.log(rnd.uniform(0.03, 0.45))
        z = TRUE["const"] + TRUE["log_spw"] * (x + 2.9) + TRUE["log_prompt_spw"] * (math.log(spw) + 2.4) + (TRUE["ta"] if lang == "ta" else 0) + sum(TRUE[c] for c in classes)
        rows.append({"run": f"prosody_{lang}_run{i % 5}_01", "family": f"run{i % 5}", "voice": f"v{i % 4}", "lang": lang, "case": f"c{i % 40}", "arm": "F", "rep": 0, "phrase": 0,
                         "frames": 100, "weight": 30.0, "classes": classes, "has_facts": bool(classes), "heard": int(rnd.random() < 1 / (1 + math.exp(-z))),
                         "log_spw": x, "log_prompt_spw": math.log(spw), "prompt_spw": spw})
    return rows


@pytest.fixture(scope="module")
def fitted():
    rows = synthetic_rows()
    return rows, FIT.fit_sufficient(rows)


def test_logistic_is_deterministic_and_recovers_the_effects(fitted):
    rows, fit = fitted
    again = FIT.fit_sufficient(rows)
    assert fit["coef"] == again["coef"] and fit["usable"]
    c = fit["coef"]
    assert 2.4 < c["log_spw"] < 3.6                                  # frames per unit weight matter, in the true direction
    assert c["ID"] < c["MONEY"] < 0.5 and c["ID"] < c["DATETIME"]    # an ID needs more than money or a date
    assert c["ta"] < 0.1


def test_unusable_when_frames_do_not_help_or_too_few():
    rows = synthetic_rows(120)
    assert not FIT.fit_sufficient(rows)["usable"]                    # fewer than 200 phrases
    flat = [dict(r, heard=int(i % 2 == 0)) for i, r in enumerate(synthetic_rows(400))]
    flat = [dict(r, log_spw=r["log_spw"] - 0.5 * r["heard"]) for r in flat]    # more frames go with a miss
    fit = FIT.fit_sufficient(flat)
    assert not fit["usable"] and "do not raise" in fit["why"]
    model = {"sufficient": fit}
    assert L.sufficient_seconds(model, "आपके घर", ["ID"], 0.09, "hi") == 0.0     # an unusable fit gives no sufficient length


def model_from(fit, natural=None):
    nat = natural or {"coef": {"const": 0.0, "syl_native": 1.0, "syl_latin": 1.2, "words": 0.0, "end_minor": 0.5, "end_major": 1.0}}
    return {"sufficient": fit, "natural": {"hi": nat, "ta": nat}}


def test_sufficient_seconds_hits_the_target_probability_and_orders_the_classes(fitted):
    _rows, fit = fitted
    model, text, spw = model_from(fit), "आपके घर की T V को दीवार पर लगाने का खर्चा", 0.09
    c = fit["center"]
    sec = {k: L.sufficient_seconds(model, text, k, spw, "hi") for k in ((), ("MONEY",), ("ID",), ("MONEY", "DATETIME"))}
    assert sec[("ID",)] > sec[("MONEY",)] > 0 and sec[()] > 0
    for classes, s in sec.items():                                   # round trip through the logistic
        x = math.log(s / B.text_weight(text))
        lo, hi = fit["support"]["log_spw"]
        if lo < x < hi:
            z = (fit["coef"]["const"] + fit["coef"]["log_spw"] * (x - c["log_spw"]) + fit["coef"]["log_prompt_spw"] * (math.log(spw) - c["log_prompt_spw"])
                 + sum(fit["coef"][k] for k in classes))
            assert 1 / (1 + math.exp(-z)) == pytest.approx(0.95, abs=1e-6)
    assert L.sufficient_seconds(model, text, ["PHONE"], spw, "hi") == sec[("ID",)]       # PHONE is ID
    lo, hi = fit["support"]["log_spw"]
    far = L.sufficient_seconds(model, text, ["ID"], 0.9, "hi")
    assert far <= B.text_weight(text) * math.exp(hi) + 1e-9           # never extrapolated beyond what the fit saw


def test_seconds_for_is_the_max_of_the_two_and_the_natural_part_follows_the_prompt_rate(fitted):
    _, fit = fitted
    model, text = model_from(fit), "technician सोलह जून दो हज़ार सत्ताईस को आएगा;"
    suff, nat, chosen = L.seconds_for(text, ["DATETIME"], 0.09, 5.0, "hi", model)
    assert chosen == max(suff, nat) and suff > 0 and nat > 0
    slow = L.seconds_for(text, ["DATETIME"], 0.09, 3.5, "hi", model)
    assert slow[1] > nat and slow[0] == suff                          # a slower prompt: more natural seconds, the sufficient part unchanged
    assert nat == pytest.approx((B.syllables("technician") * 1.2 + sum(B.syllables(w) for w in text.split()[1:]) + 0.5) / 5.0 + L.EDGE_S, rel=1e-6)
    none = dict(model, sufficient={"usable": False})
    assert L.seconds_for(text, [], 0.09, 5.0, "hi", none)[0] == 0.0 and L.seconds_for(text, [], 0.09, 5.0, "hi", none)[2] == pytest.approx(nat)


def test_phrase_features():
    f = L.phrase_features("technician सोलह जून,")
    assert f["syl_latin"] == B.syllables("technician") and f["syl_native"] == B.syllables("सोलह") + B.syllables("जून")
    assert f["words"] == 3 and f["end_minor"] == 1 and f["end_major"] == 0
    assert L.phrase_features("आएगा।")["end_major"] == 1 and L.phrase_features("आएगा")["end_minor"] == 0


# ------------------------------------------------------------------------------------------------------- the natural fit
def utterance(rate=5.0, text="आपके घर की, T V को दीवार पर, लगाने का खर्चा।", speaker="s1"):
    toks = text.split()
    words = [t.strip(",।") for t in toks]
    t, times = 0.3, []
    for w in words:
        d = B.syllables(w) / rate
        times.append([round(t, 3), round(t + d, 3)])
        t += d + (0.3 if w != words[-1] and toks[len(times) - 1].endswith(",") else 0.02)
    sil = [[0.0, 0.3]] + [[times[i][1], times[i + 1][0]] for i in range(len(times) - 1) if times[i + 1][0] - times[i][1] >= 0.15]
    return {"id": "u", "lang": "hi", "speaker": speaker, "text": text, "words": words, "times_a": times, "confidence_a": [0.9] * len(words), "silences": sil,
                "seconds": round(t + 0.3, 3), "articulation_rate": rate, "flags": {}, "mms_cer": 0.05}


def test_utterance_phrases_cut_at_marks_and_take_pauses_out():
    u = utterance()
    ps = FIT.utterance_phrases(u)
    assert [p["text"] for p in ps] == ["आपके घर की,", "T V को दीवार पर,", "लगाने का खर्चा।"]
    for p in ps:
        syl = sum(B.syllables(w) for w in p["text"].split())
        assert p["y"] == pytest.approx(syl, rel=0.1)                 # at the speaker's own rate, pauses out: about one syllable-equivalent per syllable
    assert FIT.utterance_phrases(dict(u, words=u["words"][:-1])) == []                          # text and words disagree: skipped
    assert FIT.utterance_phrases(dict(u, confidence_a=[0.9] * 5 + [0.01] + [0.9] * (len(u["words"]) - 6)))[0]["text"] == "आपके घर की,"


def test_natural_fit_recovers_the_coefficients_and_drops_reserved_speakers(tmp_path):
    rnd = random.Random(4)
    words = ["आपके", "घर", "की", "दीवार", "पर", "लगाने", "का", "खर्चा", "technician", "bracket", "approval", "तीन", "हज़ार"]
    rows = []
    for i in range(600):
        text = " ".join(rnd.choice(words) for _ in range(rnd.randint(2, 7))) + rnd.choice(["", ",", "।"])
        f = L.phrase_features(text)
        y = 0.3 + 1.0 * f["syl_native"] + 1.5 * f["syl_latin"] + 0.4 * f["end_major"] + rnd.gauss(0, 0.05)
        rows.append({"corpus": "c", "speaker": f"s{i % 25}", "y": y, "speech": y / 5, "artic": 5.0, "x": [f[k] for k in L.NATURAL_FEATURES]})
    fit = FIT.fit_natural(rows)
    assert fit["coef"]["syl_native"] == pytest.approx(1.0, abs=0.08) and fit["coef"]["syl_latin"] == pytest.approx(1.5, abs=0.08)
    assert fit["r2"] > 0.95 and fit["speaker_holdout"]["r2"] > 0.9
    shard = tmp_path / "set_hi"
    shard.mkdir()
    (shard / "shard_0000.utterances.jsonl").write_text("\n".join(json.dumps(utterance(speaker=s)) for s in ("keep", "iv:reserved", "keep")), encoding="utf-8")
    got, stats = FIT.natural_rows(tmp_path, {"iv:reserved"})
    assert stats["reserved speaker, left out"] == 1 and {r["speaker"] for r in got["hi"]} == {"keep"} and len(got["hi"]) == 6


# ---------------------------------------------------------------------------------------- the study's runs -> phrases
def fake_run(tmp_path, held_voice=False, set_name="hi_v3", heard="सौ रुपये", repeat_clip=False):
    """A one-reply run of a three-phrase plan: a fact in phrase 1, plain words around it; the recogniser heard ``heard``."""
    out = tmp_path / "prosody_hi_fake_01" / "out"
    out.mkdir(parents=True)
    words = ["आपके", "घर", "की", "फ़ीस", "तीन", "सौ", "रुपये", "है", "जाँच", "कल", "होगी"]
    fact = {"cls": "MONEY", "surface": "₹300", "value": {}, "forbidden": [], "readings": ["तीन सौ रुपये"]}
    case = {"id": "c1", "kind": "fact", "pair": "hi-en", "words": words, "facts": [fact], "raw": "x", "boundaries": [{"left": i, "right": i + 1, "glued": False, "mark": "none"} for i in range(10)],
                "groups": [{"tokens": [4, 5, 6], "words": words[4:7], "kind": "fact"}]}
    segs = [{"text": "आपके घर की फ़ीस", "words": [0, 3]}, {"text": "तीन सौ रुपये है,", "words": [4, 7]}, {"text": "जाँच कल होगी।", "words": [8, 10]}]
    voice = "v3_gu_female_en_hi" if held_voice else "member_k_pvcmix_hi"
    req = {"id": "c1.F.v.r0", "kind": "reply", "arm": "F", "voice": voice, "language": "hi", "rep": 0, "case": "c1", "cases": set_name, "segments": segs}
    pieces = [{"text": s["text"], "frames": f} for s, f in zip(segs, (60, 70, 40))]
    tts = {"id": req["id"], "pieces": pieces, "prompt": voice, "wav_sha256": "abc", "segmented": True, "frames": 170}
    asr = {"id": req["id"], "text": "आपके घर की फ़ीस तीन " + heard + " है जाँच कल होगी"}
    (out / "cases.json").write_text(json.dumps({"c1": case}), encoding="utf-8")
    (out / "requests.jsonl").write_text(json.dumps(req) + "\n", encoding="utf-8")
    (out / "tts.jsonl").write_text(json.dumps(tts) + "\n", encoding="utf-8")
    (out / "asr.jsonl").write_text(json.dumps(asr, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "bind.json").write_text(json.dumps({"voices": {voice: {"seconds_per_weight": 0.09}}}), encoding="utf-8")
    return tmp_path


def test_fact_goes_to_the_phrase_that_says_it_and_plain_phrases_get_a_recall_outcome(tmp_path):
    runs = fake_run(tmp_path)
    rows, info = FIT.collect(runs, set())
    assert [r["classes"] for r in rows] == [[], ["MONEY"], []] and [r["has_facts"] for r in rows] == [False, True, False]
    assert [r["heard"] for r in rows] == [1, 1, 1]
    assert rows[1]["log_spw"] == pytest.approx(math.log(70 / 25 / B.text_weight("तीन सौ रुपये है,")))
    assert rows[1]["log_prompt_spw"] == pytest.approx(math.log(0.09)) and info["phrases_by_run"] == {"prosody_hi_fake_01": 3}


def test_a_missed_fact_marks_only_its_own_phrase(tmp_path):
    rows, _ = FIT.collect(fake_run(tmp_path, heard="सौ"), set())
    assert [r["heard"] for r in rows][1] == 0 and rows[0]["heard"] == 1 and rows[2]["heard"] == 1


def test_held_out_voices_and_later_sets_are_left_out(tmp_path):
    rows, info = FIT.collect(fake_run(tmp_path / "a", held_voice=True), {"v3_gu_female_en_hi"})
    assert rows == [] and info["counts"]["held-out voice, left out"] == 1
    rows, info = FIT.collect(fake_run(tmp_path / "b", set_name="hi_v16"), set())
    assert rows == [] and info["counts"]["reply set not v1-v14, left out"] == 1
    assert {"v3_gu_female_en_hi", "v3_gu_male_en_hi", "v3_bn_male_bn_hi"} <= set(FIT.HELD_OUT_VOICES["hi"]) and FIT.HELD_OUT_VOICES == {k: D.HELD_OUT_SLOW[k] for k in ("ta", "hi")}


def test_a_clip_seen_in_two_runs_counts_once(tmp_path):
    fake_run(tmp_path)
    twin = tmp_path / "prosody_hi_fake_02"
    (tmp_path / "prosody_hi_fake_01").rename(twin) if False else None
    import shutil
    shutil.copytree(tmp_path / "prosody_hi_fake_01", twin)
    rows, info = FIT.collect(tmp_path, set())
    assert len(rows) == 3 and info["counts"]["same clip as an earlier run"] == 1
    assert FIT.family("prosody_hi_confirm_02a") == "confirm" and FIT.family("prosody_spk_07") == "spk" and FIT.family("prosody_ta_served_replicate_01") == "served_replicate"


def test_build_reports_held_out_run_families():
    rows = synthetic_rows(1500)
    model, report = FIT.build(rows, {}, {}, {}, bootstrap=0)
    assert model["sufficient"]["usable"] and set(report["sufficient"]["held_out_run_family"]) == {f"run{i}" for i in range(5)}
    pooled = report["sufficient"]["held_out_pooled"]
    assert pooled["auc"] > 0.6 and report["sufficient"]["n_phrases"] == 1500
    assert FIT.markdown(model, report).startswith("# L1 fit")
    assert json.loads(json.dumps(model))["held_out_voices"] and model["seed"] == 4


# ------------------------------------------------------------------------------------------------------------- the table
@pytest.fixture(scope="module")
def tables(fitted):
    import os
    os.environ["L1_REPS"], os.environ["L1_LIMIT"] = "2", "6"
    try:
        return {lang: D.table(f"l1_{lang}_v1") for lang in ("hi", "ta")}
    finally:
        del os.environ["L1_REPS"], os.environ["L1_LIMIT"]


@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_table_arms_voices_and_one_seed_per_cell(tables, lang):
    rows = tables[lang]
    replies = [r for r in rows if r["kind"] == "reply"]
    arms = {"hi": {"A", "F", "L"}, "ta": {"A", "F", "L", "Fj"}}[lang]
    assert {r["arm"] for r in replies} == arms
    assert {r["voice"] for r in replies} == {D.PART2_VOICE[lang], *D.HELD_OUT_SLOW[lang]}
    assert {r["cases"] for r in replies} == {f"{lang}_v19"} and {r["rep"] for r in replies} == {0, 1}
    assert len({r["seed"] for r in replies if r["case"] == replies[0]["case"] and r["voice"] == replies[0]["voice"] and r["rep"] == 0}) == 1
    cal = [r for r in rows if r["kind"] == "calibration"]
    assert {r["voice"] for r in cal} == {D.PART2_VOICE[lang], *D.HELD_OUT_SLOW[lang]} and len(cal) == 8 * 4


@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_l_is_f_with_only_the_length_source_changed(tables, lang):
    rows = {(r["case"], r["voice"], r["rep"], r["arm"]): r for r in tables[lang] if r["kind"] == "reply"}
    n = 0
    for (case, voice, rep, arm), f in rows.items():
        if arm != "F":
            continue
        l1 = rows[(case, voice, rep, "L")]
        assert l1["text"] == f["text"] and l1["seed"] == f["seed"] and l1["planned_cuts"] == f["planned_cuts"] and l1["id"] != f["id"]
        if f["segments"]:
            assert len(l1["segments"]) == len(f["segments"])
            for a, b in zip(f["segments"], l1["segments"]):
                assert {k: v for k, v in b.items() if k != "l1"} == {k: v for k, v in a.items() if k not in ("min_seconds", "max_seconds", "max_rate", "syllables")}
                assert b["l1"]["lang"] == lang and set(b["l1"]["classes"]) <= set(L.CLASSES)
                assert "min_seconds" not in b                                   # no fixed floor under the length model
                n += 1
        else:                                                                   # a plan of one phrase is one whole-reply call, and still L1's
            assert l1["l1"]["lang"] == lang and not l1.get("min_seconds") and l1["same_as"] != f["id"] if "same_as" in l1 else True
    assert n > 0
    if lang == "hi":
        assert any(s.get("min_seconds") for r in tables[lang] if r["arm"] == "F" and r["segments"] for s in r["segments"])       # Hindi's F has the study's floor
    else:
        assert not any(s.get("min_seconds") for r in tables[lang] if r["arm"] == "F" and r["segments"] for s in r["segments"])   # Tamil's carried plan has none
        assert any(s.get("min_seconds") for r in tables[lang] if r["arm"] == "Fj" and r["segments"] for s in r["segments"])


def test_classes_come_from_the_tagger_and_calibrations_are_not_arms(tables):
    h = G.C.handoff(D._cases("hi_v19")[0])
    rows = D.carried_plan(h, "hi")
    cls = G.phrase_classes(h, rows)
    assert any("MONEY" in c for c in cls) and any("DATETIME" in c for c in cls) and "MONEY" in cls[0] and cls[1] == ("DATETIME",)
    l1_rows = [r for r in tables["hi"] if r["arm"] == "L" and r["segments"]]
    assert any(s["l1"]["classes"] for r in l1_rows for s in r["segments"])


def test_table_is_deterministic_and_dedup_keeps_l_apart_from_f(tables):
    again = G.l1("hi")
    assert D.digest(again) == D.digest(G.l1("hi"))
    ids = {r["id"] for r in tables["ta"]}
    assert len(ids) == len(tables["ta"])
    same = [r for r in tables["ta"] if r.get("same_as") and r["arm"] == "L"]
    assert not [r for r in same if r["same_as"].split(".")[1] == "F"]           # L is never filed as F's clip: its length source differs


# ----------------------------------------------------------------------------------------------------- the study job's hook
class FakeTokens:
    def __init__(self, n):
        self.n = n

    def size(self, dim):
        return self.n


def test_the_job_hook_gives_l1_seconds_and_the_floor_still_works(tmp_path, fitted, monkeypatch):
    _, fit = fitted
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model_from(fit)), encoding="utf-8")
    monkeypatch.setenv("L1_MODEL", str(path))
    L.load.cache_clear()
    from eval.experiments.prosody_research import job as J
    prompt = SimpleNamespace(ref_audio_tokens=FakeTokens(500), ref_text="आपके घर की फ़ीस तीन सौ रुपये है, " * 3)
    seg = {"text": "तीन सौ रुपये है,", "l1": {"classes": ["MONEY"], "lang": "hi"}}
    seconds, forced = J.phrase_seconds(object(), prompt, seg, 25.0, voice_rate=4.2)
    spw = 500 / 25.0 / B.text_weight(prompt.ref_text)
    assert forced and seconds == pytest.approx(L.seconds_for(seg["text"], ["MONEY"], spw, 4.2, "hi", json.loads(path.read_text()))[2])
    assert J.needs_voice_rate({"segments": [seg]}) and J.needs_voice_rate({"segments": None, "l1": seg["l1"]}) and not J.needs_voice_rate({"segments": [{"text": "x"}]})
    with pytest.raises(ValueError):
        J.phrase_seconds(object(), prompt, seg, 25.0, voice_rate=None)
    whole = {"text": seg["text"], "l1": seg["l1"], "segments": None, "min_seconds": None, "max_seconds": None, "max_rate": None, "syllables": None, "speed": None, "extra_seconds": None,
                 "match_segments": None, "match_prompt": None}
    assert J.requested_duration(object(), whole, prompt, 25.0, 4.2) == pytest.approx(seconds)
    L.load.cache_clear()


# ------------------------------------------------------------------------------------------------------------- the rule
def toy(voice="v", n=30, facts_l=1.0, facts_f=0.9, second_l=0.9, second_f=0.9, codes_l=0.9, codes_f=0.7, unp_l=1.0, unp_f=1.0, noise=0.05):
    t = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    rnd = random.Random(4)
    for i in range(n):
        for rep in range(3):
            shared = [rnd.gauss(0, noise) for _ in range(3)]                  # the same draw in both arms: a tie stays a tie
            for arm, fa, se, co, un in (("F", facts_f, second_f, codes_f, unp_f), ("L", facts_l, second_l, codes_l, unp_l), ("A", 0.8, 0.8, 0.5, 2.0)):
                k = (arm, voice)
                t[k]["facts"][f"c{i}"][rep] = min(1.0, max(0.0, fa + shared[0]))
                t[k]["second"][f"c{i}"][rep] = min(1.0, max(0.0, se + shared[1]))
                t[k]["codes"][f"c{i}"][rep] = min(1.0, max(0.0, co + shared[2]))
                t[k]["unplanned"][f"c{i}"][rep] = un + shared[0]
                t[k]["clip"][f"c{i}"][rep] = f"{arm}{i}{rep}"
    return t


def test_a_voice_passes_when_facts_hold_second_holds_and_a_gain_shows():
    c = RULE.criteria(toy(), "v")
    assert c["facts"]["holds"] and c["second"]["holds"] and c["codes"]["holds"] and not c["unplanned"]["holds"] and c["gain"]["by"] == ["codes exact"]
    assert RULE.voice_status(c) == "PASS"


def test_each_requirement_can_fail_the_voice():
    assert RULE.voice_status(RULE.criteria(toy(facts_l=0.8), "v")) == "FAIL"                               # facts lower than F
    assert RULE.voice_status(RULE.criteria(toy(second_l=0.8), "v")) == "FAIL"                              # not non-inferior under Whisper
    assert RULE.voice_status(RULE.criteria(toy(codes_l=0.7), "v")) == "FAIL"                               # no gain at all (a tie is not promoted)
    assert RULE.voice_status(RULE.criteria(toy(codes_l=0.7, unp_l=0.4), "v")) == "PASS"                    # unplanned pauses instead of codes
    assert RULE.voice_status(RULE.criteria(toy(facts_l=0.9, facts_f=0.9, noise=0.0), "v")) in ("PASS", "FAIL")
    c = RULE.criteria(toy(), "v", have_second=False)
    assert c["second"]["holds"] is None and RULE.voice_status(c) == "NOT RUN"                              # missing transcripts are not a pass
    assert RULE.criteria(toy(), "v")["facts"]["lo"] > 0


def test_second_recogniser_non_inferiority_margin_is_two_points():
    assert RULE.criteria(toy(second_l=0.89, noise=0.0), "v")["second"]["holds"]
    assert not RULE.criteria(toy(second_l=0.87, noise=0.0), "v")["second"]["holds"]


def test_language_verdict_needs_the_part2_speaker_and_two_of_three_slow_voices(monkeypatch):
    def run_with(passing):
        t = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
        for v in (D.PART2_VOICE["hi"], *D.HELD_OUT_SLOW["hi"]):
            good = v in passing
            for k, m in toy(v, codes_l=0.9 if good else 0.7).items():
                t[k] = m
        monkeypatch.setattr(RULE, "tables", lambda run, second=None: t)
        run = SimpleNamespace(requests={}, clips=[], asr=[])
        return RULE.report(run, {"x": 1.0}, lang="hi")[1]
    all4 = (D.PART2_VOICE["hi"], *D.HELD_OUT_SLOW["hi"])
    assert run_with(set(all4))["verdict"] == "PASS"
    assert run_with(set(all4[:3]))["verdict"] == "PASS"                    # Part 2 + 2 of 3 slow
    assert run_with(set(all4[1:]))["verdict"] == "FAIL"                    # Part 2 speaker fails
    assert run_with(set(all4[:2]))["verdict"] == "FAIL"                    # only one slow voice
