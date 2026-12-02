"""The request tables are deterministic, paired and honest about duplicates."""
import json

import numpy as np
import pytest
from frontend.handoff import letters

from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import job as J


@pytest.mark.parametrize("name", sorted(D.DESIGNS))
def test_tables_are_stable_and_every_arm_of_a_cell_shares_its_seed_and_letters(name):
    rows = D.table(name)
    assert D.digest(rows) == D.digest(D.table(name))
    cells = {}
    for r in rows:
        if r["kind"] == "reply":
            cells.setdefault((r["case"], r["voice"], r["rep"]), []).append(r)
    for (case, voice, rep), arms in cells.items():
        assert len({r["seed"] for r in arms}) == 1
        assert arms[0]["seed"] == D.seed_for(case, voice, rep)
        assert len({letters(r["text"]) for r in arms}) == 1                # the same spoken letters in every arm
        assert arms[0]["language"] == (D.voices()[voice]["language"] or case[:2])     # the enrollment-only voice takes the reply's language
    seeds = {(r["case"], r["voice"], r["rep"]): r["seed"] for r in rows if r["kind"] == "reply"}
    assert len(set(seeds.values())) == len(seeds)


@pytest.mark.parametrize("name", sorted(D.DESIGNS))
def test_identical_effective_inputs_are_marked_not_repeated(name):
    rows = D.table(name)
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        if r.get("same_as"):
            first = by_id[r["same_as"]]
            assert not first.get("same_as")
            assert (first["voice"], first["seed"], first["text"], first["gen"], first["speed"]) == \
                   (r["voice"], r["seed"], r["text"], r["gen"], r["speed"])
    unique = [r for r in rows if r["kind"] != "composite" and not r.get("same_as")]
    keys = {json.dumps([r["voice"], r["seed"], r["text"], r["gen"], r["speed"], r["segments"], r.get("extra_seconds"), r.get("match_segments"),
                        r.get("min_seconds"), r.get("max_seconds"), r.get("prompt_edit"), r.get("match_prompt"), r.get("served_floor"),
                        r.get("grid")],
                       ensure_ascii=False, sort_keys=True)
            for r in unique}
    assert len(keys) == len(unique)


@pytest.mark.parametrize("name", sorted(D.DESIGNS))
def test_composites_join_two_pieces_that_together_say_the_reply(name):
    rows = D.table(name)
    by_id = {r["id"]: r for r in rows}
    composites = [r for r in rows if r["kind"] == "composite"]
    # a remedy pilot reuses the voices its diagnosis admitted; smoke_v6 only runs the ceiling path, smoke_v8 the edited prompts
    # the second held-out test runs in voices the first one admitted
    assert composites or name.startswith(("remedy", "smoke_v3", "smoke_v4", "smoke_v6", "smoke_v7", "smoke_v8", "smoke_v9", "confirm_ta_v3",
                                          "confirm_hi_v3", "codes_", "smoke_v10", "smoke_v11", "smoke_v12", "smoke_v13", "smoke_v14", "smoke_v15", "smoke_v16", "smoke_v17", "boost_", "voicegen_", "ninth_confirm_", "sentroom_", "softslow_", "twoprompt_", "smoke_v18", "tenth_confirm_", "promptup_", "eleventh_confirm_", "replicate_", "midroom_", "sentslow_", "smoke_v19", "smoke_v20", "carry_", "served_", "firstcap_", "anchor_", "room_", "layer_", "layer_extra", "push_", "slowfix_", "sentence_", "layer_confirm_", "grid_", "repair_", "gridslow_", "sampler", "splitslow_"))
    for r in composites:
        left, right = by_id[r["left"]], by_id[r["right"]]
        case = next(c for c in C.load(left["cases"]) if c["id"] == r["case"])
        assert letters(left["text"] + right["text"]) == letters(case["expected"])
        assert left["side"] == "L" and right["side"] == "R" and left["boundary"] == right["boundary"] == r["boundary"]
        assert left["seed"] != right["seed"]


def test_diagnosis_table_has_the_declared_arms():
    rows = [r for r in D.table("diag_ta_v1") if r["kind"] == "reply"]
    arms = {r["arm"] for r in rows}
    assert arms == {"A", "B", "C", "J", "A_nc", "B_nc", "C_nc", "A_d085", "A_d115"}
    assert {r["case"] for r in rows if r["arm"].endswith("_nc")} == {"ta_long1", "ta_long2"}
    assert all(r["gen"] == D.NO_CHUNK for r in rows if r["arm"].endswith("_nc"))
    assert {round(r["speed"], 4) for r in rows if r["arm"] == "A_d085"} == {round(1 / 0.85, 4)}
    assert {r["rep"] for r in rows} == {0, 1, 2} and {r["voice"] for r in rows} == {"member_k_pvcmix_ta", "fleurs_ta", "member_k_zeroshot"}
    assert {r["arm"] for r in rows if r["voice"] == "member_k_zeroshot"} == {"A"} and {r["language"] for r in rows} == {"ta"}
    assert not [r for r in rows if r["case"].startswith("ta_mid") and r["arm"] in ("A_d085", "A_d115")]


def test_hindi_table_marks_the_arms_that_equal_the_current_handoff():
    rows = [r for r in D.table("diag_hi_v1") if r["kind"] == "reply"]
    assert {r["voice"] for r in rows} == {"member_k_pvcmix_hi", "fleurs_hi", "member_k_zeroshot"} and {r["language"] for r in rows} == {"hi"}
    differs = {r["case"] for r in rows if r["arm"] == "C" and not r.get("same_as")}
    assert differs == {"hi08", "hi08c"}                               # the only Hindi replies whose source the handoff changed


def test_case_table_gives_one_boundary_per_adjacent_word_pair():
    table = J.case_table(D.table("smoke_v1"))
    for case in table.values():
        assert len(case["boundaries"]) == len(case["words"]) - 1 == len(case["syllables"]) - 1
        assert [b["left"] for b in case["boundaries"]] == list(range(len(case["words"]) - 1))
        for g in case["groups"]:
            assert [case["words"][i] for i in g["tokens"]] == g["words"]


def test_alignment_symbols_and_a_synthetic_dual_alignment():
    native = {"<pad>": 0, "|": 1, "அ": 2, "க": 3, "a": 4, "b": 5}
    english = {"<pad>": 0, "|": 1, "a": 2, "b": 3}
    symbols, word_of, source, dropped, empty = J.align_symbols(["அக", "AB", "!!"], native, english)
    assert symbols == ["அ", "க", "|", "a", "b"] and word_of == [0, 0, -1, 1, 1]
    assert source == ["native", "native", "bar", "en", "en"] and dropped == 2 and empty == [2]
    T = 30
    lp_native = np.log(np.full((T, 6), 0.02)); lp_native[:, 0] = np.log(0.9)
    lp_english = np.log(np.full((T, 4), 0.03)); lp_english[:, 0] = np.log(0.9)
    for t, col in ((4, 2), (6, 3), (12, 1)):
        lp_native[t] = np.log(0.02); lp_native[t, col] = np.log(0.9)
    for t, col in ((18, 2), (22, 3)):
        lp_english[t] = np.log(0.03); lp_english[t, col] = np.log(0.9)
        lp_native[t] = np.log(1 / 6)                                   # the native adapter is unsure on the English word
    got = J.align_clip(["அக", "AB", "!!"], lp_native, native, lp_english, english)
    assert got["times"][0] == [0.08, 0.14] and got["times"][1] == [0.36, 0.46] and got["times"][2] is None
    assert got["confidence"][0] > 0.8 and got["confidence"][1] > 0.8 and got["unaligned"] == [2]


def test_a_generator_fact_can_never_overwrite_a_request_field():
    request = {"id": "x", "seed": 1, "voice": "v", "text": "t", "gen": {}, "speed": 1.2}
    wave = np.concatenate([np.zeros(2400, dtype=np.float32), 0.3 * np.sin(np.arange(24000) / 20).astype(np.float32), np.zeros(4800, dtype=np.float32)])
    row = J.tts_row(request, {"frames": 40, "chunked": False, "pieces": [], "effective_speed": 1.2}, wave, wave, 24000, 0.5, "a", "b")
    assert row["speed"] == 1.2 and row["effective_speed"] == 1.2 and row["frames"] == 40
    assert row["raw_lead_silence"] == pytest.approx(0.1, abs=0.02) and row["raw_trail_silence"] == pytest.approx(0.2, abs=0.02)
    with pytest.raises(ValueError):
        J.tts_row(request, {"speed": 2.0}, wave, wave, 24000, 0.5, "a", "b")


def test_compose_stage_builds_a_clip_with_the_cut_where_it_says(tmp_path):
    import soundfile as sf
    (tmp_path / "wav").mkdir()
    tone = lambda seconds: (0.3 * np.sin(2 * np.pi * 180 * np.arange(int(seconds * 24000)) / 24000)).astype(np.float32)
    pad = lambda seconds: np.zeros(int(seconds * 24000), dtype=np.float32)
    requests = [r for r in D.table("smoke_v1") if r["kind"] == "composite"][:2]
    assert {r["gap_s"] for r in requests} == {0.0, 0.4}
    for name, wave in ((requests[0]["left"], np.concatenate([pad(0.2), tone(1.0), pad(0.2)])),
                       (requests[0]["right"], np.concatenate([pad(0.2), tone(0.8), pad(0.2)]))):
        sf.write(tmp_path / "wav" / f"{name}.wav", wave, 24000, subtype="PCM_16")
    (tmp_path / "tts.jsonl").write_text("".join(json.dumps({"id": name}) + "\n" for name in (requests[0]["left"], requests[0]["right"])))
    J.stage_compose(tmp_path, requests)
    made = {r["id"]: r for r in J.Ledger(tmp_path / "compose.jsonl").rows.values()}
    for r in requests:
        row = made[r["id"]]
        wave, rate = J.read_wav(tmp_path / "wav" / f"{r['id']}.wav")
        assert row["left_end"] == pytest.approx(1.2, abs=0.02) and row["right_start"] == pytest.approx(1.2 + r["gap_s"], abs=0.02)
        assert len(wave) / rate == pytest.approx(1.2 + r["gap_s"] + 1.0, abs=0.03)
        inner = [s for s in J.A.silences(wave, rate) if s[0] > 0.3 and s[1] < len(wave) / rate - 0.3]
        assert (len(inner) == 1 and inner[0][1] - inner[0][0] == pytest.approx(0.4, abs=0.03)) if r["gap_s"] else not inner


@pytest.mark.parametrize("name", [n for n in sorted(D.DESIGNS) if n.startswith(("remedy", "confirm", "smoke_v3", "smoke_v4", "smoke_v6", "smoke_v7"))])
def test_phrase_plans_say_the_reply_never_cut_a_group_and_the_matched_arm_carries_the_plan(name):
    rows = [r for r in D.table(name) if r["kind"] == "reply"]
    table = J.case_table(rows)
    by = {(r["case"], r["voice"], r["rep"], r["arm"]): r for r in rows}
    second = {"A", "J", "Pj", "Fj", "Gj", "Mj"}
    arms = ({"A", "Am"} if name.endswith("_v3m") else
            {"A", "Pt", "Pj", "V9"} if name == "confirm_ta_v3" else {"A", "Ft", "Fj", "V9"} if name == "confirm_hi_v3" else
            second | {"Bj", "Nj"} if name.startswith("confirm") else {"A", "Fj", "Bj", "Nj"} if name == "smoke_v6" else
            {"A", "B40", "B45", "Bj", "Vj", "Wj"} if name in ("remedy_ta_v3", "remedy_hi_v3") else {"A", "B45", "Vj", "Wj"} if name == "smoke_v7" else
            {"A", "At", "Am", "Pj", "Pt", "V9"} if name == "remedy_ta_v4" else {"A", "At", "Am", "Fj", "Ft", "V9"} if name == "remedy_hi_v4" else
            second if name.endswith("_v2") or name == "smoke_v4" else {"A", "C", "Pc", "Ps", "Qs", "Ms", "Rs"})
    assert {r["arm"] for r in rows} == arms
    ceilings = {"B40": 4.0, "B45": 4.5}                               # fixed ceilings of the slow-prompt pilot (syllables/s)
    assert all(x["scale"] == 1.15 for r in rows if r["arm"] == "Rs" and r["segments"] for x in r["segments"])
    assert all(r["speed"] == pytest.approx(1 / 1.15) for r in rows if r["arm"] == "Rs" and not r["segments"])
    for r in rows:                                                  # a floor is the phrase's syllables at a native rate, plus its edges
        rate = D.NATIVE_RATE[r["language"]]
        for x in (r["segments"] or []) if r["arm"] in ("Fj", "Gj", "Bj", "B40", "B45", "Vj", "Ft", "V9") else []:
            words = table[r["case"]]["syllables"][x["words"][0]:x["words"][1] + 1]
            assert x["min_seconds"] == pytest.approx(sum(words) / rate["p50" if r["arm"] == "Gj" else "p75"] + D.EDGE_S, abs=0.001)
            if r["arm"] in ("Bj", "B40", "B45"):                    # a ceiling: the same syllables at a slower rate
                slow = ceilings.get(r["arm"], rate["p25"])
                assert x["max_seconds"] == pytest.approx(sum(words) / slow + D.EDGE_S, abs=0.001) and x["max_seconds"] > x["min_seconds"]
            if r["arm"] == "V9":                                    # nine tenths of the voice's own rate, a frozen number
                slow = round(D.SLOW_SHARE * D.VOICE_RATE[r["voice"]], 3)
                assert x["max_seconds"] == pytest.approx(sum(words) / slow + D.EDGE_S, abs=0.001) and x["max_seconds"] > x["min_seconds"]
            if r["arm"] == "Vj":                                    # the voice's own rate is not known here: the row carries what it needs
                assert x["max_rate"] == "voice" and x["syllables"] == sum(words) and "max_seconds" not in x
        assert r["arm"] in ("Fj", "Gj", "Bj", "B40", "B45", "Vj", "Ft", "V9") or not any("min_seconds" in x for x in (r["segments"] or []))
        assert r["arm"] in ("Bj", "B40", "B45", "V9") or not any("max_seconds" in x for x in (r["segments"] or [])) and not r.get("max_seconds")
        assert r["arm"] == "Vj" or not any("max_rate" in x for x in (r["segments"] or [])) and not r.get("max_rate")
    for r in rows:
        case = table[r["case"]]
        if r["segments"]:
            assert letters("".join(x["text"] for x in r["segments"])) == letters(r["text"])
            assert len(r["segments"]) > 1 and r["segments"][-1]["pause_after_s"] == 0
            ends = [x["words"][1] for x in r["segments"][:-1]]
            for b in case["boundaries"]:
                if b["index"] in ends:                              # every cut is at a source mark outside groups and glue
                    assert b["source_mark"] != "none" and not b["in_group"] and not b["glued"]
                    assert r["arm"] != "Qs" or b["source_mark"] == "major"
        if r["arm"] == "Ms":
            assert r["match_segments"] == D.segments(C.handoff(next(c for c in C.load(r["cases"]) if c["id"] == r["case"])), ("major", "minor"), "source")
            assert r["text"] == by[(r["case"], r["voice"], r["rep"], "C")]["text"]
        if r["arm"] == "Mj":
            assert all("min_seconds" in x for x in r["match_segments"]) and r["text"] == by[(r["case"], r["voice"], r["rep"], "J")]["text"]
        if r["arm"] == "Wj":                                        # the same-seconds control of the voice-rate plan carries that plan
            own = by[(r["case"], r["voice"], r["rep"], "Vj")]
            assert all(x["max_rate"] == "voice" for x in r["match_segments"]) and r["text"] == own["text"]
            assert own["segments"] is None or own["segments"] == r["match_segments"]
        if r["arm"] == "Nj":                                        # the same-seconds control of the band carries the band's plan
            band = by[(r["case"], r["voice"], r["rep"], "Bj")]
            assert all("max_seconds" in x and "min_seconds" in x for x in r["match_segments"]) and r["text"] == band["text"]
            assert band["segments"] is None or band["segments"] == r["match_segments"]


FROZEN = json.loads((D.HERE / "frozen_tables.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_a_table_that_has_been_run_still_asks_for_the_same_clips(name):
    # the job recorded the digest of the rows as its snapshot wrote them; later code may add an empty optional field
    # to a row, and nothing else
    assert D.effective_digest(D.table(name)) == FROZEN[name]["effective_sha256"]


@pytest.mark.parametrize("name", ["remedy_ta_v3", "remedy_hi_v3", "smoke_v7"])
def test_calibration_clips_are_development_replies_with_no_fact_and_their_own_seed(name):
    rows = D.table(name)
    cal = [r for r in rows if r["kind"] == "calibration"]
    voices_ = {r["voice"] for r in rows if r["kind"] == "reply"}
    assert {r["voice"] for r in cal} == voices_ and len(cal) == 8 * len(voices_)
    replies = {(r["case"], r["voice"]): r for r in rows if r["kind"] == "reply" and r["arm"] == "A" and r["rep"] == 0}
    for r in cal:
        case = next(c for c in C.load(r["cases"]) if c["id"] == r["case"])
        assert r["cases"].endswith("_v1") and case["kind"] == "control" and not case["facts"]
        assert r["text"] == case["expected"] and r["syllables"] > 0 and not r.get("same_as")
        if (r["case"], r["voice"]) in replies:                      # not the seed of the reply it shares its words with
            assert r["seed"] != replies[(r["case"], r["voice"])]["seed"]
    assert all(J.needs_voice_rate(r) == (r["arm"] in ("Vj", "Wj")) for r in rows if r["kind"] == "reply")


def test_the_job_measures_a_voice_rate_from_its_calibration_clips(tmp_path):
    out = tmp_path
    (out / "wav").mkdir()
    rate = 24000
    t = np.arange(rate) / rate
    speech = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    quiet = np.zeros(rate // 2, dtype=np.float32)
    requests = []
    for n, syllables in enumerate((4, 8, 5)):                       # 1 s of speech each, a 0.5 s pause in the second
        wave = np.concatenate([quiet[:2400], speech, quiet, speech[:1], quiet[:2400]]) if n == 1 else np.concatenate([quiet[:2400], speech, quiet[:2400]])
        J.write_wav(out / "wav" / f"cal.c{n}.v.wav", wave, rate)
        requests.append({"id": f"cal.c{n}.v", "kind": "calibration", "voice": "v", "syllables": syllables})
    requests.append({"id": "x.A.v.r0", "kind": "reply", "voice": "v"})
    got = J.voice_rates(out, requests)
    assert got["v"] == pytest.approx(5.0, rel=0.05)                 # the median of about 4, 8 and 5 syllables a second
    assert json.loads((out / "voice_rates.json").read_text())["clips"] == {"v": 3}
    assert J.voice_rates(out, [requests[-1]]) == {}


@pytest.mark.parametrize("name", ["remedy_ta_v4", "remedy_hi_v4", "smoke_v8"])
def test_a_prompt_arm_differs_from_its_twin_in_the_prompt_alone(name):
    rows = [r for r in D.table(name) if r["kind"] == "reply"]
    cells = {}
    for r in rows:
        cells.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    same = lambda r: {k: v for k, v in r.items() if k not in ("id", "arm", "prompt_edit", "match_prompt")}
    full = 0
    for (case, voice, rep), arms in cells.items():
        a, at = arms["A"], arms["At"]
        assert at["prompt_edit"] == D.TIGHT and not a["prompt_edit"] and same(a) == same(at)     # the same words, seed and settings
        assert not any(r.get("same_as") for r in (a, at))                                       # and never counted as one clip
        if "Am" not in arms:
            continue
        full += 1
        plan = D.CARRIED[case[:2]]
        assert set(arms) == {"A", "At", "Am", plan, plan[0] + "t", "V9"}
        assert arms["Am"]["match_prompt"] == D.TIGHT and not arms["Am"]["prompt_edit"] and same(arms["Am"]) == same(a)
        served, tight = arms[plan], arms[plan[0] + "t"]
        assert tight["prompt_edit"] == D.TIGHT and not served["prompt_edit"] and same(served) == same(tight)
        for part in arms["V9"]["segments"] or [arms["V9"]]:                 # a ceiling slower than the floor in every phrase
            assert part["max_seconds"] > part["min_seconds"] > 0
    assert full
    assert {r["voice"] for r in rows} <= set(D.VOICE_RATE)


def test_a_matched_call_gets_the_seconds_the_edited_prompt_would_give():
    class Tokens:
        def __init__(self, frames):
            self.frames = frames

        def size(self, dim):
            return self.frames

    class Prompt:
        def __init__(self, frames):
            self.ref_text, self.ref_audio_tokens = "ref", Tokens(frames)

    class Model:
        def _estimate_target_tokens(self, text, ref_text, frames, speed=1.0):
            return len(text) * frames // 10

    served, tight = Prompt(100), Prompt(80)
    prompts = {"v": served, D.prompt_key("v", D.TIGHT): tight}
    assert J.requested_duration(Model(), {"text": "abcde", "match_prompt": D.TIGHT}, served, 25.0, None, tight) == 40 / 25.0
    assert J.requested_duration(Model(), {"text": "abcde"}, served, 25.0) is None          # the generator's own estimate
    assert J.prompt_of(prompts, {"voice": "v", "prompt_edit": D.TIGHT}) is tight and J.prompt_of(prompts, {"voice": "v"}) is served
    assert J.prompt_of(prompts, {"voice": "v", "match_prompt": D.TIGHT}) is served            # generated under the prompt as served
    assert J.edited_prompts([{"voice": "v", "prompt_edit": D.TIGHT}, {"voice": "v", "match_prompt": D.TIGHT}, {"voice": "w"}]) == [("v", D.TIGHT)]


@pytest.mark.parametrize("name", ["confirm_ta_v3", "confirm_hi_v3"])
def test_the_second_held_out_table_is_fresh_replies_in_held_out_voices_with_the_declared_arms(name):
    lang = name.split("_")[1]
    rows = D.table(name)
    plan, speaker = D.CARRIED[lang], D.PART2_VOICE[lang]
    assert {r["cases"] for r in rows} == {f"{lang}_v3"} and {r["kind"] for r in rows} == {"reply"}
    assert {r["voice"] for r in rows} == set(D.HELD_OUT_SLOW[lang]) | {speaker}
    cases = {c["id"]: c for c in C.load(f"{lang}_v3")}
    assert {cases[r["case"]]["kind"] for r in rows} == {"fact", "control", "medium"} and len({r["case"] for r in rows}) == 19
    same = lambda r: {k: v for k, v in r.items() if k not in ("id", "arm", "prompt_edit", "same_as")}     # a one-phrase plan may be arm A's clip
    cells = {}
    for r in rows:
        cells.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    assert len(cells) == 19 * 4 * 3
    for (case, voice, rep), arms in cells.items():
        assert set(arms) == {"A", plan, plan[0] + "t"} | (set() if voice == speaker else {"V9"})
        assert arms[plan[0] + "t"]["prompt_edit"] == D.TIGHT and same(arms[plan]) == same(arms[plan[0] + "t"])
        assert not any(r["prompt_edit"] for arm, r in arms.items() if arm != plan[0] + "t")
    earlier = [r for n in (f"remedy_{lang}_v1", f"remedy_{lang}_v2", f"confirm_{lang}_v2a") for r in D.table(n) if r["kind"] == "reply"]
    assert not {r["text"] for r in earlier} & {r["text"] for r in rows}                # no reply the earlier tables spoke


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_same_seconds_supplement_repeats_arm_a_of_the_held_out_table_and_adds_one_call(lang):
    extra = [r for r in D.table(f"confirm_{lang}_v3m")]
    main = {r["id"]: r for r in D.table(f"confirm_{lang}_v3")}
    assert {r["arm"] for r in extra} == {"A", "Am"} and {r["voice"] for r in extra} == set(D.HELD_OUT_SLOW[lang])
    strip = lambda r: {k: v for k, v in r.items() if k not in ("design", "same_as")}
    for r in extra:
        if r["arm"] == "A":
            assert strip(r) == strip(main[r["id"]])                 # the very request of the held-out table: the audio must repeat
        else:
            a = next(x for x in extra if x["id"] == r["id"].replace(".Am.", ".A."))
            assert r["match_prompt"] == D.TIGHT and not r["prompt_edit"] and (r["text"], r["seed"], r["voice"]) == (a["text"], a["seed"], a["voice"])


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_code_test_changes_a_plan_only_where_a_doubled_code_would_stand_alone(lang):
    rows = [r for r in D.table(f"codes_{lang}_v1")]
    plan, speaker = D.CARRIED[lang], D.PART2_VOICE[lang]
    cases = {c["id"]: c for c in C.load(f"{lang}_v4")}
    assert {r["cases"] for r in rows} == {f"{lang}_v4"} and len(cases) == 19
    assert {r["voice"] for r in rows} == set(D.HELD_OUT_SLOW[lang]) | {speaker, f"fleurs_{lang}"}
    cells = {}
    for r in rows:
        cells.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    phrases = lambda r: len(r["segments"]) if r["segments"] else 1
    affected = set()
    for (case, voice, rep), arms in cells.items():
        slow = voice in D.HELD_OUT_SLOW[lang]
        assert set(arms) == {"A", plan, "Kj"} | ({plan[0] + "t", "Kt", "St"} if slow else set())
        assert not any(r["prompt_edit"] for arm, r in arms.items() if arm in ("A", plan, "Kj"))
        if slow:
            assert all(arms[a]["prompt_edit"] == D.TIGHT for a in (plan[0] + "t", "Kt", "St"))
            timed = arms["St"]["segments"] or [arms["St"]]                    # the phrases are the plan's; a phrase with a code keeps time
            assert phrases(arms["St"]) == phrases(arms[plan]) and any(x.get("served_floor") for x in timed)
            assert phrases(arms["Kt"]) == phrases(arms["Kj"])
        if phrases(arms["Kj"]) < phrases(arms[plan]):
            affected.add(case)
        else:                                                               # where the rule changes nothing the two plans are one plan
            assert (arms["Kj"]["segments"] or arms["Kj"]["text"]) == (arms[plan]["segments"] or arms[plan]["text"])
    singles = {c for c in affected if cases[c]["kind"] == "fact"}
    assert singles == {f"{lang[0]}d0{n}" for n in range(1, 9)}                # the eight replies written for it, and none of the twins
    assert all(cases[c]["note"].startswith("doubled") for c in singles)


def test_a_phrase_with_a_served_floor_gets_the_served_prompts_seconds_when_they_are_more():
    class Tokens:
        def __init__(self, frames):
            self.frames = frames

        def size(self, dim):
            return self.frames

    class Prompt:
        def __init__(self, frames):
            self.ref_text, self.ref_audio_tokens = "ref", Tokens(frames)

    class Model:
        def _estimate_target_tokens(self, text, ref_text, frames, speed=1.0):
            return len(text) * frames // 10

    served, tight = Prompt(100), Prompt(80)
    plain, timed = {"text": "abcde"}, {"text": "abcde", "served_floor": True}
    assert J.phrase_seconds(Model(), tight, plain, 25.0) == (40 / 25.0, False)
    assert J.phrase_seconds(Model(), tight, timed, 25.0, None, served) == (50 / 25.0, True)
    assert J.phrase_seconds(Model(), served, timed, 25.0, None, served) == (50 / 25.0, False)      # under the served prompt it changes nothing
    with pytest.raises(ValueError):
        J.phrase_seconds(Model(), tight, timed, 25.0)

