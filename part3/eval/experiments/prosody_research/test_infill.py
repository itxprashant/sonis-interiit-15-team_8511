"""The grid of the sixth stage: where the phrases and the held silences sit, and how the filling is scheduled."""
import itertools
import math

import numpy as np
import pytest

from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import infill as G
from eval.experiments.prosody_research import job as J


def test_a_hold_is_the_planned_silence_to_the_nearest_frame_or_a_fifth_of_a_second_less():
    assert G.hold_frames(0.30) == 8 and G.hold_frames(0.50) == 13          # 0.32 s and 0.52 s at 25 frames a second
    assert G.hold_frames(0.30, hold="short") == 3 and G.hold_frames(0.50, hold="short") == 8
    assert G.hold_frames(0.20, hold="short") == G.MIN_HOLD                 # never shorter than the shortest hold
    assert G.hold_frames(0.0) == 0 and G.hold_frames(0.0, hold="short") == 0
    assert G.hold_frames(0.30, hold="none") == 0                           # the phrases simply follow each other
    assert G.layout([40, 25], [0.30], hold="none") == {"total": 65, "regions": [[0, 40], [40, 65]], "holds": [None]}
    with pytest.raises(ValueError):
        G.hold_frames(0.3, hold="long")


def test_the_layout_keeps_every_phrase_its_frames_and_puts_each_hold_after_its_phrase():
    lay = G.layout([40, 25, 60], [0.30, 0.50])
    assert lay["regions"] == [[0, 40], [48, 73], [86, 146]] and lay["holds"] == [[40, 48], [73, 86]] and lay["total"] == 146
    short = G.layout([40, 25, 60], [0.30, 0.50], hold="short")
    assert short["holds"] == [[40, 43], [68, 76]] and short["total"] == 136
    assert [b - a for a, b in short["regions"]] == [40, 25, 60]            # a hold never takes a phrase's frames
    assert G.layout([40, 25], [0.0]) == {"total": 65, "regions": [[0, 40], [40, 65]], "holds": [None]}
    assert G.layout([30], []) == {"total": 30, "regions": [[0, 30]], "holds": []}
    with pytest.raises(ValueError):
        G.layout([40, 25], [0.3, 0.3])
    with pytest.raises(ValueError):
        G.layout([40, 0], [0.3])


def package_schedule(frames, codebooks, timesteps):
    """The schedule as OmniVoice 0.2.1 writes it for an empty grid (``_generate_iterative``)."""
    total_mask = frames * codebooks
    rem, sched = total_mask, []
    for step in range(len(timesteps) - 1):
        num = rem if step == len(timesteps) - 2 else min(math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])), rem)
        sched.append(int(num))
        rem -= int(num)
    return sched


def shifted(num_step=32, t_shift=0.1):
    return [t_shift * t / (1 + (t_shift - 1) * t) for t in np.linspace(0.0, 1.0, num_step + 1)]


@pytest.mark.parametrize("frames", [1, 7, 58, 243, 600])
def test_the_schedule_is_the_packages_for_an_empty_grid_and_fills_exactly_the_empty_cells(frames):
    steps = shifted()
    assert G.schedule(frames * 8, steps) == package_schedule(frames, 8, steps)
    for held in (0, 3, 13, frames - 1):
        cells = (frames - min(held, frames - 1)) * 8
        plan = G.schedule(cells, steps)
        assert sum(plan) == cells and len(plan) == 32 and all(n >= 0 for n in plan)
    assert G.schedule(0, steps) == [0] * 32


def test_held_levels_measure_the_inside_of_a_hold_against_the_clips_speech():
    rate, hop = 24000, 960
    t = np.arange(40 * hop) / rate
    wave = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    wave[10 * hop:18 * hop] = 0.0                                          # a held silence of eight frames
    wave[25 * hop:28 * hop] = 0.0                                          # and one of three
    wave[10 * hop:10 * hop + 300] = 0.2                                    # sound in the first held frame: left out of the level
    got = G.held_levels(wave, rate, hop, [[10, 18], None, [25, 28], [30, 34]])
    first, none, short, loud = got["holds"]
    assert none is None and first["silent"] and short["silent"] and not loud["silent"]
    assert first["under_speech_db"] > 60 and loud["under_speech_db"] < 6 and first["frames"] == [10, 18]


def test_the_grid_arms_carry_the_plan_and_differ_from_it_in_the_grid_alone():
    rows = [r for r in D.table("smoke_v10") if r["kind"] == "reply"]
    cells = {}
    for r in rows:
        cells.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    assert len(cells) == 8 and {r["cases"][-2:] for r in rows} <= {"v1", "v3"}          # development replies and one reply already read
    same = lambda r: {k: v for k, v in r.items() if k not in ("id", "arm", "grid")}
    for arms in cells.values():
        plan = arms[D.CARRIED[arms["A"]["language"]]]
        assert set(arms) == {"A", plan["arm"], "S1", "H1", "H2", "L1"} and not plan["grid"] and not arms["A"]["grid"]
        assert len(plan["segments"]) > 1 and not any(r.get("same_as") for r in arms.values())
        for name in ("S1", "H1", "H2", "L1"):
            assert same(arms[name]) == same(plan) and arms[name]["grid"] == dict(D.GRID[name], source="zero")
        assert " ".join(x["text"] for x in plan["segments"]) == plan["text"]            # a call per phrase sees a prefix of the reply
    assert {r["voice"] for r in rows} == {"member_k_pvcmix_ta", "member_k_pvcmix_hi", "v3_gu_female_gu_ta", "v3_gu_female_gu_hi"}


def test_a_reply_of_one_phrase_has_no_grid_of_its_own():
    case = next(dict(c, _set="ta_v1") for c in C.load("ta_v1") if len(D.carried_plan(C.handoff(c), "ta")) == 1)
    rows = D.grid_arms("x", case, C.handoff(case), "member_k_pvcmix_ta", 0, ("S1", "H1", "H2", "L1"))
    assert all(r["segments"] is None and r["grid"] is None for r in rows)
    plan = next(r for r in rows if r["arm"] == "Pj")
    assert all({k: v for k, v in r.items() if k not in ("id", "arm")} == {k: v for k, v in plan.items() if k not in ("id", "arm")} for r in rows[1:])


def test_a_grid_gives_a_phrase_the_frames_its_own_call_would_get():
    class Tokens:
        def size(self, dim):
            return 100

    class Prompt:
        ref_text, ref_audio_tokens = "ref", Tokens()

    class Model:
        def _estimate_target_tokens(self, text, ref_text, frames, speed=1.0):
            return max(1, int(len(text) * frames / 10 / speed))

    free = {"text": "abcde"}
    assert J.phrase_frames(Model(), Prompt(), free, 25.0) == (50, False)                         # the generator's own estimate
    assert J.phrase_frames(Model(), Prompt(), dict(free, scale=1.2), 25.0) == (60, False)        # a scaled phrase
    assert J.phrase_frames(Model(), Prompt(), dict(free, min_seconds=2.345), 25.0) == (58, True)  # a floor, rounded as the package rounds seconds
    assert J.phrase_frames(Model(), Prompt(), dict(free, min_seconds=1.0), 25.0) == (50, False)


def clip(frames, silent, hop=960, rate=24000, seed=0):
    """A waveform of ``frames`` codec frames with the given runs of silence, and a grid whose column t is all t."""
    t = np.arange(frames * hop) / rate
    wave = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    for a, b in silent:
        wave[a * hop:b * hop] = 0.0
    return np.tile(np.arange(frames, dtype=np.int16) + seed, (8, 1)), wave, rate


def test_a_hold_of_the_models_own_pause_is_its_longest_pause_inside_the_speech_without_its_edges():
    one = clip(60, [(0, 12), (20, 26), (40, 49)])                          # a long silence at the start, two pauses inside
    two = clip(50, [(10, 17)], seed=100)
    got = G.own_pause([("one", *one), ("two", *two)], 960)
    assert got["id"] == "one" and got["frames"] == [41, 48] and got["inside"]      # nine frames inside, less one at each end
    assert got["columns"].shape == (8, 7) and list(got["columns"][0]) == list(range(41, 48))
    edge = G.own_pause([("x", *clip(40, [(0, 9), (20, 23)]))], 960)       # no pause inside is long enough: the clip's own start
    assert edge["frames"] == [1, 8] and not edge["inside"] and edge["trimmed"] and got["trimmed"]
    short = G.own_pause([("y", *clip(30, [(10, 13)]))], 960)               # no silence of five frames anywhere: the longest one whole
    assert short["frames"] == [10, 13] and short["inside"] and not short["trimmed"]
    with pytest.raises(ValueError):
        G.own_pause([("z", *clip(30, []))], 960)
    wide = G.tiled(got["columns"], 13)                                     # a hold longer than the pause starts it again
    assert wide.shape == (8, 13) and list(wide[0]) == list(range(41, 48)) + list(range(41, 47))
    assert G.tiled(got["columns"], 3).shape == (8, 3) and G.silent_runs(np.array([1, 1, 0, 1, 0, 0, 1], dtype=bool)) == [(0, 2), (3, 4), (6, 7)]


def test_the_second_smoke_adds_calibration_clips_and_the_arms_that_might_not_spread():
    rows = D.table("smoke_v11")
    cal = [r for r in rows if r["kind"] == "calibration"]
    replies = [r for r in rows if r["kind"] == "reply"]
    assert {r["voice"] for r in cal} == {r["voice"] for r in replies} and len(cal) == 8 * 4
    first = {(r["case"], r["voice"], r["rep"]): r for r in D.table("smoke_v10") if r["arm"] == "S1"}
    for r in replies:
        if r["arm"] == "S1":                                               # the same control clip as the first smoke asked for
            twin = first[(r["case"], r["voice"], r["rep"])]
            assert {k: v for k, v in r.items() if k not in ("design",)} == {k: v for k, v in twin.items() if k not in ("design",)}
    grids = {r["arm"]: r["grid"] for r in replies if r["grid"]}
    assert grids == {"S1": {"mode": "plain", "hold": "full", "source": "zero"}, "H3": {"mode": "hold", "hold": "full", "source": "own"},
                         "H4": {"mode": "hold", "hold": "short", "source": "own"}, "H5": {"mode": "hold", "hold": "full", "source": "zero", "bar": True},
                         "L0": {"mode": "left", "hold": "none", "source": "zero"}, "L3": {"mode": "left", "hold": "short", "source": "own"}}


def test_the_readout_finds_the_frames_a_clip_leaves_silent_and_only_their_insides():
    from eval.experiments.prosody_research import grid_check as K
    rate, hop = 24000, 960
    t = np.arange(30 * hop) / rate
    wave = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    wave[5 * hop:10 * hop] = 0.0                                           # five silent frames
    wave[20 * hop:21 * hop] = 0.0                                          # one silent frame on its own
    quiet = K.silent_frames(wave, rate, hop)
    assert quiet.sum() == 6 and quiet[5:10].all() and quiet[20]
    inside = K.inner(quiet)
    assert list(np.flatnonzero(inside)) == [6, 7, 8]                       # the edges of a silence and a lone frame are left out


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_pilot_asks_for_the_declared_arms_on_development_replies_in_two_voices(lang):
    rows = D.table(f"grid_{lang}_v1")
    voices_ = {D.PART2_VOICE[lang], f"fleurs_{lang}"}
    cal = [r for r in rows if r["kind"] == "calibration"]
    replies = [r for r in rows if r["kind"] == "reply"]
    assert {r["voice"] for r in cal} == voices_ == {r["voice"] for r in replies} and len(cal) == 16
    assert {r["cases"] for r in rows} == {f"{lang}_v1"} and {r["rep"] for r in replies} == {0, 1, 2}
    plan = D.CARRIED[lang]
    assert {r["arm"] for r in replies} == {"A", plan, "S1", "H3", "H4", "L0", "L3"}
    kinds = {c["id"]: c["kind"] for c in C.load(f"{lang}_v1")}
    assert {kinds[r["case"]] for r in replies} == {"fact", "control", "medium"}
    cells = {}
    for r in replies:
        cells.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    assert len(cells) == 24 * 2 * 3
    for arms in cells.values():
        if arms[plan]["segments"]:                                         # several phrases: five clips beside A and the plan
            assert all(arms[x]["grid"] and arms[x]["segments"] == arms[plan]["segments"] and not arms[x].get("same_as") for x in ("S1", "H3", "H4", "L0", "L3"))
        else:                                                              # one phrase: every arm but A is the plan's single call
            first = arms[plan].get("same_as") or arms[plan]["id"]           # (the plan's call may itself be A's clip)
            assert all(arms[x].get("same_as") == first and not arms[x]["grid"] for x in ("S1", "H3", "H4", "L0", "L3"))


def test_a_time_before_post_processing_is_found_again_in_the_returned_clip():
    from eval.experiments.prosody_research import grid_check as K
    rate = 24000
    tone = lambda seconds, f=180: (0.3 * np.sin(2 * np.pi * f * np.arange(int(seconds * rate)) / rate)).astype(np.float32)
    quiet = lambda seconds: np.zeros(int(seconds * rate), dtype=np.float32)
    raw = np.concatenate([quiet(0.5), tone(1.0), quiet(2.0), tone(0.8, 220), quiet(0.3), tone(0.6), quiet(0.4)])
    final = np.concatenate([quiet(0.2), tone(1.0), quiet(1.0), tone(0.8, 220), quiet(0.3), tone(0.6), quiet(0.2)])   # ends trimmed, the long silence cut to a second
    to_final = K.time_map(raw, final, rate)
    assert to_final(1.0) == pytest.approx(0.7, abs=0.03)                   # inside the first sound: shifted by the trimmed start
    assert to_final(4.0) == pytest.approx(2.7, abs=0.03)                   # inside the second: shifted by the cut as well
    assert 1.2 - 0.03 <= to_final(1.6) <= 2.2 + 0.03 and 1.2 - 0.03 <= to_final(3.4) <= 2.2 + 0.03    # inside the long silence: still inside it
    assert to_final(1.6) <= to_final(3.4) <= to_final(3.6)
    assert K.time_map(raw, np.concatenate([final, tone(0.5)]), rate) is None       # another clip: no match
    assert len(K.speech_segments(raw, rate)) == 3


def test_frames_divided_by_shares_keep_their_total_and_give_every_phrase_room():
    assert G.divided(100, [0.5, 0.3, 0.2]) == [50, 30, 20]
    got = G.divided(101, [1, 1, 1])
    assert sum(got) == 101 and sorted(got) == [33, 34, 34]
    tiny = G.divided(60, [0.9, 0.05, 0.05])
    assert sum(tiny) == 60 and min(tiny) == G.MIN_PHRASE and tiny[0] == 50          # no phrase under five frames; the longest pays
    with pytest.raises(ValueError):
        G.divided(9, [0.5, 0.5])
    with pytest.raises(ValueError):
        G.divided(100, [0.5, 0.0, 0.5])


def test_a_phrase_is_counted_in_units_of_what_its_words_are():
    case = next(dict(c, _set="ta_v3") for c in C.load("ta_v3") if c["id"] == "tc09")       # ... ₹2,499 ஆகும், வண்டி எண் TN 22 CK 4071.
    h = C.handoff(case)
    segs = D.carried_plan(h, "ta")
    first, second = D.phrase_units(h, segs)
    assert second["spelled"] == 10 and second["number"] == 0 and second["native"] > 0 and first["spelled"] == 0 and first["number"] > 0
    assert first["english"] == 3                                                         # bike, ser-vice
    shares = D.class_shares(h, segs, "ta")
    assert sum(shares) == pytest.approx(1.0, abs=1e-5)
    rule = [backend_weight(seg["text"]) for seg in segs]
    assert shares[1] > rule[1] / sum(rule)                                               # a spelled code gets more of the reply than the length rule gives it
    assert D.unit_class(True, "ID.ta", "en") == "spelled" and D.unit_class(True, "AMT.ta", "ta") == "number"
    assert D.unit_class(False, None, "en") == "english" and D.unit_class(False, None, "ta") == "native"


def backend_weight(text):
    from frontend.handoff import backend
    return backend.text_weight(text)


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_supplement_repeats_h3_and_adds_its_twin_divided_by_word_class(lang):
    rows = [r for r in D.table(f"grid_{lang}_v1b") if r["kind"] == "reply"]
    first = {(r["case"], r["voice"], r["rep"], r["arm"]): r for r in D.table(f"grid_{lang}_v1") if r["kind"] == "reply"}
    plan = D.CARRIED[lang]
    assert {r["arm"] for r in rows} == {"A", plan, "H3", "H6"}
    same = lambda r: {k: v for k, v in r.items() if k not in ("design", "same_as")}
    cells = {}
    for r in rows:
        cells.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
        if r["arm"] != "H6":                                               # the pilot's own request, asked for again
            assert same(r) == same(first[(r["case"], r["voice"], r["rep"], r["arm"])])
    several = 0
    for arms in cells.values():
        h3, h6 = arms["H3"], arms["H6"]
        if not h3["grid"]:
            assert not h6["grid"]
            continue
        several += 1
        shares = h6["grid"]["shares"]
        assert len(shares) == len(h6["segments"]) and sum(shares) == pytest.approx(1.0, abs=1e-4) and min(shares) > 0
        assert {k: v for k, v in h6["grid"].items() if k not in ("shares", "split")} == h3["grid"] and h6["grid"]["split"] == "class"
        assert {k: v for k, v in h6.items() if k not in ("id", "arm", "grid")} == {k: v for k, v in h3.items() if k not in ("id", "arm", "grid")}
    assert several > 100


def test_the_repair_table_mends_pilot_clips_inside_their_own_grid_with_their_own_text():
    import json
    listed = json.loads((D.HERE / "repairs_v1.json").read_text(encoding="utf-8"))
    rows = D.table("repair_v1")
    pilot = {r["id"]: r for lang in ("ta", "hi") for r in D.table(f"grid_{lang}_v1")}
    assert {r["arm"] for r in listed} == {"A", "H3"} and all(r["missed"] and r["clip"] in pilot for r in listed)
    by = {}
    for r in rows:                                                         # a held-silence clip mended is R1h, R2h: its own cell
        by.setdefault((r["case"], r["voice"], r["rep"], "H3" if r["arm"].endswith("h") else "A"), {})[r["arm"]] = r
    assert len(by) == len(listed) * D.REPAIR_SEEDS
    for src in listed:
        for n in range(D.REPAIR_SEEDS):
            arms = by[(src["case"], src["voice"], 10 * (src["rep"] + 1) + n, src["arm"])]
            assert set(arms) == ({"R1", "R2", "N"} if src["arm"] == "A" else {"R1h", "R2h"})
            for name, r in arms.items():
                assert r["text"] == pilot[src["clip"]]["text"] and r["seed"] != pilot[src["clip"]]["seed"]     # the mended clip's words, a new seed
                if name == "N":
                    assert not r["grid"] and not r["segments"]
                    continue
                g = r["grid"]
                assert g["mode"] == "repair" and g["clip"] == src["clip"] and g["run"] == src["run"]
                spans = g["spans"]
                assert all(0 <= a < b <= src["frames"] and n_ >= b - a for a, b, n_ in spans)
                assert all(x[1] <= y[0] for x, y in itertools.pairwise(spans))
                if name.startswith("R1"):
                    assert all(n_ == b - a for a, b, n_ in spans)                                    # the same number of frames


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_slow_prompt_pilot_holds_silences_under_either_prompt_with_that_prompts_own_pause(lang):
    rows = D.table(f"gridslow_{lang}_v1")
    voice, plan = D.PROMPT_PILOT[lang][0], D.CARRIED[lang][0] + "t"
    cal = [r for r in rows if r["kind"] == "calibration"]
    assert len(cal) == 16 and {r.get("prompt_edit") for r in cal} == {None, D.TIGHT} and len({r["id"] for r in cal}) == 16
    replies = [r for r in rows if r["kind"] == "reply"]
    assert {r["voice"] for r in rows} == {voice} and {r["arm"] for r in replies} == {"A", "At", plan, "H3", "Ht"}
    kinds = {c["id"]: c["kind"] for c in C.load(f"{lang}_v1")}
    assert {kinds[r["case"]] for r in replies} == {"fact", "control"}                    # no message that would run past 30 s
    cells = {}
    for r in replies:
        cells.setdefault((r["case"], r["rep"]), {})[r["arm"]] = r
    assert len(cells) == 21 * 3
    for arms in cells.values():
        assert not arms["A"].get("prompt_edit") and not arms["H3"].get("prompt_edit")
        assert all(arms[x]["prompt_edit"] == D.TIGHT for x in ("At", plan, "Ht"))
        if arms["Ht"]["grid"]:                                                             # several phrases: the same grid request under the other prompt
            same = lambda r: {k: v for k, v in r.items() if k not in ("id", "arm", "prompt_edit")}
            assert same(arms["Ht"]) == same(arms["H3"]) and arms["Ht"]["segments"] == arms[plan]["segments"] and not arms[plan]["grid"]


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_held_out_tables_use_only_the_fresh_replies_and_development_calibration(lang):
    fresh = {c["id"]: c["kind"] for c in C.load(f"{lang}_v5")}
    slow = D.table(f"gridslow_confirm_{lang}_v1")
    replies = [r for r in slow if r["kind"] == "reply"]
    cal = [r for r in slow if r["kind"] == "calibration"]
    plan = D.CARRIED[lang][0] + "t"
    assert {r["voice"] for r in slow} == set(D.HELD_OUT_SLOW[lang]) and len(cal) == 3 * 2 * 8
    assert {r["cases"] for r in cal} == {f"{lang}_v1"} and {r["cases"] for r in replies} == {f"{lang}_v5"}       # no fresh reply is a calibration clip
    assert {fresh[r["case"]] for r in replies} == {"fact", "control"} and {r["arm"] for r in replies} == {"A", "At", plan, "Ht"}
    assert len(replies) == 16 * 3 * 3 * 4 and not any(r.get("same_as") for r in replies)                         # every fresh reply has several phrases
    assert all(r["grid"]["source"] == "own" and r["prompt_edit"] == D.TIGHT for r in replies if r["arm"] == "Ht")
    fast = D.table(f"grid_confirm_{lang}_v1")
    replies = [r for r in fast if r["kind"] == "reply"]
    assert {r["voice"] for r in fast} == {D.PART2_VOICE[lang], f"fleurs_{lang}"} and {r["cases"] for r in replies} == {f"{lang}_v5"}
    assert {fresh[r["case"]] for r in replies} == {"fact", "control", "medium"} and {r["arm"] for r in replies} == {"A", D.CARRIED[lang], "H3"}
    assert len(replies) == 19 * 2 * 3 * 3 and {r["cases"] for r in fast if r["kind"] == "calibration"} == {f"{lang}_v1"}
    used = {r["cases"] for name in D.DESIGNS if not name.startswith(("grid_confirm_", "gridslow_confirm_", "sentence_", "firstcap_", "voicegen_", "sentslow_", "carry_slow_")) for r in D.table(name)}
    assert f"{lang}_v5" not in used                                                                              # and nothing else has asked for them
    # (the eighth stage's sentence pilot reuses v5's 15-25 s messages as development material, after v5's round was read)


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_second_look_is_the_held_out_table_with_two_more_grid_arms(lang):
    """The same replies, voices, seeds and calibration clips as the first reading, so A, the plan and H3 are the same
    requests (the same clips come out again); S1 is H3's grid with nothing held, H4 has the shortest holds."""
    first, second = D.table(f"grid_confirm_{lang}_v1"), D.table(f"grid_confirm_{lang}_v2")
    same = lambda r: {k: v for k, v in r.items() if k != "design"}
    assert [same(r) for r in first] == [same(r) for r in second if r["arm"] not in ("S1", "H4")]
    by = {}
    for r in second:
        if r["kind"] == "reply":
            by.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    assert len(by) == 19 * 2 * 3 and all(set(arms) == {"A", D.CARRIED[lang], "S1", "H3", "H4"} for arms in by.values())
    for arms in by.values():
        assert len({r["seed"] for r in arms.values()}) == 1 and arms["S1"]["segments"] == arms["H3"]["segments"] == arms["H4"]["segments"]
        assert arms["S1"]["grid"]["mode"] == "plain" and (arms["H3"]["grid"]["hold"], arms["H4"]["grid"]["hold"]) == ("full", "short")
        assert arms["H4"]["grid"]["source"] == arms["H3"]["grid"]["source"] == "own"


def test_a_pause_is_placed_in_its_phrase():
    from eval.experiments.prosody_research import grid_pauses as GPA
    ends = [3, 6]                                              # three phrases: words 0-3, 4-6, 7-9
    assert GPA.position(ends, 10, 0) == (0, 1, 4) and GPA.position(ends, 10, 2) == (0, 3, 4)
    assert GPA.position(ends, 10, 4) == (1, 1, 3) and GPA.position(ends, 10, 8) == (2, 2, 3)
    assert GPA.position([], 5, 2) == (0, 3, 5)                 # a reply of one phrase
    assert GPA.after_mark({"phrase": 1, "into": 1}) and not GPA.after_mark({"phrase": 0, "into": 1}) and not GPA.after_mark({"phrase": 2, "into": 2})


# ---------------------------------------------------------------------------------------------- seventh stage: sampler
@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_sampler_pilot_changes_only_the_generator_settings(lang):
    """Every setting arm is A's request with other generator settings: the same text, voice, seed and length rule."""
    table = D.table(f"sampler_{lang}_v1")
    fast, slow = D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0]
    assert {r["voice"] for r in table} == {fast, slow} and {r["cases"] for r in table} == {f"{lang}_v1"} and {r["kind"] for r in table} == {"reply"}
    by = {}
    for r in table:
        by.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    plan = D.CARRIED[lang]
    assert len([k for k in by if k[1] == fast]) == 24 * 3 and len([k for k in by if k[1] == slow]) == 21 * 3
    for (case, voice, rep), arms in by.items():
        assert set(arms) == ({"A", plan} | set(D.SAMPLER) if voice == fast else {"A"} | set(D.SAMPLER_SLOW))
        a = arms["A"]
        assert a["gen"] == {} and not a["segments"] and not a["grid"]
        for name, r in arms.items():
            if name in D.SAMPLER:
                same = lambda x: {k: v for k, v in x.items() if k not in ("id", "arm", "gen")}
                assert r["gen"] == D.SAMPLER[name] and same(r) == same(a)
    assert D.SAMPLER["G30N64"] == {"guidance_scale": 3.0, "num_step": 64} and all(len(v) == 1 for k, v in D.SAMPLER.items() if k != "G30N64")
    grid = {r["id"]: r for r in D.table(f"grid_{lang}_v1")}                        # A and the plan are the grid pilot's requests: the same clips again
    drop = lambda x: {k: v for k, v in x.items() if k != "design"}
    assert all(drop(r) == drop(grid[r["id"]]) for r in table if r["voice"] == fast and r["arm"] in ("A", plan))


def test_the_sampler_judge_reads_gains_and_chooses():
    from eval.experiments.prosody_research import sampler_pilot as SPI
    rows = [{"voice": "v", "arm": arm, "case": case, "facts": "4", "facts_heard": str(heard)}
            for arm, hears in (("A", (2, 4)), ("X", (4, 4))) for case, heard in zip(("c1", "c2"), hears) for _ in range(3)]
    gain = SPI.facts_gain(rows, "X")
    assert gain["n"] == 2 and gain["mean"] == 0.25                                  # +0.5 on one reply, 0 on the other
    assert SPI.same_speaker(None)[0] is None
    assert SPI.same_speaker({"mean": 0.8, "under_bar": 0, "difference": {"n": 5, "mean": -0.01, "lo": -0.02, "hi": 0.0}})[0] is True
    assert SPI.same_speaker({"mean": 0.8, "under_bar": 0, "difference": {"n": 5, "mean": -0.03, "lo": -0.05, "hi": -0.01}})[0] is False
    assert SPI.same_speaker({"mean": 0.8, "under_bar": 1, "difference": {"n": 5, "mean": 0.0, "lo": 0.0, "hi": 0.0}})[0] is False
    assert SPI.verdict({"a": (True, ""), "b": (None, "")}) == "not judged" and SPI.verdict({"a": (True, ""), "b": (False, "")}) == "no"
    asr = [{"arm": arm, "kind": "fact", "facts": "5", "facts_heard": str(n)} for arm, n in (("G30", 5), ("N64", 5), ("G30N64", 5), ("G40", 4))]
    v = {"asr": asr}
    assert SPI.chosen(["N64", "G30", "G30N64", "G40"], v) == "G30"                  # level on facts: fewer steps, then the guidance nearer 2.0
    assert SPI.chosen(["N64", "G30N64"], v) == "N64" and SPI.chosen([], v) is None


HELD_OUT_V6 = ("grid_confirm_hi_v3", "grid_confirm_ta_v3", "splitslow_confirm_ta_v1")       # the tables of the seventh stage's held-out round


def test_the_fourth_fresh_replies_are_asked_for_by_their_test_alone():
    used = {r["cases"] for name in D.DESIGNS if name not in HELD_OUT_V6 + ("room_ta_v1", "room_hi_v1", "sentroom_ta_v1", "midroom_ta_v1", "carry_ta_v1") for r in D.table(name)}
    assert not {"ta_v6", "hi_v6"} & used                                    # the room tables use them after their rounds were read
    for lang in ("ta", "hi"):
        cases = C.load(f"{lang}_v6")
        kinds = [c["kind"] for c in cases]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)
        assert all(2 <= len(D.carried_plan(C.handoff(c), lang)) <= 4 for c in cases if c["kind"] != "medium")     # something to hold in every reply


def test_equal_pushes_are_the_packages_guidance():
    """c + g(c - t) + g(t - u) is c + g(c - u): with both pushes at the package's scale the split path scores what the
    package scores; with the prompt push at 0 the prompt only enters through c, with the text push at 0 the text only
    through c and t."""
    rng = np.random.default_rng(4)
    c, t, u = (np.log(rng.dirichlet(np.ones(7), size=(2, 5))) for _ in range(3))
    for g in (0.0, 1.0, 2.0, 3.5):
        assert np.allclose(G.guided(c, t, u, g, g), c + g * (c - u))
    assert np.allclose(G.guided(c, t, u, 2.0, 0.0), c + 2.0 * (t - u)) and np.allclose(G.guided(c, t, u, 0.0, 2.0), c + 2.0 * (c - t))


def test_step_two_of_the_sampler_stage_and_the_held_out_round():
    table = D.table("sampler2_ta_v1")
    fast, _slow = D.PART2_VOICE["ta"], D.PROMPT_PILOT["ta"][0]
    by = {}
    for r in table:
        if r["kind"] == "reply":
            by.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    assert {r["cases"] for r in table} == {"ta_v1"} and sum(r["kind"] == "calibration" for r in table) == 8
    for (case, voice, rep), arms in by.items():
        a = arms["A"]
        assert set(arms) == ({"A", "Pj", "H4", "H4G30"} | set(D.SPLIT_FAST) if voice == fast else {"A"} | set(D.SPLIT_SLOW))
        for name in set(arms) & set(D.SPLIT):                        # a split arm is A's request through the loop, with two pushes
            r = arms[name]
            same = lambda x: {k: v for k, v in x.items() if k not in ("id", "arm", "grid")}
            assert same(r) == same(a) and r["grid"] == {"mode": "whole", "split": list(D.SPLIT[name])}
        if voice == fast:
            h4, both = arms["H4"], arms["H4G30"]
            same = lambda x: {k: v for k, v in x.items() if k not in ("id", "arm", "gen", "same_as")}
            assert both["gen"] == {"guidance_scale": 3.0} and h4["gen"] == {} and same(both) == same(h4)
    assert D.SPLIT["X42"] == (4.0, 2.0) and D.SPLIT["X20"] == (2.0, 0.0)
    hi = D.table("grid_confirm_hi_v3")
    replies = [r for r in hi if r["kind"] == "reply"]
    assert {r["cases"] for r in replies} == {"hi_v6"} and {r["cases"] for r in hi if r["kind"] == "calibration"} == {"hi_v1"}
    assert {r["arm"] for r in replies} == {"A", "Fj", "H3", "H4"} and len(replies) == 26 * 2 * 3 * 4
    assert {r["voice"] for r in hi} == {D.PART2_VOICE["hi"], "fleurs_hi"} and not any(r.get("same_as") for r in replies)


def test_the_next_round_tables():
    ta = D.table("grid_confirm_ta_v3")
    replies = [r for r in ta if r["kind"] == "reply"]
    assert {r["cases"] for r in replies} == {"ta_v6"} and {r["arm"] for r in replies} == {"A", "Pj", "H4", "X41"}
    assert len(replies) == 26 * 2 * 3 * 4 and all(r["grid"] == {"mode": "whole", "split": [4.0, 1.0]} for r in replies if r["arm"] == "X41")
    slow = D.table("splitslow_confirm_ta_v1")
    assert {r["voice"] for r in slow} == set(D.HELD_OUT_SLOW["ta"]) and {r["arm"] for r in slow} == {"A", "X20"} and {r["cases"] for r in slow} == {"ta_v6"}
    assert len(slow) == 22 * 3 * 3 * 2
    three = D.table("sampler3_v1")
    assert {r["cases"] for r in three} == {"ta_v1", "hi_v1"}
    h4x = [r for r in three if r["arm"] == "H4X41"]
    assert h4x and all(r["grid"]["split"] == [4.0, 1.0] and r["grid"]["hold"] == "short" for r in h4x if r["grid"])


def test_layered_pushes():
    """One pair of pushes per codebook layer: equal pairs everywhere are the scalar split; a layered split weighs each
    layer with its own pair."""
    split = G.layered((4.0, 1.0), (2.0, 2.0), k=2, layers=8)
    assert split["text"] == [4.0, 4.0] + [2.0] * 6 and split["prompt"] == [1.0, 1.0] + [2.0] * 6
    assert G.pushes([4, 1], 8) == (4.0, 1.0) and G.pushes(split, 8) == (split["text"], split["prompt"])
    with pytest.raises(ValueError):
        G.pushes({"text": [1.0] * 7, "prompt": [1.0] * 7}, 8)
    rng = np.random.default_rng(4)
    c, t, u = (np.log(rng.dirichlet(np.ones(5), size=(1, 8, 3))) for _ in range(3))
    x, p = (np.array(v).reshape(1, -1, 1, 1) for v in G.pushes(split, 8))
    mixed = G.guided(c, t, u, x, p)
    assert np.allclose(mixed[:, :2], G.guided(c, t, u, 4.0, 1.0)[:, :2]) and np.allclose(mixed[:, 2:], G.guided(c, t, u, 2.0, 2.0)[:, 2:])


HELD_OUT_V7 = ("layer_confirm_ta_v1", "layer_confirm_hi_v1", "layer_confirm_slow_ta_v1", "layer_confirm_slow_hi_v1")   # the eighth stage's held-out round


def test_the_fifth_fresh_replies_are_asked_for_by_their_test_alone():
    used = {r["cases"] for name in D.DESIGNS if name not in HELD_OUT_V7 + ("room_ta_v1", "sentroom_ta_v1", "midroom_ta_v1", "carry_ta_v1") for r in D.table(name)}
    assert not {"ta_v7", "hi_v7"} & used
    assert {r["cases"] for r in D.table("room_ta_v1")} == {"ta_v1", "ta_v6", "ta_v7"}       # Tamil v7 after its round was read
    assert "hi_v7" not in {r["cases"] for r in D.table("room_hi_v1")}                       # Hindi v7 is still unread
    for lang in ("ta", "hi"):
        kinds = [c["kind"] for c in C.load(f"{lang}_v7")]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_layer_pilot_changes_only_the_pushes(lang):
    fast = D.table(f"layer_fast_{lang}_v1")
    by = {}
    for r in fast:
        if r["kind"] == "reply":
            by.setdefault((r["case"], r["rep"]), {})[r["arm"]] = r
    for arms in by.values():
        a = arms["A"]
        for name in D.FAST_ONE_CALL:
            r = arms[name]
            same = lambda x: {k: v for k, v in x.items() if k not in ("id", "arm", "grid")}
            assert same(r) == same(a) and r["grid"] == {"mode": "whole", "split": D.split_of(name)}
        if "H4Lc41" in arms and arms["H4Lc41"].get("grid"):
            h4, full = arms["H4"], arms["H4Lc41"]
            assert {k: v for k, v in full["grid"].items() if k != "split"} == h4["grid"] and full["grid"]["split"] == D.LAYERED["Lc41"]
    assert D.LAYERED["Lc41"]["text"][:2] == [4.0, 4.0] and D.LAYERED["Lc41"]["prompt"][2:] == [2.0] * 6
    assert D.LAYERED["L1c41"]["text"] == [4.0] + [2.0] * 7


def test_the_held_out_round_builder_asks_only_for_the_fifth_replies():
    t = D.layer_held_out("probe", "ta", "Lc41", "H4Lc41", "Lc20")
    replies = [r for r in t if r["kind"] == "reply"]
    assert {r["cases"] for r in replies} == {"ta_v7"} and {r["cases"] for r in t if r["kind"] == "calibration"} == {"ta_v1"}
    assert {(r["voice"], r["arm"]) for r in replies} >= {(D.PART2_VOICE["ta"], "H4Lc41"), ("fleurs_ta", "Lc41"), ("v3_gu_male_en_ta", "Lc20")}
    assert len([r for r in replies if r["voice"] in D.HELD_OUT_SLOW["ta"]]) == 22 * 3 * 3 * 2
    assert not D.layer_held_out("probe", "hi")                     # nothing carried: no round


def test_the_third_line_tables():
    t = D.table("slowfix_ta_v1")
    by = {}
    for r in t:
        if r["kind"] == "reply":
            by.setdefault((r["case"], r["rep"]), {})[r["arm"]] = r
    for arms in by.values():
        if arms["AtX42"].get("grid"):
            assert arms["AtX42"]["prompt_edit"] == D.TIGHT and arms["AtX42"]["grid"] == {"mode": "whole", "split": [4.0, 2.0]}
        if arms["HtX42"].get("grid"):
            assert arms["HtX42"]["grid"]["split"] == [4.0, 2.0] and {k: v for k, v in arms["HtX42"]["grid"].items() if k != "split"} == arms["Ht"]["grid"]
    held = D.layer_held_out("probe", "hi", slow="HtX42")
    assert {r["cases"] for r in held if r["kind"] == "reply"} == {"hi_v7"} and sum(r["kind"] == "calibration" for r in held) == 3 * 2 * 8
    assert {r["arm"] for r in held if r["kind"] == "reply"} == {"A", "Ft", "HtX42"}


def test_a_plan_is_grouped_into_sentences():
    segs = [{"end_mark": "minor"}, {"end_mark": "major"}, {"end_mark": "minor"}, {"end_mark": "end"}]
    assert G.sentences_of(segs) == [[0, 1], [2, 3]]
    assert G.sentences_of([{"end_mark": "end"}]) == [[0]] and G.sentences_of([{"end_mark": "major"}, {"end_mark": "major"}]) == [[0], [1]]
    t = D.table("sentence_ta_v1")
    s4 = [r for r in t if r["arm"] == "S4X42" and r.get("grid")]
    assert s4 and all(r["grid"]["mode"] == "sentences" and r["grid"]["split"] == [4.0, 2.0] for r in s4)
    assert {r["cases"] for r in t if r["kind"] == "reply" and r["cases"] != "ta_v1"} == {"ta_v2", "ta_v3", "ta_v5"}


def test_the_held_out_builder_takes_several_arms_of_a_kind():
    t = D.layer_held_out("probe", "ta", ("Lc41", "X42"), ("H4Lc41", "S4X42"))
    arms = {r["arm"] for r in t if r["kind"] == "reply"}
    assert {"Lc41", "X42", "H4Lc41", "S4X42", "A", "Pj"} <= arms


def test_the_voice_anchored_order():
    """c + x(c - q) + p(q - u): equal pushes are the package's guidance again; as rows it is (1 + x) c + (p - x) q - p u,
    where the eighth stage's order is (1 + p) c + (x - p) t - x u; a dict split may give one number a push."""
    rng = np.random.default_rng(4)
    c, q, u = (np.log(rng.dirichlet(np.ones(7), size=(2, 5))) for _ in range(3))
    for g in (0.0, 1.0, 2.0, 3.5):
        assert np.allclose(G.guided_voice(c, q, u, g, g), c + g * (c - u)) and np.allclose(G.guided_voice(c, q, u, g, g), G.guided(c, q, u, g, g))
    for x, p in ((4.0, 2.0), (6.0, 2.0), (2.0, 0.0)):
        assert np.allclose(G.guided_voice(c, q, u, x, p), (1 + x) * c + (p - x) * q - p * u)
        assert np.allclose(G.guided(c, q, u, x, p), (1 + p) * c + (x - p) * q - x * u)
    assert G.anchor_of([4.0, 2.0]) == "text" and G.anchor_of(G.layered((4.0, 1.0), (2.0, 2.0))) == "text"
    assert G.anchor_of({"anchor": "voice", "text": 4.0, "prompt": 2.0}) == "voice"
    with pytest.raises(ValueError):
        G.anchor_of({"anchor": "elsewhere", "text": 4.0, "prompt": 2.0})
    assert G.pushes({"anchor": "voice", "text": 4, "prompt": 2}, 8) == (4.0, 2.0)
    split = dict(G.layered((4.0, 1.0), (2.0, 2.0)), anchor="voice")
    assert G.pushes(split, 8) == (split["text"], split["prompt"])


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_the_ninth_stage_changes_only_the_order_of_the_pushes(lang):
    fast = D.table(f"anchor_fast_{lang}_v1")
    assert {r["cases"] for r in fast} == {f"{lang}_v1"}
    by = {}
    for r in fast:
        if r["kind"] == "reply":
            by.setdefault((r["voice"], r["case"], r["rep"]), {})[r["arm"]] = r
    same = lambda x: {k: v for k, v in x.items() if k not in ("id", "arm", "grid")}
    for (voice, case, rep), arms in by.items():
        a = arms["A"]
        if voice == D.PART2_VOICE[lang]:
            assert set(arms) == {"A", D.CARRIED[lang]} | set(D.ANCHOR_FAST) | set(D.ANCHOR_GRID)
        else:
            assert voice == D.PROMPT_PILOT[lang][1] and set(arms) == {"A", D.CARRIED[lang]} | set(D.ANCHOR_CONTROL)
        for name in set(arms) & set(D.ANCHORED):
            r = arms[name]
            assert same(r) == same(a) and r["grid"] == {"mode": "whole", "split": {"anchor": "voice", "text": D.ANCHORED[name][0], "prompt": D.ANCHORED[name][1]}}
        if arms.get("H4V42", {}).get("grid"):
            x, v = arms["H4X42"], arms["H4V42"]
            assert same(x) == same(v) and {k: w for k, w in v["grid"].items() if k != "split"} == {k: w for k, w in x["grid"].items() if k != "split"}
            assert v["grid"]["split"] == {"anchor": "voice", "text": 4.0, "prompt": 2.0} and x["grid"]["split"] == [4.0, 2.0]
    slow = D.table(f"anchor_slow_{lang}_v1")
    by = {}
    for r in slow:
        if r["kind"] == "reply":
            by.setdefault((r["case"], r["rep"]), {})[r["arm"]] = r
    for arms in by.values():
        if arms.get("HtV42", {}).get("grid"):
            x, v = arms["HtX42"], arms["HtV42"]
            assert same(x) == same(v) and v["prompt_edit"] == D.TIGHT and v["grid"]["split"] == {"anchor": "voice", "text": 4.0, "prompt": 2.0}
    assert sum(r["kind"] == "calibration" for r in slow) == 16


def test_the_one_calls_room():
    """The ninth stage's second line: the phrases share the one call's own frames by text weight; the bound flags stay."""
    budget = [(37, False), (60, False), (20, True)]
    got = G.call_room(budget, [1.0, 2.0, 1.0], 100)
    assert [n for n, _ in got] == [25, 50, 25] and [f for _, f in got] == [False, False, True]
    assert sum(n for n, _ in G.call_room(budget, [3.3, 7.1, 0.4], 101)) == 101
    with pytest.raises(ValueError):
        G.call_room(budget, [1.0, 2.0], 100)
    assert "call" in G.ROOMS and "own" in G.ROOMS


def test_the_room_tables_change_only_the_room():
    for lang in ("ta", "hi"):
        by = {}
        for r in D.table(f"room_{lang}_v1"):
            if r["kind"] == "reply":
                by.setdefault((r["case"], r["rep"]), {})[r["arm"]] = r
        for arms in by.values():
            for name in [a for a in arms if a.endswith("r") and arms[a].get("grid")]:
                base = arms[name[:-1]]
                assert {k: v for k, v in arms[name].items() if k not in ("id", "arm", "grid")} == {k: v for k, v in base.items() if k not in ("id", "arm", "grid")}
                assert arms[name]["grid"] == dict(base["grid"], room="call")


def test_the_sixth_fresh_replies_are_asked_for_by_no_table_yet():
    """``cases_*_v8``, written on 21 Nov 2026 before any of the ninth stage's audio, for its held-out round alone."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith(("anchor_confirm_", "midroom_", "carry_")) for r in D.table(name)}
    assert not {"ta_v8", "hi_v8"} & used
    probe = [r for r in D.layer_held_out("probe", "ta", ("V42", "X42"), ("H4V42", "H4X42r"), "HtV42", cases_="ta_v8") if r["kind"] == "reply"]
    assert {r["cases"] for r in probe} == {"ta_v8"} and {r["arm"] for r in probe} >= {"A", "Pj", "V42", "X42", "H4V42", "H4X42r", "HtV42"}
    assert {r["arm"] for r in probe if r["voice"] in D.HELD_OUT_SLOW["ta"]} == {"A", "Pt", "HtV42"}
    for lang in ("ta", "hi"):
        kinds = [c["kind"] for c in C.load(f"{lang}_v8")]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)


def test_the_first_call_is_capped_at_a_phrase_mark():
    budget = [(60, False), (50, False), (40, False), (80, False), (30, False)]
    groups = [[0, 1, 2], [3, 4]]
    assert G.first_capped(groups, budget, None) == groups
    assert G.first_capped(groups, budget, 150) == groups                        # the first sentence fits
    assert G.first_capped(groups, budget, 125) == [[0, 1], [2], [3, 4]]         # cut at the last phrase mark within the cap
    assert G.first_capped(groups, budget, 30) == [[0], [1, 2], [3, 4]]          # at least one phrase
    assert G.first_capped([[0], [1, 2]], budget, 10) == [[0], [1, 2]]           # a first sentence of one phrase stays whole
    rows = [r for r in D.table("firstcap_ta_v1") if r["arm"] == "S4X42c" and r.get("grid")]
    assert rows and all(r["grid"] == dict(D.GRID["S4X42"], source="own", first_cap_s=5.0) for r in rows)
    plain = [r for r in D.table("firstcap_ta_v1") if r["arm"] == "S4X42p" and r.get("grid")]
    assert plain and all(r["grid"] == dict(D.GRID["S4X42"], source="own", first_cap_s=5.0, first_plain=True) for r in plain)


def test_the_four_row_split():
    """c + p(c - t) + x(t - u) + v(q - u): v = 0 is the eighth stage's split; as rows (1 + p) c + (x - p) t + v q - (x + v) u."""
    rng = np.random.default_rng(4)
    c, t, q, u = (np.log(rng.dirichlet(np.ones(7), size=(2, 5))) for _ in range(4))
    assert np.allclose(G.guided_both(c, t, q, u, 4.0, 2.0, 0.0), G.guided(c, t, u, 4.0, 2.0))
    for x, p, v in ((4.0, 2.0, 1.0), (4.0, 2.0, 2.0), (2.0, 2.0, 0.5)):
        assert np.allclose(G.guided_both(c, t, q, u, x, p, v), (1 + p) * c + (x - p) * t + v * q - (x + v) * u)
    assert G.anchor_of({"text": 4.0, "prompt": 2.0, "voice": 1.0}) == "both"
    assert G.pushes({"text": 4.0, "prompt": 2.0, "voice": 1.0}, 8) == (4.0, 2.0)
    with pytest.raises(ValueError):
        G.anchor_of({"anchor": "voice", "text": 4.0, "prompt": 2.0, "voice": 1.0})


def test_the_seventh_fresh_replies_are_asked_for_by_no_table_yet():
    """``cases_*_v9``, written on 21 Nov 2026 for the ninth stage's later held-out rounds, before any of their audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith("ninth_confirm_") for r in D.table(name)}
    assert not {"ta_v9", "hi_v9"} & used
    for lang in ("ta", "hi"):
        kinds = [c["kind"] for c in C.load(f"{lang}_v9")]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)


def test_the_push_towards_the_voice_alone_may_use_the_prompt_as_served():
    split = {"text": 4.0, "prompt": 2.0, "voice": 1.0, "voice_from": "served"}
    assert G.anchor_of(split) == "both_served" and G.anchor_of(dict(split, voice_from=None)) == "both"
    with pytest.raises(ValueError):
        G.anchor_of(dict(split, voice_from="elsewhere"))
    rows = [r for r in D.table("twoprompt_ta_v1") if r["arm"] == "HtW421" and r.get("grid")]
    assert rows and all(r["prompt_edit"] == D.TIGHT and r["grid"]["split"] == split for r in rows)


def test_the_eighth_fresh_replies_are_asked_for_by_no_table_yet():
    """``cases_*_v10``, written on 22 Nov 2026 for the ninth stage's later held-out rounds, before any of their audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith("tenth_confirm_") for r in D.table(name)}
    assert not {"ta_v10", "hi_v10"} & used
    for lang in ("ta", "hi"):
        kinds = [c["kind"] for c in C.load(f"{lang}_v10")]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)


def test_the_ninth_fresh_tamil_replies_are_asked_for_by_no_table_yet():
    """``cases_ta_v11``, written on 22 Nov 2026 for a later Tamil slow-prompt round, before any of its audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith("eleventh_confirm_") for r in D.table(name)}
    assert not {"ta_v11", "hi_v11"} & used
    for name in ("ta_v11", "hi_v11"):
        kinds = [c["kind"] for c in C.load(name)]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)


def test_the_tenth_fresh_replies_are_asked_for_by_the_replication_round_alone():
    used = {r["cases"] for name in D.DESIGNS if not name.startswith(("replicate_", "midroom_", "carry_")) for r in D.table(name)}
    assert not {"ta_v12", "hi_v12"} & used
    for lang in ("ta", "hi"):
        kinds = [c["kind"] for c in C.load(f"{lang}_v12")]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)
        arms = {r["arm"] for r in D.table(f"replicate_{lang}_v1") if r["kind"] == "reply"}
        assert arms == {"A", D.CARRIED[lang], "H4X42", {"ta": "S4X42pr", "hi": "S4X42p"}[lang], {"ta": "X42", "hi": "Y4205"}[lang]}


def test_the_middle_room():
    own = [(38, False), (60, False), (120, True)]
    call = [(22, False), (58, False), (121, True)]
    got = G.mid_room(own, call)
    assert [n for n, _ in got] == [29, 59, 121] and [f for _, f in got] == [False, False, True]
    assert "mid" in G.ROOMS


def test_the_eleventh_fresh_tamil_replies_are_asked_for_by_no_table_yet():
    """``cases_ta_v13``, written on 22 Nov 2026 with ten replies holding a phrase of two words, before any of its audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith(("midroom_confirm_", "carry_confirm_ta_", "served_")) for r in D.table(name)}
    assert "ta_v13" not in used
    cases = C.load("ta_v13")
    kinds = [c["kind"] for c in cases]
    assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 4)
    two = [c["id"] for c in cases if c["kind"] != "medium" and any(len(s["text"].split()) == 2 for s in D.carried_plan(C.handoff(c), "ta"))]
    assert len(two) >= 6


def test_the_first_call_is_plain_only_when_a_call_follows_it_under_several():
    assert G.plain_first(True, 1) and G.plain_first(True, 3)
    assert not G.plain_first(None, 3) and not G.plain_first(False, 2)
    assert not G.plain_first("several", 1) and G.plain_first("several", 2)
    with pytest.raises(ValueError):
        G.plain_first("first", 2)


def test_the_tenth_line_runs_the_slow_arrangement_one_call_per_sentence():
    """``sentslow_*_v1``: HtW331's holds and pushes under the tightened prompt, one call per sentence; the first call
    capped at 5 s and plain only when another follows; StW331pm with the middle room; nothing of a held-out set."""
    for lang in ("ta", "hi"):
        rows = D.table(f"sentslow_{lang}_v1")
        replies = [r for r in rows if r["kind"] == "reply"]
        assert {r["voice"] for r in rows} == {D.PROMPT_PILOT[lang][0]}
        assert {r["arm"] for r in replies} == {"A", D.CARRIED[lang][0] + "t", "Ht", "HtW331", "StW331p", "StW331pm"}
        assert {r["cases"] for r in replies} == {f"{lang}_v1", f"{lang}_v2", f"{lang}_v3", f"{lang}_v5"}
        assert {r["rep"] for r in replies} == {0, 1, 2}
        assert {r.get("prompt_edit") for r in replies if r["arm"] != "A"} == {"tight"}
        cal = [r for r in rows if r["kind"] == "calibration"]
        assert {r.get("prompt_edit") for r in cal} == {None, "tight"}
        w331 = {"text": 3.0, "prompt": 3.0, "voice": 1.0, "voice_from": "served"}
        for arm, room in (("StW331p", None), ("StW331pm", "mid")):
            grids = [r["grid"] for r in replies if r["arm"] == arm and r["grid"]]
            assert grids and all(g["mode"] == "sentences" and g["hold"] == "full" and g["source"] == "own" and g["first_cap_s"] == 5.0
                                 and g["first_plain"] == "several" and g["split"] == w331 and g.get("room") == room for g in grids)
        one = [r["grid"] for r in replies if r["arm"] == "HtW331" and r["grid"]]
        assert one and all(g["mode"] == "hold" and g["split"] == w331 and "room" not in g for g in one)
        assert any(r["case"].startswith(f"{lang}_mid") for r in replies if r["arm"] == "StW331p")


def test_the_fresh_replies_with_eight_messages_are_asked_for_by_no_table_yet():
    """``cases_ta_v14`` and ``cases_hi_v13``, written on 22 Nov 2026 with eight 15-25 s messages each, before any of their audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith(("sentslow_confirm_", "carry_confirm_slow_", "served_")) for r in D.table(name)}
    for lang, name in (("ta", "ta_v14"), ("hi", "hi_v13")):
        assert name not in used
        cases = C.load(name)
        kinds = [c["kind"] for c in cases]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 8)
        assert all(len(D.carried_plan(C.handoff(c), lang)) > 1 for c in cases if c["kind"] != "medium")


def test_the_tenth_lines_hindi_round_runs_the_carried_arm_on_the_fresh_replies_with_messages():
    """``sentslow_confirm_hi_v1``: StW331pm and HtW331 in the three held-out slow voices on ``cases_hi_v13`` (single
    replies and the eight 15-25 s messages), calibration of development replies under both prompts; Tamil carried nothing."""
    assert D.sentslow_choice()["hi"]["slow_sentence"] == "StW331pm" and D.sentslow_choice()["ta"]["slow_sentence"] is None
    assert D.sentslow_confirm("ta") == []
    rows = D.table("sentslow_confirm_hi_v1")
    replies = [r for r in rows if r["kind"] == "reply"]
    cal = [r for r in rows if r["kind"] == "calibration"]
    assert {r["voice"] for r in rows} == set(D.HELD_OUT_SLOW["hi"])
    assert {r["arm"] for r in replies} == {"A", "Ft", "HtW331", "StW331pm"} and {r["cases"] for r in replies} == {"hi_v13"}
    assert len(replies) == 30 * 3 * 3 * 4 and {r["rep"] for r in replies} == {0, 1, 2}
    assert {r["cases"] for r in cal} == {"hi_v1"} and {r.get("prompt_edit") for r in cal} == {None, "tight"} and len(cal) == 3 * 2 * 8
    fresh = {c["id"]: c["kind"] for c in C.load("hi_v13")}
    assert {fresh[r["case"]] for r in replies} == {"fact", "control", "medium"}
    grids = [r["grid"] for r in replies if r["arm"] == "StW331pm"]
    assert all(g and g["mode"] == "sentences" and g["room"] == "mid" and g["first_plain"] == "several" for g in grids)


def test_the_eleventh_line_runs_each_carried_arm_beside_its_twin_on_replies_read_before():
    """``carry_ta_v1`` (the Part 2 speaker, the ninth line's replies) and ``carry_slow_ta_v1`` (the slow development
    prompt, the tenth line's replies): every carried arm is its twin with ``carry=1`` and nothing else changed."""
    fast = D.table("carry_ta_v1")
    replies = [r for r in fast if r["kind"] == "reply"]
    assert {r["arm"] for r in replies} == {"A", "Pj", "H4X42", "S4X42pr", "S4X42pm", "S4X42prk", "S4X42pmk"}
    assert {r["cases"] for r in replies} == {"ta_v1", "ta_v6", "ta_v7", "ta_v8", "ta_v12"} and {r["voice"] for r in fast} == {D.PART2_VOICE["ta"]}
    assert {(r["case"], r["rep"]) for r in replies} == {(r["case"], r["rep"]) for r in D.table("midroom_ta_v1") if r["kind"] == "reply"}
    slow = [r for r in D.table("carry_slow_ta_v1") if r["kind"] == "reply"]
    assert {r["arm"] for r in slow} == {"A", "Pt", "HtW331", "StW331p", "StW331pm", "StW331pk", "StW331pmk"}
    assert {(r["case"], r["rep"]) for r in slow} == {(r["case"], r["rep"]) for r in D.table("sentslow_ta_v1") if r["kind"] == "reply"}
    for rows, pairs in ((replies, (("S4X42prk", "S4X42pr"), ("S4X42pmk", "S4X42pm"))), (slow, (("StW331pk", "StW331p"), ("StW331pmk", "StW331pm")))):
        by = {(r["case"], r["rep"], r["arm"]): r for r in rows}
        for k, twin in pairs:
            both = [(by[(c, rep, k)], by[(c, rep, twin)]) for (c, rep, a) in by if a == k]
            assert both and all(x["grid"] == (dict(y["grid"], carry=1) if y["grid"] else None) and x["seed"] == y["seed"] for x, y in both)


def test_the_tamil_round_on_the_eleventh_fresh_replies_judges_h4lc41r_and_s4x42pm():
    c = D.midroom_choice()["ta"]
    assert c["judged_architecture"] == ["H4Lc41r", "S4X42pm"] and "H4X42" in c["architecture"]
    rows = D.table("midroom_confirm_ta_v1")
    replies = [r for r in rows if r["kind"] == "reply"]
    assert {r["cases"] for r in replies} == {"ta_v13"} and {r["cases"] for r in rows if r["kind"] == "calibration"} == {"ta_v1"}
    assert {r["voice"] for r in rows} == {D.PART2_VOICE["ta"], "fleurs_ta"}
    assert {r["arm"] for r in replies} == {"A", "Pj", "H4Lc41r", "S4X42pm", "H4X42"} and {r["rep"] for r in replies} == {0, 1, 2}
    assert all(r["grid"] == dict(D.GRID["S4X42pm"], source="own") for r in replies if r["arm"] == "S4X42pm" and r["grid"])


def test_the_eleventh_lines_tamil_slow_round_runs_stw331pk_on_the_fresh_replies_with_messages():
    assert D.carry_choice()["ta"]["slow_sentence"] == "StW331pk"
    rows = D.table("carry_confirm_slow_ta_v1")
    replies = [r for r in rows if r["kind"] == "reply"]
    assert {r["voice"] for r in rows} == set(D.HELD_OUT_SLOW["ta"]) and {r["cases"] for r in replies} == {"ta_v14"}
    assert {r["arm"] for r in replies} == {"A", "Pt", "HtW331", "StW331pk"} and len(replies) == 30 * 3 * 3 * 4
    cal = [r for r in rows if r["kind"] == "calibration"]
    assert {r["cases"] for r in cal} == {"ta_v1"} and {r.get("prompt_edit") for r in cal} == {None, "tight"}
    assert all(g["carry"] == 1 and g["mode"] == "sentences" and "room" not in g for g in (r["grid"] for r in replies if r["arm"] == "StW331pk") if g)


def test_the_eleventh_lines_supplement_on_the_eleventh_fresh_tamil_replies_runs_s4x42prk_beside_its_twin():
    c = D.carry_choice()["ta"]
    assert c["judged_architecture"] == ["S4X42prk"] and set(c["architecture"]) == {"S4X42prk", "S4X42pr", "H4X42"}
    rows = D.table("carry_confirm_ta_v1")
    replies = [r for r in rows if r["kind"] == "reply"]
    assert {r["cases"] for r in replies} == {"ta_v13"} and {r["voice"] for r in rows} == {D.PART2_VOICE["ta"], "fleurs_ta"}
    assert {r["arm"] for r in replies} == {"A", "Pj", "S4X42prk", "S4X42pr", "H4X42"}
    round_ = {(r["case"], r["voice"], r["rep"]): r["seed"] for r in D.table("midroom_confirm_ta_v1") if r["kind"] == "reply"}
    assert all(round_[(r["case"], r["voice"], r["rep"])] == r["seed"] for r in replies)      # the round's seeds


def test_the_fresh_replies_hi_v14_and_ta_v15_are_asked_for_by_no_table_yet():
    """``cases_hi_v14`` and ``cases_ta_v15``, written on 23 Nov 2026 with eight 15-25 s messages each, before any of their audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith(("sentslow_replicate_", "served_")) for r in D.table(name)}
    for lang, name in (("hi", "hi_v14"), ("ta", "ta_v15")):
        assert name not in used
        cases = C.load(name)
        kinds = [c["kind"] for c in cases]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 8)
        assert all(len(D.carried_plan(C.handoff(c), lang)) > 1 for c in cases if c["kind"] != "medium")


def test_the_tenth_lines_hindi_replication_runs_stw331pm_unchanged_on_hi_v14():
    rows = D.table("sentslow_replicate_hi_v1")
    replies = [r for r in rows if r["kind"] == "reply"]
    assert {r["voice"] for r in rows} == set(D.HELD_OUT_SLOW["hi"]) and {r["cases"] for r in replies} == {"hi_v14"}
    assert {r["arm"] for r in replies} == {"A", "Ft", "HtW331", "StW331pm"} and len(replies) == 30 * 3 * 3 * 4
    first = {r["arm"]: r["grid"] for r in D.table("sentslow_confirm_hi_v1") if r["kind"] == "reply" and r["grid"]}
    assert all(r["grid"] == first[r["arm"]] for r in replies if r["grid"])                    # the arms unchanged


def test_the_twelfth_line_floors_only_the_phrases_holding_a_spelled_code():
    """``served_*_v1``: the slow development prompt on the read replies ``cases_*_v13`` and ``_v14``; each floored arm is
    its twin with ``served_floor`` on the phrases that hold a spelled code, and nothing else changed; ``cases_ta_v15``
    stays unread."""
    for lang in ("ta", "hi"):
        rows = [r for r in D.table(f"served_{lang}_v1") if r["kind"] == "reply"]
        assert {r["voice"] for r in rows} == {D.PROMPT_PILOT[lang][0]} and {r["cases"] for r in rows} == {f"{lang}_v13", f"{lang}_v14"}
        by = {(r["case"], r["rep"], r["arm"]): r for r in rows}
        changed = 0
        for k, twin in (("HtW331c", "HtW331"), ("StW331pkc", "StW331pk")):
            for (c, rep, a), x in by.items():
                if a != k:
                    continue
                y = by[(c, rep, twin)]
                assert x["grid"] == y["grid"] and x["seed"] == y["seed"] and x.get("prompt_edit") == y.get("prompt_edit")
                strip = lambda segs: [{q: v for q, v in s_.items() if q != "served_floor"} for s_ in segs or []]
                assert strip(x["segments"]) == strip(y["segments"])
                changed += x["segments"] != y["segments"] or x.get("served_floor") != y.get("served_floor")
        assert changed > 0


def test_the_fresh_replies_hi_v15_are_asked_for_by_no_table_yet():
    """``cases_hi_v15``, written on 23 Nov 2026 with eight 15-25 s messages, before any of its audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith("served_confirm_") for r in D.table(name)}
    assert "hi_v15" not in used
    cases = C.load("hi_v15")
    kinds = [c["kind"] for c in cases]
    assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 8)
    assert all(len(D.carried_plan(C.handoff(c), "hi")) > 1 for c in cases if c["kind"] != "medium")


def test_the_twelfth_lines_round_runs_stw331pkc_beside_its_twin_on_the_fresh_replies():
    for lang in ("ta", "hi"):
        c = D.served_choice()[lang]
        assert c["slow_sentence"] == "StW331pkc" and c["twin"] == "StW331pk" and c["fresh"] == f"{lang}_v15"
        rows = D.table(f"served_confirm_{lang}_v1")
        replies = [r for r in rows if r["kind"] == "reply"]
        assert {r["voice"] for r in rows} == set(D.HELD_OUT_SLOW[lang]) and {r["cases"] for r in replies} == {f"{lang}_v15"}
        assert {r["arm"] for r in replies} == {"A", D.CARRIED[lang][0] + "t", "HtW331", "StW331pk", "StW331pkc"}
        assert len(replies) == 30 * 3 * 3 * 5 and {r["cases"] for r in rows if r["kind"] == "calibration"} == {f"{lang}_v1"}
        used = {r["cases"] for name in D.DESIGNS if not name.startswith(("served_confirm_", "served_")) for r in D.table(name)}
        assert f"{lang}_v15" not in used


def test_the_fresh_replies_ta_v16_and_hi_v16_are_asked_for_by_no_table_yet():
    """``cases_ta_v16`` and ``cases_hi_v16``, written on 24 Nov 2026 with eight 15-25 s messages each, before any of their audio."""
    used = {r["cases"] for name in D.DESIGNS if not name.startswith("served_replicate_") for r in D.table(name)}
    for lang, name in (("ta", "ta_v16"), ("hi", "hi_v16")):
        assert name not in used
        cases = C.load(name)
        kinds = [c["kind"] for c in cases]
        assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16, 6, 8)
        assert all(len(D.carried_plan(C.handoff(c), lang)) > 1 for c in cases if c["kind"] != "medium")


def test_the_twelfth_lines_replication_runs_the_rounds_arms_unchanged_on_v16():
    for lang in ("ta", "hi"):
        rows = [r for r in D.table(f"served_replicate_{lang}_v1") if r["kind"] == "reply"]
        assert {r["cases"] for r in rows} == {f"{lang}_v16"} and {r["voice"] for r in rows} == set(D.HELD_OUT_SLOW[lang])
        assert {r["arm"] for r in rows} == {"A", D.CARRIED[lang][0] + "t", "HtW331", "StW331pk", "StW331pkc"} and len(rows) == 30 * 3 * 3 * 5
        before = {r["arm"]: r["grid"] for r in D.table(f"served_confirm_{lang}_v1") if r["kind"] == "reply" and r["grid"]}
        assert all(r["grid"] == before[r["arm"]] for r in rows if r["grid"])
