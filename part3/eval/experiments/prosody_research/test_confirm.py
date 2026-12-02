"""The confirmation's written criteria, applied to made-up tables: each one fails when its own figure crosses its bar."""
from eval.experiments.prosody_research import confirm as F


def interval(mean, lo, hi, n=16):
    return {"mean": mean, "lo": lo, "hi": hi, "n": n}


def asr(arm, kind, heard, of, dropped=0, repeated=0, fused=0, separate=0, absent=0, case="m1"):
    return {"arm": arm, "kind": kind, "case": case, "facts_heard": str(heard), "facts": str(of), "dropped_phrases": str(dropped), "repeated_words": str(repeated),
                "endings_fused": str(fused), "endings_separate": str(separate), "endings_absent": str(absent)}


def clip(arm, rate, kind="fact"):
    return {"arm": arm, "kind": kind, "articulation_rate": str(rate), "aligned": "True"}


def voice(unmarked_hi=0.05, inside_hi=0.0, heard=60, long_heard=45, ceiling_unmarked_hi=0.0, ceiling_rate=5.2, ceiling_heard=60):
    pooled = {"Pj - A": {"unmarked_pauses": interval(-0.1, -0.2, unmarked_hi), "inside_group_pauses": interval(0.0, 0.0, inside_hi),
                             "marked_pause_share": interval(0.45, 0.28, 0.63)},
              "Pj - Mj": {"marked_pause_share": interval(0.26, 0.10, 0.43)},
              "Bj - A": {"unmarked_pauses": interval(-0.3, -0.5, ceiling_unmarked_hi), "group_edge_pauses": interval(-0.2, -0.4, 0.0)},
              "Bj - Nj": {"unmarked_pauses": interval(-0.1, -0.2, 0.0), "marked_pause_share": interval(0.3, 0.1, 0.5)}}
    rows = [asr("A", "fact", 57, 63, fused=35, separate=14, absent=14), asr("Pj", "fact", heard, 63, fused=60, separate=2, absent=1),
            asr("A", "medium", 35, 45, dropped=6), asr("Pj", "medium", long_heard, 45), asr("Bj", "fact", ceiling_heard, 63), asr("Bj", "medium", 45, 45)]
    return {"pooled": pooled, "asr": rows, "clips": [clip("A", 3.4), clip("Pj", 3.5), clip("Bj", ceiling_rate)], "run": "r", "job": "1", "seconds_per_weight": 0.1}


def flags(judged):
    return {name.split()[0]: flag for name, (flag, _) in judged.items()}


def test_every_written_criterion_holds_on_a_clean_voice_and_reports_its_figures():
    judged = F.judge(voice(), "Pj")
    assert flags(judged) == {"1": True, "2": True, "3": True, "4": None, "5": True, "6": None}
    assert judged["1 facts heard, single"][1] == "60 against 57 of 63"
    assert judged["6 endings on the stem"][1] == "60 against 35 of 63"


def test_each_criterion_fails_on_its_own_bar():
    assert flags(F.judge(voice(heard=54), "Pj"))["1"] is False                # more than 2 facts fewer than A
    assert flags(F.judge(voice(heard=55), "Pj"))["1"] is True
    assert flags(F.judge(voice(unmarked_hi=0.16), "Pj"))["2"] is False        # the upper end of the interval, not the mean
    assert flags(F.judge(voice(inside_hi=0.11), "Pj"))["3"] is False
    assert flags(F.judge(voice(long_heard=34), "Pj"))["5"] is False           # below A on the longer messages
    assert flags(F.judge(voice(long_heard=35), "Pj"))["5"] is True


def test_the_ceiling_is_judged_on_pauses_facts_and_a_native_rate():
    ok = flags(F.judge_ceiling(voice(), "ta"))
    assert ok == {"1": True, "2": None, "3": True, "4": True, "5": None}
    assert flags(F.judge_ceiling(voice(ceiling_unmarked_hi=0.2), "ta"))["1"] is False
    assert flags(F.judge_ceiling(voice(ceiling_heard=54), "ta"))["3"] is False
    assert flags(F.judge_ceiling(voice(ceiling_rate=3.9), "ta"))["4"] is False    # slower than nine in ten native utterances
    assert flags(F.judge_ceiling(voice(ceiling_rate=6.5), "ta"))["4"] is False


def test_longer_messages_are_also_counted_one_by_one():
    rows = [asr("A", "medium", 3, 5, case="m1"), asr("Pj", "medium", 5, 5, case="m1"), asr("A", "medium", 4, 4, case="m2"),
            asr("Pj", "medium", 4, 4, case="m2"), asr("A", "long", 6, 6, case="m3"), asr("Pj", "long", 5, 6, case="m3")]
    assert F.by_message(rows, "Pj", "A", F.LONGER) == (1, 1, 1)


def test_the_slow_prompt_pilot_chooses_the_arm_that_holds_everywhere_and_prefers_the_voice_rate_on_a_tie():
    from eval.experiments.prosody_research import slow_pilot as S

    def one(ok, fall):
        return {"1 facts and codes": (ok, ""), "2 unmarked pauses": (True, ""), "3 pauses inside a fact": (True, ""), "fall": fall, "rate": 4.5}
    judged = {"v1": {"B45": one(True, -3.0), "Bj": one(False, -5.0), "Vj": one(True, -2.9)},
              "v2": {"B45": one(True, -2.0), "Bj": one(True, -2.2), "Vj": one(True, -1.9)}}
    assert S.choose(judged, ["B45", "Bj", "Vj"])[0] == "Vj"                  # B45 falls most among those that hold; Vj is within the tie
    judged["v1"]["Vj"] = one(True, -1.0)
    judged["v2"]["Vj"] = one(True, -1.0)
    assert S.choose(judged, ["B45", "Bj", "Vj"])[0] == "B45"
    judged["v2"]["B45"] = one(False, -2.0)
    judged["v1"]["Vj"] = one(False, -1.0)
    assert S.choose(judged, ["B45", "Bj", "Vj"])[0] is None                  # nothing holds in every voice
    assert S.choose(judged, ["B45", "Bj", "Vj"], need_all=False)[0] is None  # two voices: "two of three" still needs both


def test_the_prompt_pilot_asks_three_things_of_a_slow_voice_and_no_harm_of_a_control():
    from eval.experiments.prosody_research import prompt_pilot as P

    def one(unmarked_hi=-0.2, heard=62, inside=(3, 100)):
        pooled = {"Pt - A": {"unmarked_pauses": interval(-1.0, -1.5, unmarked_hi), "inside_group_pauses": interval(-0.2, -0.4, 0.03)}}
        rows = [asr("A", "fact", 62, 63), asr("Pt", "fact", heard, 63), asr("A", "medium", 40, 45), asr("Pt", "medium", 41, 45)]
        for r in rows:
            r.update(codes="9", codes_exact="8")
        return {"pooled": pooled, "asr": rows, "clips": []}, {"A": {"inside": (10, 100)}, "Pt": {"inside": inside}}

    v, rows = one()
    assert P.holds(P.judge(v, rows, "Pt", control=False))                     # an interval that touches zero no longer fails criterion 3
    assert not P.holds(P.judge(*one(inside=(11, 100)), "Pt", control=False))  # a larger share of the places inside a fact does
    assert not P.holds(P.judge(*one(unmarked_hi=0.0), "Pt", control=False))
    assert not P.holds(P.judge(*one(heard=59), "Pt", control=False))
    assert P.holds(P.judge(*one(unmarked_hi=0.10), "Pt", control=True)) and not P.holds(P.judge(*one(unmarked_hi=0.11), "Pt", control=True))
    assert list(P.judge(v, rows, "Pt", control=True)) == ["1 facts and codes", "2 unmarked pauses, no harm", "fall"]
    assert P.arm_of("tight", "v3_gu_female_gu_ta") == "Pt" and P.arm_of("tight", "fleurs_hi") == "Ft" and P.arm_of("V9", "fleurs_hi") == "V9"
    # in a control a candidate is judged against the carried plan under the served prompt, in a slow voice against A
    assert P.base_of("tight", "fleurs_ta") == "Pj" and P.base_of("tight", "fleurs_hi") == "Fj"
    assert P.base_of("V9", "fleurs_ta") == "Pj" and P.base_of("V9", "fleurs_hi") == "Fj"
    assert P.base_of("V9", "v3_gu_female_gu_hi") == "A" and P.base_of("tight", "v3_gu_female_gu_ta") == "A"
    v["pooled"]["Pt - Pj"] = {"unmarked_pauses": interval(0.0, 0.0, 0.0), "inside_group_pauses": interval(0.0, 0.0, 0.0)}
    v["asr"] += [asr("Pj", "fact", 62, 63), asr("Pj", "medium", 30, 45)]
    for r in v["asr"][-2:]:
        r.update(codes="9", codes_exact="8")
    assert P.holds(P.judge(v, rows, "Pt", control=True, base="Pj"))
    assert "41 against 30 of 45" in P.judge(v, rows, "Pt", control=True, base="Pj")["1 facts and codes"][1]


def test_the_prompt_pilot_carries_a_candidate_only_when_every_voice_agrees():
    from eval.experiments.prosody_research import prompt_pilot as P

    def one(ok, fall):
        return {"1 facts and codes": (ok, ""), "2 unmarked pauses": (True, ""), "fall": fall}
    judged = {"v3_x_ta": {"tight": one(True, -2.0), "V9": one(True, -2.2)}, "v3_x_hi": {"tight": one(True, -0.6), "V9": one(True, -0.6)},
              "fleurs_ta": {"tight": one(True, 0.0), "V9": one(True, 0.0)}, "fleurs_hi": {"tight": one(True, 0.0), "V9": one(True, 0.0)}}
    assert P.choose(judged)[0] == "tight"                                    # within the tie, the one that needs no measurement
    judged["v3_x_ta"]["V9"] = one(True, -2.8)
    assert P.choose(judged)[0] == "V9"                                       # a mean fall more than 0.25 larger
    judged["fleurs_hi"]["V9"] = one(False, 0.0)
    assert P.choose(judged)[0] == "tight"                                    # harm in a control rules a candidate out
    judged["v3_x_hi"]["tight"] = one(False, -0.6)
    assert P.choose(judged)[0] is None
    assert P.held_out({"v3_a_ta": {"tight": one(True, -1)}, "v3_b_ta": {"tight": one(True, -1)}, "v3_c_ta": {"tight": one(False, -1)},
                       "v3_a_hi": {"tight": one(True, -1)}, "v3_b_hi": {"tight": one(False, -1)}, "v3_c_hi": {"tight": one(False, -1)}}, "tight")[0] is False


def test_speaker_similarity_is_compared_reply_by_reply_against_the_base_arm():
    from eval.experiments.prosody_research import speaker_check as K
    rows = []
    for case, shift in (("c1", 0.00), ("c2", -0.04), ("c3", -0.02)):
        for rep in range(3):
            rows.append({"run": "r", "voice": "v", "arm": "A", "case": case, "rep": rep, "kind": "fact", "similarity": 0.60 + 0.01 * rep})
            rows.append({"run": "r", "voice": "v", "arm": "At", "case": case, "rep": rep, "kind": "fact", "similarity": 0.60 + 0.01 * rep + shift})
    rows.append({"run": "r", "voice": "v", "arm": "At", "case": "m1", "rep": 0, "kind": "medium", "similarity": 0.10})     # not a single reply
    got = {r["arm"]: r for r in K.summary(rows)}
    assert got["A"]["clips"] == 9 and got["A"]["under_bar"] == 0 and "difference" not in got["A"]
    assert got["At"]["difference"]["n"] == 3 and abs(got["At"]["difference"]["mean"] + 0.02) < 1e-6
    assert got["At"]["under_bar"] == 0 and K.summary(rows, kinds=("medium",))[0]["under_bar"] == 1
    assert "| r | v | At | 9 |" in K.table(rows)

