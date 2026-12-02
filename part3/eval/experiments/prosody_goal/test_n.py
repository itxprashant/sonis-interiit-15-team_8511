"""The next block's probes N1-N4 (Amendment N-1): reply sets, tables, text operations, report arithmetic, packs (CPU).

    PYTHONPATH=/tmp/pt:. .venv-l1/bin/python -m pytest eval/experiments/prosody_goal/test_n.py frontend/handoff/tests -q
"""
import json
import wave
from types import SimpleNamespace

import pytest
from frontend.handoff import letters
from frontend.regex_based.verbalisers import tamil as TA

from eval.experiments.prosody_goal import design_goal as G
from eval.experiments.prosody_goal import n_ops as N
from eval.experiments.prosody_goal import n_pack as NP
from eval.experiments.prosody_goal import n_report as NR
from eval.experiments.prosody_goal import refreeze as R
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D

ALL = [("n1", "hi"), ("n1", "ta"), ("n2", "hi"), ("n2", "ta"), ("n3", "ta"), ("n4", "hi"), ("n4", "ta")]
VARY = {"id", "arm", "note", "planned_cuts", "text", "segments", "align_words", "align_origin", "split", "same_as", "min_seconds", "max_seconds", "syllables", "grid"}


@pytest.fixture(scope="module")
def tables():
    return {f"{p}_{l}": D.table(f"{p}_{l}_v1") for p, l in ALL}


def replies(rows):
    return [r for r in rows if r["kind"] == "reply"]


def cells(rows):
    out = {}
    for r in replies(rows):
        out.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    return out


def words_of(row):
    return row["text"].split()


# ------------------------------------------------------------------------------------------------------------ reply sets
@pytest.mark.parametrize("probe,lang", ALL)
def test_reply_sets_are_study_sets_v1_to_v14_as_v5_copies(probe, lang):
    rows = list(C.load(f"{lang}_{probe}"))
    assert len({r["id"] for r in rows}) == len(rows) and 16 <= len(rows) <= 60
    assert {r["source_set"] for r in rows} <= {f"v{k}" for k in range(1, 15)}
    assert all(r["id"].split("~")[0].split(":")[0] == r["source_set"] for r in rows)
    for r in rows:
        assert C.handoff(r).text("current") == r["expected"] and all(C.facts_said(r, r["expected"]))
    if probe in ("n2", "n3"):
        assert len({r["text"] for r in rows}) == len(rows)


@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_n1_pairs_each_question_with_its_statement_twin(lang):
    rows = {r["id"]: r for r in C.load(f"{lang}_n1")}
    twins = [r for r in rows.values() if r["id"].endswith("~st")]
    qs = [r for r in rows.values() if not r["id"].endswith("~st")]
    assert len(qs) == len(twins) == R.N_SIZE["n1"] and all(r["final"] == "question" and r["expected"].rstrip().endswith("?") for r in qs)
    for t in twins:
        q = rows[t["twin_of"]]
        assert t["control_of"] == q["id"] and t["final"] == "statement" and t["expected"].rstrip().endswith((".", "।"))
        assert letters(t["expected"]) == letters(q["expected"]) and t["facts"] == q["facts"] and t["labels"] == q["labels"]
        assert t["text"][:-1] == q["text"].rstrip()[:-1]


def test_n2_sets_hold_the_declared_readings():
    hi, ta = list(C.load("hi_n2")), list(C.load("ta_n2"))
    assert all(R.has_double(r) for r in hi) and len(ta) == R.N_SIZE["n2"]
    assert sum(R.has_double(r) for r in ta) >= 10 and sum(R.has_long_compound(r) for r in ta) >= 10
    assert all(R.has_double(r) or R.has_long_compound(r) for r in ta)
    assert all(r["expected"].count(",") >= 2 and r["kind"] == "fact" for r in C.load("ta_n3"))


def test_n4_set_is_thirty_fact_replies_of_the_a1_copies_and_messages():
    for lang in ("hi", "ta"):
        rows = list(C.load(f"{lang}_n4"))
        a1 = {r["id"] for r in C.load(f"{lang}_a1")}
        assert [r["kind"] for r in rows].count("fact") == 30 and [r["kind"] for r in rows].count("medium") == R.N4_MESSAGES
        assert {r["id"] for r in rows if r["kind"] == "fact"} <= a1


# ------------------------------------------------------------------------------------------------------------ N1 tables
@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_n1_arms_and_texts(tables, lang):
    rows = tables[f"n1_{lang}"]
    by = cells(rows)
    assert {r["voice"] for r in replies(rows)} == {D.PART2_VOICE[lang]} and {r["rep"] for r in replies(rows)} == {0}
    for (case, voice, rep), arms in by.items():
        assert {r["seed"] for r in arms.values()} == {D.seed_for(case, voice, rep)}
        if case.endswith("~st"):
            assert set(arms) == {"A", "B"}
            continue
        assert set(arms) == {"A", "B", "Aqq", "Anoq"}
        a = arms["A"]["text"]
        assert arms["Aqq"]["text"] == a + "?" and arms["Anoq"]["text"] == a[:-1] and a.endswith("?")
        assert letters(arms["Aqq"]["text"]) == letters(arms["Anoq"]["text"]) == letters(a)
        assert arms["Aqq"]["segments"] is None and arms["Anoq"]["segments"] is None
        assert arms["B"]["text"] != "" and letters(arms["B"]["text"]) == letters(a)
    assert len(by) == 40 and sum(1 for r in replies(rows) if r["arm"] == "Aqq") == 20
    assert all("planned_cuts" in r for r in replies(rows))
    assert all(r["planned_cuts"] == [] for r in replies(rows) if not r["segments"])
    assert {r["kind"] for r in rows} <= {"reply", "calibration"} and (lang == "hi") == any(r["kind"] == "calibration" for r in rows)


@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_n1_B_is_the_studys_fast_arrangement_and_the_twin_differs_by_one_mark(tables, lang):
    ix = {(r["case"], r["arm"]): r for r in replies(tables[f"n1_{lang}"])}
    for (case, arm), r in ix.items():
        if arm == "B":
            assert r["grid"] is None or r["grid"]["mode"] == "sentences" and lang == "hi"
            assert lang == "ta" and not r["grid"] or lang == "hi"
        if case.endswith("~st") and arm == "A":
            q = ix[(case[:-3], "A")]
            assert r["text"][:-1] == q["text"][:-1] and q["text"][-1] == "?" and r["text"][-1] in ".।"


# ------------------------------------------------------------------------------------------------------------ N2
def test_n2_hindi_B_dbl_changes_only_the_first_word_of_each_doubled_digit_pair(tables):
    rows = tables["n2_hi"]
    by = cells(rows)
    assert len(by) == 16 and all(set(a) == {"B", "B_dbl"} for a in by.values()) and {r["voice"] for r in replies(rows)} == {D.PART2_VOICE["hi"]}
    for arms in by.values():
        b, d = arms["B"], arms["B_dbl"]
        wb, wd = words_of(b), words_of(d)
        assert len(wb) == len(wd) and {r["seed"] for r in arms.values()} == {b["seed"]} and b["planned_cuts"] == d["planned_cuts"]
        diff = [(x, y) for x, y in zip(wb, wd) if x != y]
        assert diff and all(y.strip(",.;").lower() == "double" and x.strip(",.;").lower() in N.DIGIT_WORDS for x, y in diff)
        assert N.digits_of(wb) == N.digits_of(wd)                                      # the same digits in the same order
        assert len(d["align_words"]) == len(b["text"].split()) and d["align_words"].count("double") == len(diff)
        for sb, sd in zip(b["segments"] or [], d["segments"] or []):
            assert len(sb["text"].split()) == len(sd["text"].split()) and sb["words"] == sd["words"] and sb["pause_after_s"] == sd["pause_after_s"]


def test_n2_tamil_arms_differ_as_declared(tables):
    rows = tables["n2_ta"]
    by = cells(rows)
    assert sum("B_dbl" in a for a in by.values()) == sum(R.has_double(r) for r in C.load("ta_n2")) and sum("B_split" in a for a in by.values()) >= 10
    for (case, voice, rep), arms in by.items():
        b = arms["B"]
        if "B_split" in arms:
            s = arms["B_split"]
            text, done = N.split_text(b["text"])
            aligned, origin = N.split_words(spoken(case))
            assert s["text"] == text and done and s["split"] == done and s["align_words"] == aligned and s["align_origin"] == origin
            assert len(aligned) > len(spoken(case)) and s["planned_cuts"] == b["planned_cuts"] and s["seed"] == b["seed"]
            for w, parts in done.items():
                assert N.ta_value(parts.split()) == N.ta_value([w]) is not None and len(w) >= N.SPLIT_MIN_CHARS and len(parts.split()) == 2
            for sb, ss in zip(b["segments"] or [], s["segments"] or []):
                assert sb["words"] == ss["words"] and sb["pause_after_s"] == ss["pause_after_s"] and N.split_text(sb["text"])[0] == ss["text"]
        if "B_dbl" in arms:
            d = arms["B_dbl"]
            assert N.digits_of(words_of(d)) == N.digits_of(words_of(b)) and len(words_of(d)) == len(words_of(b)) and d["planned_cuts"] == b["planned_cuts"]


def spoken(case_id):
    case = next(c for c in C.load("ta_n2") if c["id"] == case_id)
    return G.spoken_words(C.handoff(case))


def test_n2_split_keeps_the_value_of_every_tamil_cardinal():
    table = N.split_table()
    assert table and all(len(w) >= N.SPLIT_MIN_CHARS for w in table)
    checked = split = 0
    for n in list(range(1, 100000, 3)) + [10 ** 5 + 15000, 2 * 10 ** 5 + 25003, 10 ** 7 + 54000 + 7]:
        words = TA.cardinal(n).split()
        assert N.ta_value(words) == n
        parts, origin = N.split_words(words)
        assert N.ta_value(parts) == n and len(parts) == len(origin) >= len(words) and sorted(set(origin)) == list(range(len(words)))
        checked += 1
        split += len(parts) > len(words)
    assert checked > 30000 and split > 1000


def test_n2_split_examples():
    assert N.split_words(["இருபத்தைந்தாயிரம்"])[0] == ["இருபத்தைந்து", "ஆயிரம்"]
    assert N.split_words(["தொண்ணூற்றொன்பது"])[0] == ["தொண்ணூறு", "ஒன்பது"]
    assert N.split_text("ரூபாய் ஐம்பத்துநான்காயிரத்துத், ஆகும்.")[0] == "ரூபாய் ஐம்பத்துநான்கு ஆயிரத்துத், ஆகும்."
    assert N.split_words(["இரண்டாயிரத்து"])[0] == ["இரண்டாயிரத்து"]                    # under 15 characters: not a long compound
    assert N.ta_value(["இருபத்தைந்து", "ஆயிரத்து", "நூற்று", "ஐம்பது"]) == 25150


def test_double_reading_and_digit_helpers():
    h = C.handoff(next(c for c in C.load("hi_n2") if c["id"] == "v1:hi02"))
    assert [h.tokens[i].core for i in N.doubled_digit_pairs(h)] == ["zero"]
    d = N.double_reading(h)
    assert [t.core for t in d.tokens][:0] == [] and len(d.tokens) == len(h.tokens) and "double zero four five one two" in d.text("current")
    assert letters(d.text("current")).replace("double", "zero") == letters(h.text("current"))
    assert N.digits_of(["double", "zero", "four", "triple", "five"]) == list("004555") and N.digits_of(["two", "two"]) == list("22")
    assert N.expand_double("it is double two six") == "it is two two six" and N.expand_double("डबल जीरो चार") == "जीरो जीरो चार"
    assert N.expand_double("no change") == "no change"


# ------------------------------------------------------------------------------------------------------------ N3
def test_n3_arms_change_only_the_plan(tables):
    rows = tables["n3_ta"]
    by = cells(rows)
    assert {r["voice"] for r in replies(rows)} == {D.PART2_VOICE["ta"], D.PROMPT_PILOT["ta"][0]} and len(by) == 48
    for (case, voice, rep), arms in by.items():
        assert set(arms) == {"Pj", "Pj_min3", "Pj_major"} and {r["seed"] for r in arms.values()} == {D.seed_for(case, voice, rep)}
        base = arms["Pj"]
        for r in arms.values():
            assert letters(r["text"]) == letters(base["text"]) and r["gen"] == {} and r["speed"] is None and r["prompt_edit"] is None and not r["grid"]
            assert "planned_cuts" in r and (r["planned_cuts"] == [] or r["segments"])
            if r["segments"]:
                assert r["planned_cuts"] == [s["words"][1] for s in r["segments"][:-1]]
                assert letters("".join(s["text"] for s in r["segments"])) == letters(base["text"])
                assert r["segments"][0]["words"][0] == 0
        assert set(arms["Pj_min3"]["planned_cuts"]) <= set(base["planned_cuts"]) and set(arms["Pj_major"]["planned_cuts"]) <= set(base["planned_cuts"])
        for s in (arms["Pj_min3"]["segments"] or [])[:]:
            n = s["words"][1] - s["words"][0] + 1
            assert n >= 3 or len(arms["Pj_min3"]["segments"]) == 1
        assert all(s["end_mark"] in ("major", "end") for s in (arms["Pj_major"]["segments"] or []))
    assert any(a["Pj_min3"].get("same_as") for a in by.values()) and any(not a["Pj_min3"].get("same_as") for a in by.values())     # identical plans are not generated twice


def test_merge_short_merges_into_the_next_phrase_and_a_short_last_into_the_previous():
    row = lambda a, b, t, m, p: {"text": t, "words": [a, b], "end_mark": m, "pause_after_s": p, "scale": 1.0}
    rows = [row(0, 0, "A,", "minor", .3), row(1, 4, "b c d e.", "major", .5), row(5, 6, "f g,", "minor", .3), row(7, 9, "h i j,", "minor", .3), row(10, 11, "k l.", "end", 0.0)]
    got = N.merge_short(rows)
    assert [(r["words"], r["text"], r["end_mark"], r["pause_after_s"]) for r in got] == [([0, 4], "A, b c d e.", "major", .5), ([5, 11], "f g, h i j, k l.", "end", 0.0)]
    assert N.merge_short(rows[:1]) == rows[:1] and N.merge_short(rows, 1) == rows and rows[0]["text"] == "A,"                       # the input is not changed


# ------------------------------------------------------------------------------------------------------------ N4
@pytest.mark.parametrize("lang", ["hi", "ta"])
def test_n4_is_B_under_the_two_prompts(tables, lang):
    rows = tables[f"n4_{lang}"]
    by = cells(rows)
    assert len(by) == 72 and {r["arm"] for r in replies(rows)} == {"B"} and {r["voice"] for r in replies(rows)} == {D.PART2_VOICE[lang], "member_k_zeroshot"}
    for (case, voice, rep), arms in by.items():
        other = by[(case, "member_k_zeroshot" if voice != "member_k_zeroshot" else D.PART2_VOICE[lang], rep)]["B"]
        r = arms["B"]
        assert r["text"] == other["text"] and r["segments"] == other["segments"] and r["planned_cuts"] == other["planned_cuts"] and "planned_cuts" in r
    assert (lang == "hi") == any(r["kind"] == "calibration" for r in rows)
    if lang == "hi":
        assert {r["voice"] for r in rows if r["kind"] == "calibration"} == {D.PART2_VOICE["hi"], "member_k_zeroshot"}


# ------------------------------------------------------------------------------------------------------------ sizes
def test_table_sizes_and_the_gpu_budget(tables):
    sizes = {k: len(v) for k, v in tables.items()}
    assert sizes == {"n1_hi": 128, "n1_ta": 120, "n2_hi": 40, "n2_ta": 50, "n3_ta": 144, "n4_hi": 88, "n4_ta": 72}
    est = {k: G.n_estimate(v, k.split("_")[1]) for k, v in tables.items()}
    assert sum(e["wall_hours"] for e in est.values()) < 2.5 and all(e["suggested_walltime_hours"] <= 0.5 for e in est.values())
    assert {"n1_hi_v1", "n2_ta_v1", "n3_ta_v1", "n4_hi_v1"} <= set(D.names()) and "n1_hi_v1" not in D.DESIGNS


def test_existing_tables_are_untouched():
    assert "a1_ta_v1" in D.names() and "s5_hi_v1" in D.names()


# ------------------------------------------------------------------------------------------------------------ report
def fake_run(times, silences=(), origin=None, planned=(), segments=None, f0=None):
    al = {"dual": {"times": times, "confidence": [0.9] * len(times)}, "silences": [list(s) for s in silences], "seconds": times[-1][1] + 0.1}
    case = {"boundaries": [{"left": i, "right": i + 1, "index": i, "in_group": False, "group_edge": False, "switch": False, "glued": False, "mark": "minor" if i == 1 else "none",
                                 "source_mark": "minor" if i == 1 else "none", "marks": ""} for i in range(4)], "typ": [None] * 5, "words": list("abcde")}
    case["boundaries"][2].update(in_group=True)
    case["typ"][2] = case["typ"][3] = "ID"
    run = SimpleNamespace(align={"c": al}, cases={"c": case}, f0={"c": f0} if f0 else {})
    req = {"case": "c", "planned_cuts": list(planned), "segments": segments, "align_origin": origin}
    return run, req


def test_boundary_rows_classify_and_count_pauses():
    times = [(0, .3), (.4, .7), (1.2, 1.5), (1.55, 1.8), (2.4, 2.7)]
    run, req = fake_run(times, silences=[(.7, 1.2), (1.8, 2.4)], planned=[3])
    rows, _t, _conf = NR.boundary_rows(run, req, "c", "dual", "edges", "sum")
    assert [r["cls"] for r in rows] == ["plain", "minor", "inside_group", "plain"] and [r["pause"] for r in rows] == [False, True, False, True]
    m = NR.clip_metrics(rows)
    assert m["unplanned"] == 0 and m["marks"] == 1 and m["marks_paused"] == 1 and m["pauses_code"] == 0
    assert NR.first_word_pauses(rows, {"segments": [{"words": [0, 1]}, {"words": [2, 4]}]}, 5) == {"fw_pauses": 0, "fw_phrases": 2}
    assert NR.first_word_pauses(rows, {"segments": None}, 5) == {"fw_pauses": 0, "fw_phrases": 1}
    assert NR.first_word_pauses(rows, {"segments": [{"words": [1, 4]}]}, 5) == {"fw_pauses": 1, "fw_phrases": 1}       # a pause right after the phrase's first word


def test_a_split_word_adds_an_inner_boundary_that_is_counted_apart():
    times = [(0, .3), (.4, .7), (.75, .9), (1.5, 1.8), (1.85, 2.0), (2.05, 2.3)]               # case word 2 is aligned as two words
    run, req = fake_run(times, silences=[(.9, 1.5)], origin=[0, 1, 2, 2, 3, 4])
    rows, _, _ = NR.boundary_rows(run, req, "c", "dual", "edges", "sum")
    assert [(r["index"], r["inner"]) for r in rows] == [(0, False), (1, False), (2, False), (2, True), (3, False)] or [r["inner"] for r in rows].count(True) == 1
    inner = [r for r in rows if r["inner"]]
    assert len(inner) == 1 and inner[0]["pause"] and NR.clip_metrics(rows)["pauses_inner"] == 1 and NR.clip_metrics(rows)["pauses_code"] == 0
    assert NR.boundary_rows(run, dict(req, align_origin=[0, 1]), "c", "dual", "edges", "sum") is None


def test_contour_is_the_last_half_second_against_the_median():
    import numpy as np
    f0 = [200.0] * 100 + [None] * 20 + [300.0] * 50 + [None] * 5
    run, _ = fake_run([(0, .3), (.4, 1.7)], f0={"hop_s": 0.01, "f0": f0})
    c = NR.contour(run, "c", [(0, .3), (.4, 1.7)])
    assert c is not None and 0 < c <= 12 * np.log2(300 / 200.0) + 1e-9
    assert NR.contour(run, "nope", [(0, 1)]) is None


def clip(case, arm, voice="v", src=None, **kw):
    return dict(case=case, arm=arm, voice=voice, rep=0, src=src or f"{case}.{arm}.{voice}", **kw)


def test_contrast_pairs_per_reply_and_leaves_identical_clips_out():
    clips = [clip(f"r{i}", "B", x=1.0) for i in range(4)] + [clip(f"r{i}", "T", x=2.0 + i) for i in range(4)]
    clips[-1]["src"] = clips[3]["src"]                                                   # r3's two arms are one clip
    c = NR.contrast(clips, "T", "B", "v", "x", "t")
    assert c["n"] == 3 and c["mean"] == pytest.approx(2.0) and c["positive"] == 3
    share = [clip("a", "B", h=1, n=2), clip("a", "T", h=2, n=2), clip("b", "B", h=0, n=0), clip("b", "T", h=1, n=1)]
    s = NR.contrast(share, "T", "B", "v", "", "s", share=("h", "n"))
    assert s["n"] == 1 and s["mean"] == pytest.approx(0.5)
    cv = NR.cross_voice([clip("a", "B", "z", y=3.0), clip("a", "B", "p", y=1.0)], "B", "z", "p", "y", "cv")
    assert cv["mean"] == pytest.approx(2.0)


def fake_clips(probe):
    base = {"facts": 2, "facts_heard": 2, "codes": 1, "codes_exact": 1, "unplanned": 0, "unplanned_inner": 0, "pauses_code": 0, "pauses_number": 0, "pauses_inner": 0, "marks": 2, "marks_paused": 1,
                "generation_seconds": 2.0, "seconds": 5.0, "kind": "fact", "final": "statement", "contour": 0.5, "fw_pauses": 0, "fw_phrases": 2, "joins": 1, "join_reset_abs": 1.0, "join_step_size": 0.5,
                "pitch_span_st": 6.0, "energy_span_db": 10.0, "ecapa_enrollment": 0.8}
    if probe == "n1":
        return [clip(c, a, **dict(base, contour=k)) for c in ("q1", "q2", "q3", "q1~st", "q2~st", "q3~st") for a, k in (("A", 1.0), ("B", 2.0), ("Aqq", 3.0), ("Anoq", 0.0))
                if not (c.endswith("~st") and a in ("Aqq", "Anoq"))]
    if probe == "n2":
        return [clip(f"r{i}", a, **base) for i in range(3) for a in ("B", "B_dbl", "B_split")]
    if probe == "n3":
        return [clip(f"r{i}", a, v, **base) for i in range(3) for a in ("Pj", "Pj_min3", "Pj_major") for v in ("p", "s")]
    return [clip(f"r{i}", "B", v, **base) for i in range(4) for v in ("member_k_pvcmix_hi", "member_k_zeroshot")]


@pytest.mark.parametrize("probe", ["n1", "n2", "n3", "n4"])
def test_reports_render_on_synthetic_clips(probe):
    text = NR.PROBES[probe](fake_clips(probe))
    assert text.startswith("## N") and "|" in text and "nan" not in text.lower()
    if probe == "n1":
        assert "A question - A statement twin" in text and "+1.000" in text           # A is 1.0, its twin's A is 1.0 in this fake: Aqq is 3.0 -> +2.0 below
        assert "Aqq question - A statement twin" in text and "+2.000" in text
    if probe == "n4":
        assert "F3 guard" in text and "Holds." in text


def test_the_report_has_a_cli_with_the_declared_options():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-m", "eval.experiments.prosody_goal.n_report", "--help"], capture_output=True, text=True, check=True).stdout
    assert "--probe" in out and "--speaker" in out and "n1" in out


# ------------------------------------------------------------------------------------------------------------ packs
def tiny_wav(path, n=800):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes(bytes(2 * n))


def fake_run_dir(tmp_path, tables, key, lang, probe, keep=lambda r: True):
    out = tmp_path / f"{key}_run"
    rows = [r for r in tables[key] if r["kind"] == "reply" and r["rep"] == 0 and keep(r)]
    (out / "wav").mkdir(parents=True)
    (out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "cases.json").write_text(json.dumps({c["id"]: {"texts": {"current": c["text"]}} for c in C.load(f"{lang}_{probe}")}, ensure_ascii=False))
    for r in rows:
        tiny_wav(out / "wav" / f"{r.get('same_as') or r['id']}.wav")
    return out


def test_ps_pack_n1_has_both_arms_of_ten_replies_and_an_apart_key(tmp_path, tables):
    out = fake_run_dir(tmp_path, tables, "n1_hi", "hi", "n1")
    root = tmp_path / "voices"
    tiny_wav(root / D.voices()[D.PART2_VOICE["hi"]]["file"])
    dest, key = tmp_path / "pack", tmp_path / "private" / "key.json"
    res = NP.build_ps(out, "n1", "hi", dest, key, 20, None, root)
    assert res["clips"] == 20 and res["replies"] == 10 and res["reference"]
    k = json.loads(key.read_text(encoding="utf-8"))
    assert k["arms"] == ["A", "Aqq"] and len(k["items"]) == 20 and all(sum(i["pair"] == p for i in k["items"].values()) == 2 for p in {i["pair"] for i in k["items"].values()})
    assert not any(i["case"].endswith("~st") for i in k["items"].values()) and sorted(p.name for p in dest.iterdir()) == ["n_n1_hi.html"]
    html = (dest / "n_n1_hi.html").read_text(encoding="utf-8")
    assert "Same person as the reference?" in html and "Natural?" in html and "Aqq" not in html and "member_k" not in html and "http://" not in html
    with pytest.raises(SystemExit):
        NP.build_ps(out, "n1", "hi", tmp_path / "pack2", tmp_path / "pack2" / "key.json")
    answers = [{"code": c, "heard": "", "right_language": "yes", "same_person": "yes", "natural": "yes" if k["items"][i]["arm"] == "Aqq" else "no", "reasons": [], "note": ""} for c, i in k["codes"].items()]
    s = NP.score_ps([{"who": "x", "answers": answers}], k)
    assert s["clips_answered"] == 20 and s["arms"]["A"]["natural"]["mean"] == 0 and s["paired"]["Aqq - A"]["natural"]["mean"] == 1


def test_ps_pack_n4_compares_the_two_prompts_with_the_enrollment_as_reference(tmp_path, tables):
    out = fake_run_dir(tmp_path, tables, "n4_ta", "ta", "n4")
    root = tmp_path / "voices"
    tiny_wav(root / D.voices()["member_k_zeroshot"]["file"])
    res = NP.build_ps(out, "n4", "ta", tmp_path / "pack", tmp_path / "private" / "key.json", 20, None, root)
    k = json.loads((tmp_path / "private" / "key.json").read_text(encoding="utf-8"))
    assert res["clips"] == 20 and k["arms"] == [D.PART2_VOICE["ta"], "member_k_zeroshot"] and k["pack"]["reference_voice"] == "member_k_zeroshot" and res["reference"]


@pytest.mark.parametrize("probe,key", [("n2", "n2_ta"), ("n3", "n3_ta")])
def test_ab_pack_is_blind_balanced_between_contrasts_and_scored(tmp_path, tables, probe, key):
    out = fake_run_dir(tmp_path, tables, key, "ta", probe)
    res = NP.build_ab(out, probe, "ta", tmp_path / "pack", tmp_path / "private" / "key.json", 20)
    k = json.loads((tmp_path / "private" / "key.json").read_text(encoding="utf-8"))
    assert res["items"] == len(k["items"]) == 20 and {i["contrast"].split(" vs ")[0] for i in k["items"].values()} == {a for _, a in NP.AB_CONTRASTS[probe]}
    html = (tmp_path / "pack" / f"n_{probe}_ta.html").read_text(encoding="utf-8")
    assert "Which version sounds more natural?" in html and "B_split" not in html and "Pj_" not in html and "http://" not in html
    assert not list((tmp_path / "pack").glob("*key*"))
    answers = [{"code": c, "pick": "a" if i["a"] == i["other"] else "b", "note": ""} for c, i in k["items"].items()]
    s = NP.score_ab({"answers": answers}, k)
    assert sum(v["changed"] for v in s.values()) == 20 and all(v["base"] == 0 for v in s.values())
    with pytest.raises(SystemExit):
        NP.build_ab(out, probe, "ta", tmp_path / "p2", tmp_path / "p2" / "key.json")


def test_ab_pack_leaves_out_replies_whose_two_arms_are_one_clip(tmp_path, tables):
    out = fake_run_dir(tmp_path, tables, "n3_ta", "ta", "n3")
    reqs = {r["id"]: r for r in (json.loads(l) for l in (out / "requests.jsonl").read_text(encoding="utf-8").splitlines())}
    found = NP.ab_items(reqs, "n3", (D.PART2_VOICE["ta"],))
    assert found[("Pj", "Pj_min3")] and found[("Pj", "Pj_major")]
    for (base, other), items in found.items():
        for it in items:
            assert not reqs[it["ids"][other]].get("same_as") and (reqs[it["ids"][base]].get("same_as") or it["ids"][base]) != it["ids"][other]


# ------------------------------------------------------------------------------------------------------------ script
def test_cluster_n_script_declares_its_modes_and_a_debug_smoke_within_thirty_minutes():
    import pathlib
    import re
    text = (pathlib.Path(__file__).parent / "cluster_n.sh").read_text(encoding="utf-8")
    assert all(m in text for m in ("smoke", "run", "pack", "speaker")) and "N_PROBE" in text and "N_LANG" in text and "$W/prosody_goal/runs/$RUN" in text
    for line in text.splitlines():
        m = re.search(r"submit -q debug .*walltime=(\d\d):(\d\d):(\d\d)", line)
        if m:
            assert int(m.group(1)) * 60 + int(m.group(2)) <= 30
    assert "set +u" in text and "pgoal_sync.sh" in text
