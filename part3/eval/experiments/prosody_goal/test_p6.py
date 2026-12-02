"""P6 / L2 / P7 code: P's inference features, the plans, the tables, the rules on synthetic rows, the blinded pack (CPU).

    PYTHONPATH=/tmp/pt:. .venv-l1/bin/python -m pytest eval/experiments/prosody_goal/test_p6.py -q            # everything but the net
    VIRTUAL_ENV=$PWD/.venv-omnivoice uv run --active --no-project --with pytest --with pyarrow python -m pytest eval/experiments/prosody_goal/test_p6.py -q
"""
import json
import random
import wave
from pathlib import Path

import pytest
from frontend.handoff import delivery, letters
from frontend.handoff import plan as PL

from eval.experiments.prosody_goal import design_goal as G
from eval.experiments.prosody_goal import l2_rule as L2
from eval.experiments.prosody_goal import p6_rule as R
from eval.experiments.prosody_goal import p7_pack as P7
from eval.experiments.prosody_goal import p_infer as I
from eval.experiments.prosody_goal import p_plan as PP
from eval.experiments.prosody_goal import p_text as T
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D

SETS = ("hi_v21", "hi_v22", "hi_v18")


def fake_pauses(names=SETS, seed=4, p_cut=0.3):
    """A stand-in for p_infer's output: {case: {index: row}} with random bins, p_pause and seconds (some above and below the clip)."""
    rnd, out = random.Random(seed), {}
    for name in names:
        for c in C.load(name):
            per = {}
            for b in C.handoff(c).boundaries():
                k = rnd.choice([2, 3, 4]) if rnd.random() < p_cut else rnd.choice([0, 1])
                bins = [0.02] * 5
                bins[k] = 0.92
                per[b.index] = {"case": c["id"], "set": name, "index": b.index, "p_pause": rnd.random(), "bins": bins, "seconds": rnd.uniform(0.01, 1.4)}
            out[c["id"]] = per
    return out


@pytest.fixture(scope="module")
def pauses():
    return fake_pauses()


@pytest.fixture(scope="module")
def p6_rows(pauses):
    cases = [c for n in G.P6_SETS for c in D._cases(n)]
    rows = G.p6_requests("p6_hi_v1", cases, pauses, G.goal_voices("hi"))
    D.EXTENSIONS["t_p6"] = lambda: rows
    return D.table("t_p6")


@pytest.fixture(scope="module")
def l2_rows(pauses):
    rows = G.l2_requests("l2_hi_v1", D._cases("hi_v18"), pauses, G.goal_voices("hi"))
    D.EXTENSIONS["t_l2"] = lambda: rows
    return D.table("t_l2")


# ------------------------------------------------------------------------------------------------ features at inference
def test_handoff_features_match_the_trainers_text_parse():
    """The handoff's rows agree with p_text.parse of the same joined text on words, marks and scripts; the in-group feature differs only
    where a spelled token (reader label ID) is a protected letter group, which a transcript marks with underscores."""
    n_diff = 0
    for name in SETS:
        for c in C.load(name):
            h = C.handoff(c)
            words, rows = I.handoff_rows(h)
            p = T.parse("rasa", "hi", h.text("joined"))
            assert p["words"] == [h.tokens[i].core for i in h.words()]
            assert [r["mark"] for r in rows] == p["marks"][:-1]
            assert [r["left_lang"] for r in rows] == p["langs"][:-1]
            assert len(words) == len(rows) + 1
            n_diff += any(r["in_group"] != T.in_group(p, r["index"]) for r in rows)
    assert 0 < n_diff < 20                                                                  # spelled-code replies only


def test_words_since_resets_at_every_mark():
    h = C.handoff(C.load("hi_v18")[0])
    _, rows = I.handoff_rows(h)
    run = 0
    for r in rows:
        run += 1
        assert r["words_since"] == run
        if r["mark"] != "none":
            run = 0


def test_source_marks_carry_what_the_handoff_lost():
    for c in C.load("hi_v22"):
        h = C.handoff(c)
        for b, chars in zip(h.boundaries(), I.source_marks(h)):
            assert (b.source_mark == "none") == (chars == "") or b.source_mark == "major" and not chars       # a line break alone is "major"
            assert set(b.marks) <= set(chars)


def test_stub_inference_end_to_end():
    pytest.importorskip("torch")
    from eval.experiments.prosody_goal import p_model as M
    cfg = {"d_state": 8, "d": 16, "heads": 2, "layers": 1, "dropout": 0.0, "arch": "transformer"}
    net = M.make_net(cfg).eval()
    cases = [dict(c, _set="hi_v18") for c in C.load("hi_v18")][:6]
    rows = I.infer(cases, I.StubEncoder(8), net, "cpu")
    assert len(rows) == sum(len(C.handoff(c).boundaries()) for c in cases)
    assert {r["case"] for r in rows} == {c["id"] for c in cases}
    for r in rows:
        assert 0 <= r["p_pause"] <= 1 and len(r["bins"]) == 5 and abs(sum(r["bins"]) - 1) < 1e-3 and r["seconds"] > 0
    first = [r["index"] for r in rows if r["case"] == cases[0]["id"]]
    assert first == list(range(len(first)))
    assert rows == I.infer(cases, I.StubEncoder(8), net, "cpu")                             # deterministic


def test_write_and_load_roundtrip(tmp_path, pauses):
    rows = [r for per in pauses.values() for r in per.values()]
    I.write(rows, tmp_path, "hi_v18")
    got = PP.load_pauses(tmp_path)
    assert set(got) == {c["id"] for c in C.load("hi_v18")}
    with pytest.raises(FileNotFoundError):
        PP.load_pauses(tmp_path / "nothing")


# ------------------------------------------------------------------------------------------------------------- plans
def groups_and_glue(h):
    return {b.index for b in h.boundaries() if b.in_group or b.glued}


def test_rule_rows_rebuilt_equal_the_study_plan():
    floor = D.NATIVE_RATE["hi"]["p75"]
    for name in SETS:
        for c in C.load(name):
            h = C.handoff(c)
            assert PP.rows_for(h, PP.rule_cuts(h), floor_rate=floor) == D.carried_plan(h, "hi")


def test_p_plan_cuts_obey_the_declared_rule(pauses):
    floor = D.NATIVE_RATE["hi"]["p75"]
    sizes = []
    for name in SETS:
        for c in C.load(name):
            h, per = C.handoff(c), pauses[c["id"]]
            rows = PP.p_plan(h, per, floor_rate=floor)
            cuts = PP.planned_cuts(rows)
            assert not set(cuts) & groups_and_glue(h)                                       # never inside a group, never a glued ending
            assert all(PP.predicted_bin(per[i]) >= 2 for i in cuts)                         # only where P says bin >= 2
            for i, r in zip(cuts, rows):
                assert PP.CLIP_S[0] <= r["pause_after_s"] <= PP.CLIP_S[1]
                assert r["pause_after_s"] == round(min(max(per[i]["seconds"], 0.05), 0.9), 3)
            assert rows[-1]["pause_after_s"] == 0.0 and rows[-1]["end_mark"] == "end"
            assert letters(" ".join(r["text"] for r in rows)) == letters(h.text("joined"))   # every spoken word, once, in order
            assert [w for r in rows for w in range(r["words"][0], r["words"][1] + 1)] == list(range(len(h.words())))
            assert all(r["min_seconds"] > 0 for r in rows)
            sizes.append(len(rows))
    assert max(sizes) > 1 and min(sizes) == 1 or max(sizes) > 2


def test_l2_adds_exactly_one_cut_per_long_unmarked_run(pauses):
    floor = D.NATIVE_RATE["hi"]["p75"]
    added = 0
    for c in C.load("hi_v18"):
        h, per = C.handoff(c), pauses[c["id"]]
        rule = {b.index for b in PL.cut_points(h, ("major", "minor"), 2)}
        rows = PP.l2_plan(h, per, floor_rate=floor)
        extra = set(PP.planned_cuts(rows)) - rule
        long_runs = [(a, b) for a, b in PP.unmarked_runs(h) if b - a + 1 >= 12]
        assert rule <= set(PP.planned_cuts(rows))                                           # the rule plan is kept whole
        assert len(extra) <= len(long_runs) and len(long_runs) >= 1
        for a, b in long_runs:
            inside = [i for i in extra if a <= i < b]
            assert len(inside) == 1
            i = inside[0]
            best = max((x for x in range(a + 1, b - 1) if x not in groups_and_glue(h)), key=lambda x: (per[x]["p_pause"], -x))
            assert i == best                                                                # P's highest p_pause outside groups
            assert dict(zip(PP.planned_cuts(rows), (r["pause_after_s"] for r in rows)))[i] == delivery.PAUSES["minor"]
        added += len(extra)
    assert added >= 10


def test_l2_leaves_short_runs_alone(pauses):
    for c in C.load("hi_v22")[:30]:
        h = C.handoff(c)
        if all(b - a + 1 < 12 for a, b in PP.unmarked_runs(h)):
            assert PP.l2_plan(h, pauses[c["id"]], floor_rate=5.93) == D.carried_plan(h, "hi")


def test_missing_p_output_is_an_error():
    h = C.handoff(C.load("hi_v18")[0])
    with pytest.raises(KeyError):
        PP.p_plan(h, {})


# ------------------------------------------------------------------------------------------------------------ tables
def test_p6_table_size_arms_and_same_voice_seed(p6_rows):
    assert len(p6_rows) == 120 * 4 * 3 * 3
    assert {r["arm"] for r in p6_rows} == {"A", "R", "PP"}
    assert {r["voice"] for r in p6_rows} == {D.PART2_VOICE["hi"], *D.HELD_OUT_SLOW["hi"]}
    assert {r["rep"] for r in p6_rows} == {0, 1, 2}
    assert {r["cases"] for r in p6_rows} == {"hi_v21", "hi_v22"}


def test_p6_arms_differ_only_in_the_pause_source(p6_rows):
    cell = {}
    for r in p6_rows:
        cell.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    same = ("voice", "seed", "language", "gen", "speed", "policy", "cases", "kind", "extra_seconds", "match_segments", "prompt_edit", "grid")
    for arms in cell.values():
        a, r, p = arms["A"], arms["R"], arms["PP"]
        assert a["segments"] is None and a["planned_cuts"] == [] and a["policy"] == "current"
        for k in same[:5] + same[7:]:
            assert r[k] == p[k], k
        assert r["policy"] == p["policy"] == "joined"
        for x in (r, p):
            assert letters(x["text"]) == letters(a["text"])
            if x["segments"]:
                assert letters("".join(s["text"] for s in x["segments"])) == letters(x["text"])
                assert x["planned_cuts"] == [s["words"][1] for s in x["segments"][:-1]]
            else:
                assert x["planned_cuts"] == []
        if r["segments"] and p["segments"]:
            assert {k for s in r["segments"] + p["segments"] for k in s} <= {"text", "scale", "pause_after_s", "end_mark", "words", "min_seconds"}
            assert all(s["scale"] == 1.0 and "min_seconds" in s for s in r["segments"] + p["segments"])
    assert sum(1 for arms in cell.values() if arms["R"]["planned_cuts"] != arms["PP"]["planned_cuts"]) > 100


def test_p6_r_is_the_studys_hindi_carried_plan_request(p6_rows):
    case = D._cases("hi_v21")[3]
    h = C.handoff(case)
    ref = D.whole_if_single([D.reply("x", case, "Fj", "joined", D.PART2_VOICE["hi"], 1, h, segments=D.carried_plan(h, "hi"))])[0]
    got = next(r for r in p6_rows if r["arm"] == "R" and r["case"] == case["id"] and r["voice"] == D.PART2_VOICE["hi"] and r["rep"] == 1)
    for k in ("text", "segments", "seed", "voice", "policy", "speed", "min_seconds", "max_seconds", "gen"):
        assert got[k] == ref[k], k


def test_l2_table(l2_rows):
    assert len(l2_rows) == 20 * 4 * 3 * 2
    assert {r["arm"] for r in l2_rows} == {"R", "R2"}
    cell = {}
    for r in l2_rows:
        cell.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    for arms in cell.values():
        r, r2 = arms["R"], arms["R2"]
        assert set(r["planned_cuts"]) <= set(r2["planned_cuts"]) and len(r2["planned_cuts"]) > len(r["planned_cuts"]) and r2["seed"] == r["seed"]
        assert letters(r["text"]) == letters(r2["text"])


def test_tables_need_the_p_output(monkeypatch):
    monkeypatch.delenv("P_PAUSES", raising=False)
    with pytest.raises(FileNotFoundError):
        D.table("p6_hi_v1")


def test_size_estimate(p6_rows):
    est = G.estimate(p6_rows)
    assert est["generated_clips"] <= len(p6_rows) and est["arms"]["PP"]["calls_per_clip"] >= est["arms"]["A"]["calls_per_clip"] == 1.0
    assert est["wall_hours"] > est["tts_hours"] > 0


# ------------------------------------------------------------------------------------------------------ rule scripts
def synthetic(tmp_path, arms, voices, cases, make, planned=None, reps=(0, 1)):
    """A measured run: ``make(arm, voice, case, rep) -> dict(facts_heard, facts, unplanned, marks_pause, marks_n, gen)``; unplanned pauses are placed at
    unmarked boundaries 5.. and (when ``planned`` says so) one extra pause at a planned cut that must not count."""
    out = tmp_path / "run"
    (out / "measures").mkdir(parents=True)
    reqs, clips, bounds, asr = [], [], [], []
    for arm in arms:
        for v in voices:
            for c in cases:
                for rep in reps:
                    m = make(arm, v, c, rep)
                    rid = f"{c}.{arm}.{v}.r{rep}"
                    cuts = (planned or {}).get(arm, [])
                    reqs.append({"id": rid, "kind": "reply", "arm": arm, "voice": v, "case": c, "rep": rep, "planned_cuts": cuts})
                    clips.append({"id": rid, "clip": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "generation_seconds": m["gen"], "first_audio_seconds": m["gen"] / 2})
                    asr.append({"id": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "facts": m["facts"], "facts_heard": m["facts_heard"]})
                    for i in range(m["unplanned"]):
                        bounds.append({"id": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "index": 5 + i, "cls": "plain", "sure": "True", "pause": "True"})
                    for i in cuts:
                        bounds.append({"id": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "index": i, "cls": "plain", "sure": "True", "pause": "True"})     # planned: not counted
                    for i in range(m["marks_n"]):
                        bounds.append({"id": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "index": 40 + i, "cls": "minor", "sure": "True", "pause": str(i < m["marks_pause"])})
                    bounds.append({"id": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "index": 90, "cls": "plain", "sure": "False", "pause": "True"})        # not sure: not counted
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    for name, rows in (("clips", clips), ("boundaries", bounds), ("asr", asr)):
        import csv
        with open(out / "measures" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
    return out


VOICES = ["member_k_pvcmix_hi", "v3_a", "v3_b", "v3_c"]
CASES = [f"c{i:03d}" for i in range(60)]


def base(arm, v, c, rep, **over):
    m = {"facts": 4, "facts_heard": 4, "unplanned": 0, "marks_n": 3, "marks_pause": 3, "gen": 3.0 if arm == "PP" else 2.5}
    return {**m, **over}


def test_p6_rule_pass_and_planned_cuts_are_not_unplanned(tmp_path):
    run = synthetic(tmp_path, ["R", "PP", "A"], VOICES, CASES, lambda *a: base(*a), planned={"PP": [10, 11]})
    text, data = R.report(R.Run(run), max_n=120)
    for v in VOICES:
        c = data["voices"][v]["criteria"]
        assert c["unplanned"]["mean"] == 0                                              # PP's two pauses at its planned cuts do not count
        assert c["facts"]["mean"] == 0 and c["marks"]["mean"] == 0
        assert data["status"][v] in ("NOT GATED", "PASS")                               # SD 0: n needed 0 -> not underpowered
    assert data["verdict"] == "PASS" and "P6 hi: PASS" in text
    assert data["voices"][VOICES[0]]["generation_seconds"]["mean"] == pytest.approx(0.5)


def test_p6_rule_counts_unplanned_pauses_and_fails(tmp_path):
    more = lambda arm, v, c, rep: base(arm, v, c, rep, unplanned=1 if arm == "PP" else 0)
    run = synthetic(tmp_path, ["R", "PP"], VOICES, CASES, more)
    _, data = R.report(R.Run(run))
    assert all(data["voices"][v]["criteria"]["unplanned"]["mean"] == 1 for v in VOICES)
    assert all(s == "FAIL" for s in data["status"].values()) and data["verdict"] == "FAIL"


def test_p6_rule_facts_and_marks_bounds(tmp_path):
    def make(arm, v, c, rep):
        lost = arm == "PP" and v == "v3_a" and int(c[1:]) % 2 == 0
        return base(arm, v, c, rep, facts_heard=3 if lost else 4, marks_pause=2 if (arm == "PP" and v == "v3_b") else 3)
    _, data = R.report(R.Run(synthetic(tmp_path, ["R", "PP"], VOICES, CASES, make)))
    a, b = data["voices"]["v3_a"]["criteria"], data["voices"]["v3_b"]["criteria"]
    assert a["facts"]["mean"] == pytest.approx(-0.125, abs=1e-3) and a["facts"]["holds"] is False
    assert b["marks"]["mean"] == pytest.approx(-1 / 3, abs=1e-3) and b["marks"]["holds"] is False and b["facts"]["holds"] is True
    assert data["status"]["v3_a"] == "FAIL" and data["status"]["v3_b"] == "FAIL"
    assert data["status"]["member_k_pvcmix_hi"] == "PASS" and data["status"]["v3_c"] == "PASS"
    assert data["verdict"] == "FAIL"                                                   # only one of three held-out voices can pass


def test_p6_rule_underpowered_is_not_gated(tmp_path):
    rnd = random.Random(1)
    noise = {c: rnd.choice([0, 1, 2, 3, 4]) for c in CASES}
    make = lambda arm, v, c, rep: base(arm, v, c, rep, facts_heard=noise[c] if arm == "PP" else 4)
    _, data = R.report(R.Run(synthetic(tmp_path, ["R", "PP"], VOICES, CASES, make)), max_n=120)
    f = data["voices"]["v3_a"]["criteria"]["facts"]
    assert f["underpowered"] and f["n_needed"] > 120
    assert data["status"]["v3_a"] in ("NOT GATED", "FAIL") and data["verdict"] != "PASS"


def test_p6_overall_rule():
    ok = dict(zip(VOICES, ["PASS", "PASS", "PASS", "FAIL"]))
    assert R.overall(ok) == "PASS"
    assert R.overall({**ok, "member_k_pvcmix_hi": "FAIL"}) == "FAIL"
    assert R.overall({**ok, "v3_b": "FAIL"}) == "FAIL"
    assert R.overall({**ok, "v3_b": "NOT GATED"}) == "NOT DECIDED"
    assert R.needed([0.1, -0.1, 0.2, -0.2], 0.05) == int(__import__("math").ceil(((1.96 + 1.28) * __import__("statistics").stdev([0.1, -0.1, 0.2, -0.2]) / 0.05) ** 2))


def test_l2_rule(tmp_path):
    def make(arm, v, c, rep):
        return base(arm, v, c, rep)
    run = synthetic(tmp_path, ["R", "R2"], VOICES, CASES[:20], make, planned={"R2": [7]})
    _text, data = L2.report(R.Run(run))
    assert all(s == "FAIL" for s in data["status"].values())                            # no gain: facts lower bound is 0, not > 0
    better = lambda arm, v, c, rep: base(arm, v, c, rep, facts=4, facts_heard=4 if arm == "R2" or int(c[1:]) % 2 else 3)
    run2 = synthetic(tmp_path / "b", ["R", "R2"], VOICES, CASES[:20], better, planned={"R2": [7]})
    text2, data2 = L2.report(R.Run(run2))
    assert all(data2["voices"][v]["criteria"]["facts"]["lo"] > 0 for v in VOICES) and data2["verdict"] == "PASS" and "L2 hi: PASS" in text2


def test_identical_replies_are_left_out(tmp_path):
    out = synthetic(tmp_path, ["R", "R2"], ["member_k_pvcmix_hi"], CASES[:4], lambda *a: base(*a))
    clips = (out / "measures" / "clips.csv").read_text().splitlines()
    import csv
    rows = list(csv.DictReader(clips))
    for r in rows:
        if r["case"] == "c000" and r["arm"] == "R2":
            r["clip"] = r["id"].replace(".R2.", ".R.")                                   # R2's clip for c000 is R's clip (no extra cut)
    with open(out / "measures" / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)
    t = R.tables(R.Run(out))
    assert R.identical(t, "R2", "R", "member_k_pvcmix_hi") == {"c000"}
    assert "c000" not in R.paired(t, "R2", "R", "member_k_pvcmix_hi", "facts")


# ------------------------------------------------------------------------------------------------------------- P7 pack
def tiny_wav(path: Path, n=200):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes(bytes(2 * n))


def fake_run(tmp_path, p6_rows):
    out = tmp_path / "p6run"
    (out / "wav").mkdir(parents=True)
    keep = [r for r in p6_rows if r["voice"] == D.PART2_VOICE["hi"] and r["rep"] == 0 and r["arm"] in ("R", "PP")]
    (out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    cases = {}
    for r in keep:
        if r["case"] not in cases:
            h = C.handoff(next(c for c in D._cases(r["cases"]) if c["id"] == r["case"]))
            import dataclasses
            ws = h.words()
            pos = {t: n for n, t in enumerate(ws)}
            cases[r["case"]] = {"texts": {"current": h.text("current")}, "words": [h.tokens[i].core for i in ws],
                                    "boundaries": [dict(dataclasses.asdict(b), left=pos[b.left], right=pos[b.right]) for b in h.boundaries()]}
        tiny_wav(out / "wav" / f"{r.get('same_as') or r['id']}.wav")
    (out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False))
    return out


def test_p7_pack_is_blind_and_key_is_apart(tmp_path, p6_rows):
    out = fake_run(tmp_path, p6_rows)
    dest, key = tmp_path / "pack", tmp_path / "private" / "key.json"
    res = P7.build(out, dest, key, max_items=8)
    html = (dest / "p7_hi.html").read_text(encoding="utf-8")
    k = json.loads(key.read_text(encoding="utf-8"))
    assert res["items"] == 8 and len(k["items"]) == 8 and "Which version pauses in more natural places?" in html and html.count("data:audio/wav;base64") >= 16
    assert "http://" not in html and "https://" not in html
    for code, item in k["items"].items():
        assert code in html and {item["a"], item["b"]} == {"R", "PP"}
        for rid in item["ids"].values():
            assert rid not in html
        assert item["case"] not in html.replace(code, "")
    for bad in ('"PP"', "'PP'", "planned_cuts", "member_k_pvcmix", "p6_hi", ".PP.", ".R."):
        assert bad not in html, bad
    assert not (dest / "key.json").exists() and not list(dest.glob("*key*"))
    rep = json.loads((dest / "p7_disagreement.json").read_text())
    assert rep["all"]["boundaries"] > 0 and 0 < rep["all"]["share_disagree"] <= 1
    assert set(rep["by_type"]) <= {"plain", "switch", "minor", "major", "inside_group", "glued", "group_edge", "lost_minor", "lost_major", "inside_group_marked"}
    assert rep["all"]["only_rule"] + rep["all"]["only_p"] + rep["all"]["both"] == sum(v["both"] + v["only_rule"] + v["only_p"] for v in rep["by_type"].values())


def test_p7_key_inside_the_pack_folder_is_refused(tmp_path, p6_rows):
    out = fake_run(tmp_path, p6_rows)
    with pytest.raises(SystemExit):
        P7.build(out, tmp_path / "pack", tmp_path / "pack" / "key.json", max_items=2)


def test_p7_score(tmp_path, p6_rows):
    out = fake_run(tmp_path, p6_rows)
    P7.build(out, tmp_path / "pack", tmp_path / "k" / "key.json", max_items=6)
    key = json.loads((tmp_path / "k" / "key.json").read_text())
    codes = list(key["items"])
    picks = ["a" if key["items"][c]["a"] == "PP" else "b" for c in codes[:4]] + ["same", None]
    got = P7.score({"answers": [{"code": c, "pick": p, "note": ""} for c, p in zip(codes, picks)]}, key)
    assert got == {"P": 4, "rule": 0, "same": 1, "unanswered": 1, "decided": 4, "p_share_of_decided": 1.0}
