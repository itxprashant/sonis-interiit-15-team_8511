"""S5 (Amendment S5-1): the tables s5_hi_v1 / s5_ta_v1, the rule, the E5 pack (CPU).

    PYTHONPATH=/tmp/pt:. .venv-l1/bin/python -m pytest eval/experiments/prosody_goal/test_s5.py -q
"""
import csv
import json
import wave

import pytest

from eval.experiments.prosody_goal import design_goal as G
from eval.experiments.prosody_goal import e5_pack as E5
from eval.experiments.prosody_goal import p6_rule as R
from eval.experiments.prosody_goal import p_plan as PP
from eval.experiments.prosody_goal import s5_rule as S
from eval.experiments.prosody_goal.test_p6 import fake_pauses
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D

VARY = {"id", "arm", "note", "planned_cuts"}


def strip(row, extra=()):
    return {k: v for k, v in row.items() if k not in VARY | set(extra)}


@pytest.fixture(scope="module")
def pauses():
    return fake_pauses(("hi_v17",))


@pytest.fixture(scope="module")
def tables(pauses):
    out = {}
    for lang in ("hi", "ta"):
        rows = G.s5_requests(f"s5_{lang}_v1", G.s5_cases(lang), G.s5_voices(lang), lang, pauses if lang == "hi" else None)
        D.EXTENSIONS[f"t_s5_{lang}"] = lambda rows=rows: rows
        out[lang] = D.table(f"t_s5_{lang}")
    return out


def replies(rows):
    return [r for r in rows if r["kind"] == "reply"]


def cell(rows):
    by = {}
    for r in replies(rows):
        by.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    return by


def test_registered_and_shape(tables):
    assert {"s5_hi_v1", "s5_ta_v1"} <= set(D.names())
    for lang, rows in tables.items():
        by = cell(rows)
        assert len(by) == 30 * 4 * 3 and all(set(a) == {"A", "B", "C1"} for a in by.values())
        assert {r["voice"] for r in replies(rows)} == {D.PART2_VOICE[lang], *D.HELD_OUT_SLOW[lang]}
        assert all("planned_cuts" in r for r in replies(rows))
        assert all(r["seed"] == D.seed_for(r["case"], r["voice"], r["rep"]) for r in replies(rows))             # the study's seed rule, shared by the arms
        assert {r["cases"] for r in replies(rows)} == {f"{lang}_v17"}


def test_calibration_comes_first_for_the_arrangements_that_need_it(tables):
    for lang, rows in tables.items():
        first_reply = next(i for i, r in enumerate(rows) if r["kind"] == "reply")
        assert all(r["kind"] == "calibration" for r in rows[:first_reply]) and not any(r["kind"] == "calibration" for r in rows[first_reply:])
        cal = {(r["voice"], r.get("prompt_edit")) for r in rows if r["kind"] == "calibration"}
        for v in D.HELD_OUT_SLOW[lang]:
            assert (v, None) in cal and (v, D.TIGHT) in cal
        assert ((D.PART2_VOICE[lang], None) in cal) == (lang == "hi")


def test_a_and_b_are_the_studys_requests(tables):
    for lang, rows in tables.items():
        for r in replies(rows)[:: 7]:
            case = next(c for c in D._cases(f"{lang}_v17") if c["id"] == r["case"])
            h = C.handoff(case)
            d = f"s5_{lang}_v1"
            if r["arm"] == "A":
                assert strip(r) == strip(D.reply(d, case, "A", "current", r["voice"], r["rep"], h), ("same_as",))
                assert r["planned_cuts"] == [] and r["segments"] is None
            if r["arm"] == "B":
                path = G.S5_PATH[lang][G.s5_class(r["voice"])]
                assert r["note"] == path
                if G.s5_class(r["voice"]) == "slow":
                    theirs = next(x for x in D.slowfix_arms(d, case, h, r["voice"], r["rep"], (path,)) if x["arm"] == path)
                else:
                    theirs = next(x for x in D.grid_arms(d, case, h, r["voice"], r["rep"], (path,) if path in D.GRID else ()) if x["arm"] == path)
                assert strip(r, ("same_as",)) == strip(theirs, ("same_as",))
                assert r["planned_cuts"] == (PP.planned_cuts(r["segments"]) if r["segments"] else [])


def test_b_per_voice_class(tables):
    seen = {}
    for lang, rows in tables.items():
        for r in replies(rows):
            if r["arm"] == "B":
                seen.setdefault((lang, G.s5_class(r["voice"])), set()).add(r["note"])
    assert seen == {("hi", "fast"): {"S4X42p"}, ("hi", "slow"): {"StW331pkc"}, ("ta", "fast"): {"Pj"}, ("ta", "slow"): {"HtW331"}}
    assert {r["prompt_edit"] for r in replies(tables["hi"]) if r["arm"] == "B" and r["voice"] in D.HELD_OUT_SLOW["hi"]} == {D.TIGHT}


def test_tamil_speed_only_changes_speed(tables):
    n = 0
    for (case, voice, rep), arms in cell(tables["ta"]).items():
        b, c = arms["B"], arms["C1"]
        speed = G.S5_SPEED[G.s5_class(voice)]
        assert speed == (0.9 if voice.startswith("member_k") else 1.1) and c["note"] == "SPEED"
        if b["segments"]:
            assert [s["text"] for s in b["segments"]] == [s["text"] for s in c["segments"]] and c["planned_cuts"] == b["planned_cuts"]
            assert all(abs(cs["scale"] - bs["scale"] / speed) < 1e-5 for bs, cs in zip(b["segments"], c["segments"]))
            assert strip(b, ("segments",)) == strip(c, ("segments",))
            assert [{k: v for k, v in s.items() if k != "scale"} for s in b["segments"]] == [{k: v for k, v in s.items() if k != "scale"} for s in c["segments"]]
            n += 1
        else:
            assert c["speed"] == speed and strip(b, ("speed",)) == strip(c, ("speed",))
    assert n > 0
    assert all(r["speed"] is None for r in replies(tables["ta"]) if r["arm"] in ("A", "B"))


def test_hindi_pp_only_changes_the_pause_source(tables, pauses):
    cases = D._cases("hi_v17")
    p6 = {(r["case"], r["voice"], r["rep"], r["arm"]): r for r in G.p6_requests("s5_hi_v1", cases, pauses, G.goal_voices("hi"), 3)}
    n = 0
    for (case, voice, rep), arms in cell(tables["hi"]).items():
        c = arms["C1"]
        pp, rule = p6[(case, voice, rep, "PP")], p6[(case, voice, rep, "R")]
        assert c["note"] == "PP" and c["segments"] == pp["segments"] and c["planned_cuts"] == pp["planned_cuts"]       # P6's PP request, for every voice
        assert strip(c, ("segments", "min_seconds", "max_seconds", "served_floor", "speed")) == strip(rule, ("segments", "min_seconds", "max_seconds", "served_floor", "speed"))
        n += c["planned_cuts"] != rule["planned_cuts"]
    assert n > 0


def test_hi_table_needs_the_p_output(monkeypatch):
    monkeypatch.delenv("P_PAUSES", raising=False)
    with pytest.raises(FileNotFoundError):
        D.table("s5_hi_v1")


def test_smoke_limit_is_round_robin(monkeypatch):
    monkeypatch.setenv("S5_LIMIT", "3")
    assert [c["kind"] for c in G.s5_cases("hi")] == ["fact", "medium", "control"]


def test_estimate(tables):
    for lang, rows in tables.items():
        est = G.s5_estimate(rows, lang)
        assert est["clips"] == len([r for r in rows if not r.get("same_as")]) and est["arms"]["A"]["gen_s"] < est["arms"]["B"]["gen_s"]
        assert 0.5 < est["wall_hours"] < 4


# ------------------------------------------------------------------------------------------------------------- rule
def measured(tmp_path, make, voices=("member_k_pvcmix_hi", "s1", "s2", "s3"), cases=tuple(f"c{i:02d}" for i in range(20)), kinds=None):
    out = tmp_path / "run"
    (out / "measures").mkdir(parents=True)
    reqs, clips, bounds, asr = [], [], [], []
    for arm in ("A", "B", "C1"):
        for v in voices:
            for i, c in enumerate(cases):
                for rep in (0, 1):
                    m = {"facts": 2, "facts_heard": 2, "unplanned": 0, "inside": 0, "gen": 2.0, "kind": "fact" if i % 4 else "medium", "cuts": [10]}
                    m.update(make(arm, v, c, rep))
                    rid = f"{c}.{arm}.{v}.r{rep}"
                    reqs.append({"id": rid, "kind": "reply", "arm": arm, "voice": v, "case": c, "rep": rep, "planned_cuts": m["cuts"] if arm != "A" else []})
                    clips.append({"id": rid, "clip": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "generation_seconds": m["gen"], "first_audio_seconds": 1.0})
                    asr.append({"id": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "kind": m["kind"], "facts": m["facts"], "facts_heard": m["facts_heard"]})
                    b = {"id": rid, "arm": arm, "voice": v, "case": c, "rep": rep, "sure": "True"}
                    bounds.append(dict(b, index=90, cls="plain", pause="False"))                                                         # every aligned clip has boundaries
                    bounds += [dict(b, index=5 + k, cls="plain", pause="True") for k in range(m["unplanned"])]
                    bounds += [dict(b, index=30 + k, cls="inside_group", pause="True") for k in range(m["inside"])]
                    bounds += [dict(b, index=i2, cls="plain", pause="True") for i2 in (m["cuts"] if arm != "A" else [])]              # planned: not counted
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    for name, rows in (("clips", clips), ("boundaries", bounds), ("asr", asr)):
        with open(out / "measures" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
    return out


def test_rule_confirms_and_planned_cuts_do_not_count(tmp_path):
    text, data = S.report(R.Run(measured(tmp_path, lambda *a: {})), lang="hi")
    assert data["confirmed"] == {"B": True, "C1": True} and "S5 hi B: CONFIRMED" in text and "S5 hi C1: CONFIRMED" in text
    assert data["B"]["voices"]["s1"]["2 unplanned pauses"]["holds"] is True and "F3 voice kept: not run" not in text.splitlines()[0]
    assert data["B"]["voices"]["s1"]["F3 voice kept"]["text"] == "not run"
    assert "confirmed and beats B on no criterion: not wired" in text


def test_rule_unplanned_and_facts_and_slow_count(tmp_path):
    def make(arm, v, c, rep):
        m = {}
        if arm == "B" and v in ("s1", "s2"):
            m["unplanned"] = 1                                                          # +1 per reply: fails 2 in two slow voices
        if arm == "C1" and v == "s1":
            m["facts_heard"] = 0 if c < "c10" else 2                                    # lose facts in single replies of one slow voice
        return m
    _, data = S.report(R.Run(measured(tmp_path, make)), lang="hi")
    assert data["B"]["holds"] == {"member_k_pvcmix_hi": True, "s1": False, "s2": False, "s3": True} and data["confirmed"]["B"] is False
    assert data["C1"]["holds"]["s1"] is False and data["C1"]["voices"]["s1"]["1 facts heard, single"]["holds"] is False
    assert data["confirmed"]["C1"] is True                                              # Part 2 speaker + s2 + s3


def test_rule_inside_fact_and_messages(tmp_path):
    def make(arm, v, c, rep):
        return {"inside": 1} if arm == "C1" and v == "member_k_pvcmix_hi" else {"facts_heard": 1} if arm == "B" and v == "s3" and c < "c05" else {}
    _, data = S.report(R.Run(measured(tmp_path, make)), lang="hi")
    assert data["C1"]["voices"]["member_k_pvcmix_hi"]["3 pauses inside a fact"]["holds"] is False and data["confirmed"]["C1"] is False
    assert data["B"]["voices"]["s3"]["5 facts heard, 15 s and more"]["holds"] is False or data["B"]["voices"]["s3"]["1 facts heard, single"]["holds"] is False
    assert data["confirmed"]["B"] is True                                               # s1 and s2 still hold


def test_rule_c1_beats_b(tmp_path):
    make = lambda arm, v, c, rep: {"unplanned": 1} if arm == "B" else {}
    text, data = S.report(R.Run(measured(tmp_path, make)), lang="ta")
    assert "unplanned" in data["beats_B_on"] and "S5 ta C1 against B: beats B on unplanned" in text


def test_rule_f3_when_speaker_rows_given(tmp_path):
    out = measured(tmp_path, lambda *a: {})
    rows = [{"id": r["id"], "similarity": 0.8 if r["arm"] != "C1" or r["voice"] != "s1" else 0.3} for r in map(json.loads, (out / "requests.jsonl").read_text().splitlines())]
    _, data = S.report(R.Run(out), speaker_rows=rows, lang="hi")
    assert data["C1"]["voices"]["s1"]["F3 voice kept"]["holds"] is False and data["C1"]["holds"]["s1"] is False
    assert data["B"]["voices"]["s1"]["F3 voice kept"]["holds"] is True and data["confirmed"]["B"] is True


# ------------------------------------------------------------------------------------------------------------- pack
def tiny_wav(path, n=800):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes(bytes(2 * n))


def fake_s5_run(tmp_path, tables, lang="hi"):
    out = tmp_path / "s5run"
    keep = [r for r in tables[lang] if r["kind"] == "reply" and r["rep"] == 0]
    (out / "wav").mkdir(parents=True)
    (out / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
    texts = {c["id"]: {"texts": {"current": c["text"]}} for c in C.load(f"{lang}_v17")}
    (out / "cases.json").write_text(json.dumps(texts, ensure_ascii=False))
    for r in keep:
        tiny_wav(out / "wav" / f"{r.get('same_as') or r['id']}.wav")
    return out


def test_pack_is_blind_balanced_and_key_is_apart(tmp_path, tables):
    out = fake_s5_run(tmp_path, tables)
    root = tmp_path / "voices"
    for v in E5.pack_voices("hi"):
        tiny_wav(root / D.voices()[v]["file"])
    dest, key = tmp_path / "pack", tmp_path / "private" / "key_e5.json"
    res = E5.build(out, "hi", dest, key, 40, root)
    assert res["clips"] == 39 and sorted(p.name for p in dest.iterdir()) == ["e5_hi_1.html", "e5_hi_2.html"]
    k = json.loads(key.read_text(encoding="utf-8"))
    assert len(k["items"]) == 39 and {i["arm"] for i in k["items"].values()} == {"A", "B", "C1"}
    assert all(sum(i["arm"] == a and i["pair"] == p for i in k["items"].values()) == 1 for p in {i["pair"] for i in k["items"].values()} for a in ("A", "B", "C1"))
    assert {i["voice"] for i in k["items"].values()} == set(E5.pack_voices("hi")) and {i["kind"] for i in k["items"].values()} <= {"fact", "medium"}
    assert all(p["reference"] for p in k["packs"].values())
    html = "".join((dest / n).read_text(encoding="utf-8") for n in ("e5_hi_1.html", "e5_hi_2.html"))
    assert "Same person as the reference?" in html and "Natural?" in html and "Right language?" in html and "http://" not in html and "https://" not in html
    names = [*D.voices(), "S4X42p", "StW331pkc", "HtW331", "SPEED", "planned_cuts", ".PP.", ".A.", ".B.", ".C1.", "member_k"]
    for bad in names + list(k["items"]):
        assert bad not in html, bad
    assert not list(dest.glob("*key*")) and sorted(res["packs"]) == ["e5_hi_1", "e5_hi_2"]
    assert E5.build(out, "hi", tmp_path / "pack2", tmp_path / "private" / "key2.json", 40, root)["clips"] == 39
    assert json.loads(key.read_text())["items"].keys() == k["items"].keys()           # the ranking is seeded: same clips every time


def test_pack_without_prompt_has_no_same_person_question(tmp_path, tables):
    out = fake_s5_run(tmp_path, tables, "ta")
    res = E5.build(out, "ta", tmp_path / "pack", tmp_path / "k" / "key.json", 40, tmp_path / "nowhere")
    assert not any(p["reference"] for p in res["packs"].values())
    assert "Same person" not in (tmp_path / "pack" / "e5_ta_1.html").read_text(encoding="utf-8")


def test_key_inside_the_pack_folder_is_refused(tmp_path, tables):
    out = fake_s5_run(tmp_path, tables)
    with pytest.raises(SystemExit):
        E5.build(out, "hi", tmp_path / "pack", tmp_path / "pack" / "key.json")
    with pytest.raises(SystemExit):
        E5.build(out, "hi", tmp_path / "pack", tmp_path / "pack" / "sub" / "key.json")


def test_pack_score(tmp_path, tables):
    out = fake_s5_run(tmp_path, tables)
    key_path = tmp_path / "k" / "key.json"
    E5.build(out, "hi", tmp_path / "pack", key_path)
    key = json.loads(key_path.read_text())
    answers = []
    for code, cid in key["codes"].items():
        arm = key["items"][cid]["arm"]
        answers.append({"code": code, "heard": "", "right_language": "yes", "same_person": "yes", "natural": "no" if arm == "A" else "yes", "reasons": [], "note": ""})
    got = E5.score([{"who": "x", "answers": answers}], key)
    assert got["clips_answered"] == 39 and got["arms"]["A"]["natural"]["mean"] == 0 and got["arms"]["B"]["natural"]["mean"] == 1
    assert got["paired"]["C1 - A"]["natural"]["mean"] == 1 and got["arms"]["C1"]["right_language"]["mean"] == 1
    assert "C1 - A" in E5.render(got)
