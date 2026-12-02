"""Tiny fake set: 2 replies x 2 systems x 2 listeners, fake wavs. Hand-checked numbers are in the comments of `test_scores`."""
import itertools
import json
import re
import wave
from pathlib import Path

import pytest

from eval.experiments.endterm_listening import build, score
from eval.experiments.endterm_listening import common as C
from eval.experiments.endterm_listening.match import auto_match, normalise
from eval.experiments.endterm_listening.mixing import listening_order
from eval.scoring import appendix_a as A

PS = Path(__file__).parents[4] / "docs" / "reference" / "ps.md"
R1 = "Aapka bill ₹500 hai, Teena ji."
R2 = "Token A-204 aayega, 4 baje."


def at(text, span, **kw):
    i = text.index(span)
    return dict(span=span, start=i, end=i + len(span), **kw)


F1 = [at(R1, "₹500", readings=["पाँच सौ रुपये", "five hundred rupees"])]
N1 = [at(R1, "Teena", recording="names/teena.wav")]
F2 = [at(R2, "A-204", readings=["A two zero four"]), at(R2, "4 baje", readings=["चार बजे", "four o'clock"])]


def wav(path, n=800):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\0\0" * n)


@pytest.fixture
def fake(tmp_path):
    gen, rep, ans = tmp_path / "gen", tmp_path / "replies", tmp_path / "answers"
    rows = ["system,pair,pooled_id,wav,sha256,seconds,sample_rate,seed,text"]
    for s in C.SYSTEMS:
        for i in (1, 2):
            wav(gen / s / "hi-en" / f"{i}.wav", 800 + i)
            rows.append(f"{s},hi-en,teamX/hi-en:{i},{s}/hi-en/{i}.wav,x,1,16000,0,t")
    (gen / "manifest.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    rep.mkdir(); ans.mkdir(); wav(ans / "names" / "teena.wav")
    (rep / "hi-en.jsonl").write_text("\n".join(json.dumps({"id": f"hi-en:{i}", "text": t}, ensure_ascii=False)
                                               for i, t in ((1, R1), (2, R2))) + "\n", encoding="utf-8")
    (ans / "hi-en.jsonl").write_text(
        json.dumps({"id": "hi-en:1", "facts": F1, "names": N1}, ensure_ascii=False) + "\n"
        + json.dumps({"id": "hi-en:2", "facts": F2, "names": []}, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    key = build.build(gen / "manifest.csv", rep, ans, out, seed=4, listeners=2)
    return {"out": out, "ans": ans, "key": key, "tmp": tmp_path}


# system, reply -> listener 01 / 02: (typed facts, names same?, (q1, q2, q3))
SPEC = {
    ("ours", 1): [(["पाँच सौ रुपये."], [True], (1, 1, 1)), (["paanch sau rupaye"], [True], (1, 1, 0))],
    ("ours", 2): [(["a two zero four", "चार  बजे"], [], (1, 1, 1)), (["A two oh four", "FOUR O'Clock"], [], (1, 1, 1))],
    ("baseline", 1): [(["Five Hundred Rupees"], [False], (0, 1, 1)), (["xyz"], [False], (1, 0, 1))],
    ("baseline", 2): [(["zzz", "zzz"], [], (1, 1, 1)), (["foar oclock", "nothing"], [], (1, 1, 0))],
}
ADJ = {"paanch sau rupaye": "wrong", "A two oh four": "correct_unlisted", "xyz": "wrong", "zzz": "wrong", "nothing": "wrong",
       "foar oclock": "correct"}


def export(fake, adj_name="x"):
    ex = fake["out"] / "exports"; ex.mkdir(exist_ok=True)
    by = {(c["system"], c["pooled_id"]): k for k, c in fake["key"]["clips"].items()}
    for lid in fake["key"]["listeners"]:
        j = int(lid[-1]) - 1
        answers = []
        for (s, r), spec in SPEC.items():
            facts, names, q = spec[j]
            answers.append({"code": by[(s, f"teamX/hi-en:{r}")], "q1": bool(q[0]), "q2": bool(q[1]), "q3": bool(q[2]),
                                "facts": [{"n": i, "text": t} for i, t in enumerate(facts, 1)],
                                "names": [{"n": i, "same": v} for i, v in enumerate(names, 1)]})
        (ex / f"{lid}.json").write_text(json.dumps({"test": "endterm_listening", "listener": lid, "version": fake["key"]["version"],
                                                        "pair": "hi-en", "name": lid, "native": "hi", "exported_at": "2026-01-01T00:00:00Z",
                                                        "answers": answers}), encoding="utf-8")


def page_data(path):
    return json.loads(re.search(r"const DATA = (.*);\n", Path(path).read_text(encoding="utf-8")).group(1))


def adjudicate(fake):
    score.run(fake["out"], fake["ans"], finish=False)
    items = page_data(fake["out"] / "results" / "adjudicate.html")["items"]
    f = fake["tmp"] / "adj.json"
    f.write_text(json.dumps({"adjudicator": "adj1", "decisions": [{"id": i["id"], "verdict": ADJ[i["typed"]]} for i in items]}))
    return f, items


def test_order_mixed_never_adjacent_and_deterministic():
    reply_of = {f"{s}{i}": f"r{i}" for i in range(25) for s in "ab"}
    seen = set()
    for lid in (f"hi-en-{k:02d}" for k in range(1, 30)):
        o = listening_order(4, lid, reply_of)
        assert sorted(o) == sorted(reply_of)
        assert all(reply_of[a] != reply_of[b] for a, b in itertools.pairwise(o))
        assert o == listening_order(4, lid, reply_of)
        seen.add(tuple(o))
    assert len(seen) > 20 and listening_order(5, "hi-en-01", reply_of) != listening_order(4, "hi-en-01", reply_of)


def test_pages_do_not_leak_the_key(fake):
    pages = sorted((fake["out"] / "listeners").glob("*.html"))
    assert len(pages) == 2
    for p in pages:
        t = p.read_text(encoding="utf-8")
        for bad in ("ours", "baseline", "teamX", "hi-en:1", "hi-en:2", "five hundred", "A two zero four", "readings", "controls"):
            assert bad.lower() not in t.lower(), (p.name, bad)
        d = page_data(p)
        assert len(d["clips"]) == 4 and {c["code"] for c in d["clips"]} == set(fake["key"]["clips"])
    assert "system" in (fake["out"] / "private" / "key.json").read_text(encoding="utf-8")
    assert not [p for p in (fake["out"] / "listeners").rglob("*") if "teena" in p.name or "teamX" in p.name]
    # the two versions of a reply are never adjacent on a page
    for v in fake["key"]["listeners"].values():
        pid = [fake["key"]["clips"][c]["pooled_id"] for c in v["order"]]
        assert all(a != b for a, b in itertools.pairwise(pid))


def test_page_has_highlighted_numbered_facts(fake):
    d = page_data(fake["out"] / "listeners" / "hi-en-01.html")
    by = {fake["key"]["clips"][c["code"]]["pooled_id"]: c for c in d["clips"]}
    c = by["teamX/hi-en:2"]
    assert [(s["kind"], s["n"], s["t"]) for s in c["segments"] if s["kind"] != "plain"] == [("fact", 1, "A-204"), ("fact", 2, "4 baje")]
    assert "".join(s["t"] for s in c["segments"]) == R2 and c["facts"] == 2
    assert [m["n"] for m in by["teamX/hi-en:1"]["names"]] == [1]


def test_questions_and_quotes_verbatim_in_ps():
    if not PS.exists():
        pytest.skip("the PS (docs/reference/ps.md) is not in code.zip: the organisers' document")
    ps = re.sub(r"\s+", " ", PS.read_text(encoding="utf-8").replace("*", ""))
    for _, title, body in C.QUESTIONS:
        assert re.sub(r"\s+", " ", f"{title}: {body}".replace("*", "")) in ps
    for q in C.QUOTES:
        assert q in ps


def test_auto_match_rules():
    r = ["A two zero four", "ए दो शून्य चार"]
    assert auto_match("a  TWO, zero-four!", r) == "A two zero four"      # case, spacing, punctuation
    assert auto_match("ए दो शून्य चार।", r) == "ए दो शून्य चार"            # same script (Devanagari), danda dropped
    assert auto_match("A zero two four", r) is None                      # word order
    assert auto_match("a two zero", r) is None                           # a missing word
    assert auto_match("ए दो शून्य चार".replace("ए", "A"), r) is None      # mixed script is not the Devanagari reading
    assert auto_match("a 2 0 4", r) is None                              # digits are not words
    assert auto_match("  ?  ", r) is None and normalise("a\u200d b") == "ab"


def test_unmatched_answers_go_to_adjudication(fake):
    export(fake)
    r = score.run(fake["out"], fake["ans"], finish=False)
    items = page_data(fake["out"] / "results" / "adjudicate.html")["items"]
    assert sorted(i["typed"] for i in items) == sorted(
        ["paanch sau rupaye", "A two oh four", "xyz", "zzz", "zzz", "foar oclock", "nothing"])
    assert r["pending"] == len(items) == 7
    assert all(set(i) == {"id", "written", "typed", "readings"} for i in items)      # no listener, no system, no pooled id
    html = (fake["out"] / "results" / "adjudicate.html").read_text(encoding="utf-8")
    assert "ours" not in html and "baseline" not in html and "teamX" not in html
    with pytest.raises(SystemExit):
        score.run(fake["out"], fake["ans"], ci_seed=4)                    # finish refuses while facts are pending


def test_decision_records_complete(fake):
    export(fake)
    adj, _ = adjudicate(fake)
    score.run(fake["out"], fake["ans"], adjudications=[adj])
    rows = C.read_jsonl(fake["out"] / "results" / "decisions.jsonl")
    # per listener: reply 1 = 1 fact + 1 name, reply 2 = 2 facts, for each of two systems -> 8 decisions
    assert len(rows) == 2 * 2 * (2 + 2)
    need = {"listener", "listener_name", "clip", "system", "pooled_id", "pair", "kind", "fact_id", "written", "typed", "verdict",
            "how", "by", "matched_reading", "id"}
    assert all(need <= set(r) and r["verdict"] in C.VERDICTS and r["how"] in ("auto", "adjudicated", "listener") for r in rows)
    assert all(r["by"] == "adj1" for r in rows if r["how"] == "adjudicated")
    assert all(r["matched_reading"] for r in rows if r["how"] == "auto")
    assert {r["how"] for r in rows if r["kind"] == "name"} == {"listener"}
    assert len({r["id"] for r in rows}) == len(rows)


def test_scores(fake):
    """Hand-checked (per listener score = correct / (facts + names); reply score = mean over the 2 listeners).
    ours r1: L1 2/2, L2 1/2 (fact wrong, name same)         -> .75      baseline r1: L1 1/2 (fact right, name different), L2 0/2 -> .25
    ours r2: L1 2/2, L2 2/2 (one correct_unlisted)           -> 1.0      baseline r2: L1 0/2, L2 1/2                              -> .25
    facts measure: ours (.75+1)/2 = .875, baseline .25, diff .625, points 3x: 2.625 / .75 / 1.875.
    mixed: ours r1 L1 pass, L2 fail -> .5; r2 both pass -> 1; ours .75. baseline r1 both fail -> 0; r2 L1 pass, L2 fail -> .5;
    baseline .25, diff .5, points 2x: 1.5 / .5 / 1.0."""
    export(fake)
    adj, _ = adjudicate(fake)
    res = score.run(fake["out"], fake["ans"], adjudications=[adj])["all"]
    f, m = res[C.FACTS], res[C.MIXED]
    assert (f["ours"]["value"], f["baseline"]["value"], f["diff"]["value"]) == pytest.approx((.875, .25, .625))
    assert (f["ours"]["points"], f["baseline"]["points"], f["diff"]["points"]) == pytest.approx((2.625, .75, 1.875))
    assert (m["ours"]["value"], m["baseline"]["value"], m["diff"]["value"]) == pytest.approx((.75, .25, .5))
    assert (m["ours"]["points"], m["baseline"]["points"], m["diff"]["points"]) == pytest.approx((1.5, .5, 1.0))
    assert f["ours"]["n_replies"] == 2 and f["ours"]["listeners_per_reply"] == [2, 2]
    sc = json.loads((fake["out"] / "results" / "scores.json").read_text(encoding="utf-8"))
    assert sc["pairs"]["hi-en"][C.FACTS]["ours"]["value"] == pytest.approx(.875)
    rep = (fake["out"] / "results" / "REPORT.md").read_text(encoding="utf-8")
    assert "facts_and_names" in rep and "mixed_language_reading" in rep and "2.62" in rep


def test_ci_calls_use_the_ps_keys(fake, monkeypatch):
    export(fake)
    adj, _ = adjudicate(fake)
    calls = []
    real_ci, real_paired = A.ci, A.paired_ci
    monkeypatch.setattr(A, "ci", lambda seed, key, x: calls.append(("ci", seed, key)) or real_ci(seed, key, x))
    monkeypatch.setattr(A, "paired_ci", lambda seed, key, x, b: calls.append(("paired", seed, key)) or real_paired(seed, key, x, b))
    score.run(fake["out"], fake["ans"], adjudications=[adj], ci_seed=7)
    assert {c[2] for c in calls} == {"facts_and_names", "mixed_language_reading"}
    assert {c[1] for c in calls} == {7} and {c[0] for c in calls} == {"ci", "paired"}
    assert (C.FACTS, C.MIXED) == ("facts_and_names", "mixed_language_reading")


def test_item_id_collision_is_refused_and_pooled_keys_win():
    from eval.experiments.endterm_listening import common as C
    by_item = {"07": "a"}
    with pytest.raises(ValueError, match="share the item id"):
        C.check_item_ids(["t1/07", "t2/07"], by_item)
    by_pooled = {"t1/07": "a", "t2/07": "b"}
    C.check_item_ids(["t1/07", "t2/07"], by_pooled)
    assert [C.row_of(by_pooled, p) for p in ("t1/07", "t2/07")] == ["a", "b"] and C.row_of(by_item, "t9/07") == "a"
