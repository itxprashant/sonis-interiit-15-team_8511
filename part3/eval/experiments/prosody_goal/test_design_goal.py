"""The A1 tables: every arm says the same words, one thing differs, the seed is shared, nothing is generated twice."""
import json
import subprocess
import sys

import pytest
from frontend.handoff import letters

from eval.experiments.prosody_goal import design_goal as G
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import job as J


@pytest.fixture(scope="module")
def lookup():
    words = {h.tokens[i].core.lower() for c in D._cases("ta_a1") for h in [C.handoff(c)] for i in G.english_words(h)}
    return {w: "ட" + w[:3] for w in words}                      # a stand-in for IndicXlit (needs weights): Tamil letters, one per word


@pytest.fixture(scope="module")
def tables(lookup):
    out = {}
    for lang in ("ta", "hi"):
        rows = G.a1_requests(f"a1_{lang}_v1", lang, (D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0]), D._cases(f"{lang}_a1"), lookup)
        D.EXTENSIONS["t_" + lang] = lambda rows=rows: rows
        out[lang] = D.table("t_" + lang)
    return out


def cells(rows):
    out = {}
    for r in rows:
        out.setdefault((r["case"], r["voice"], r["rep"]), {})[r["arm"]] = r
    return out


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_arms_voices_and_size(tables, lang):
    rows = tables[lang]
    assert {r["arm"] for r in rows} == set(G.ARMS[lang]) and {r["rep"] for r in rows} == {0} and {r["kind"] for r in rows} == {"reply"}
    assert {r["voice"] for r in rows} == {D.PART2_VOICE[lang], D.PROMPT_PILOT[lang][0]}
    assert len(cells(rows)) == 120 and len(rows) == 120 * len(G.ARMS[lang])
    assert len({r["cases"] for r in rows}) == 1 and all(r["case"].count(":") == 1 for r in rows)


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_one_seed_per_cell_and_the_voice_language_stays_the_requests(tables, lang):
    for (case, voice, rep), arms in cells(tables[lang]).items():
        assert {r["seed"] for r in arms.values()} == {D.seed_for(case, voice, rep)}
        assert {r["language"] for r in arms.values()} == {lang}
        assert {a for a, r in arms.items() if "gen_language" in r} == {"L_none", "L_en"}
        assert arms["L_none"]["gen_language"] is None and arms["L_en"]["gen_language"] == "en"
        assert {a: r["speed"] for a, r in arms.items() if r["speed"]} == dict(G.SPEED_ARMS)
        assert all(r["gen"] == {} and not r["segments"] for r in arms.values())


@pytest.mark.parametrize("lang", ["ta", "hi"])
def test_every_arm_but_e_ta_speaks_the_as_is_words_and_changes_only_its_marks(tables, lang):
    for arms in cells(tables[lang]).values():
        base = arms["M_comma"]["text"]
        for arm, r in arms.items():
            if arm == "E_ta":
                continue
            assert letters(r["text"]) == letters(base), arm
            if not arm.startswith("M_"):
                assert r["text"] == base, arm
        assert arms["M_semi"]["text"] == base.replace(",", ";") and arms["M_ellipsis"]["text"] == base.replace(",", "...")
        assert arms["M_double"]["text"] == base.replace(",", ",,") and arms["M_dash"]["text"] == base.replace(",", " -")
        if lang == "hi":
            assert arms["M_danda"]["text"] == base.replace(".", "।")


def test_e_ta_changes_only_the_script_of_the_plain_english_words(tables, lookup):
    changed = 0
    for (case, voice, rep), arms in cells(tables["ta"]).items():
        r, base = arms["E_ta"], arms["M_comma"]
        h = C.handoff(next(c for c in C.load("ta_a1") if c["id"] == case))
        words, new = G.spoken_words(h), r["align_words"]
        assert len(new) == len(words) and r["text"].split() and len(r["text"].replace(" -", "").split()) == len(base["text"].split())
        swapped = {i for i in G.english_words(h)}
        spoken = h.words()
        for k, i in enumerate(spoken):
            assert new[k] == (lookup[words[k].lower()] if i in swapped else words[k])
        assert set(r["etl"]) == {words[k].lower() for k, i in enumerate(spoken) if i in swapped}
        changed += bool(r["etl"])
        assert (r["text"] == base["text"]) == (not r["etl"])
    assert changed > 100


def test_a_duplicate_request_is_marked_not_generated(tables):
    for lang, rows in tables.items():
        by_id = {r["id"]: r for r in rows}
        for r in rows:
            if r.get("same_as"):
                assert (r["voice"], r["seed"], r["text"], r["speed"], r.get("gen_language", "-")) == \
                       (by_id[r["same_as"]]["voice"], by_id[r["same_as"]]["seed"], by_id[r["same_as"]]["text"], by_id[r["same_as"]]["speed"],
                        by_id[r["same_as"]].get("gen_language", "-"))
        same = {r["arm"] for r in rows if r.get("same_as")}
        assert ("L_ta" if lang == "ta" else "L_hi") in same and not {"L_none", "L_en", "S_09", "S_11", "M_comma"} & same
        assert {r["same_as"].split(".")[1] for r in rows if r["arm"] in ("L_ta", "L_hi")} == {"M_comma"}


def test_marks_arms_are_generated_only_where_the_reply_has_the_mark(tables):
    ta = {r["arm"] for r in tables["ta"] if not r.get("same_as")}
    assert "L_ta" not in ta and {"M_semi", "E_ta"} <= ta
    assert 0 < sum(1 for r in tables["hi"] if r["arm"] == "M_danda" and not r.get("same_as")) < 120


def test_the_extension_is_found_through_the_study_registry(tmp_path, monkeypatch, lookup):
    assert {"a1_ta_v1", "a1_hi_v1"} <= set(D.names()) and "a1_ta_v1" not in D.DESIGNS
    path = tmp_path / "etl.json"
    path.write_text(json.dumps(lookup, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("A1_ETL", str(path))
    ta, hi = D.table("a1_ta_v1"), D.table("a1_hi_v1")
    assert len(ta) == 1320 and len(hi) == 1320 and D.digest(ta) == D.digest(D.table("a1_ta_v1"))
    assert sum(1 for r in ta if not r.get("same_as")) == 998 and sum(1 for r in hi if not r.get("same_as")) == 874


def test_a_missing_lookup_stops_the_tamil_table(tmp_path, monkeypatch):
    monkeypatch.setenv("A1_ETL", str(tmp_path / "none.json"))
    with pytest.raises(FileNotFoundError):
        D.table("a1_ta_v1")


def test_the_job_hands_the_generator_its_language_and_speed():
    assert J.generator_language({"language": "ta"}) == "ta"
    assert J.generator_language({"language": "ta", "gen_language": None}) is None
    assert J.generator_language({"language": "hi", "gen_language": "en"}) == "en"
    src = open(J.__file__, encoding="utf-8").read()  # noqa: SIM115 - handle lifetime kept as written
    assert "generator_language(r), prompt, cfg" in src and "speed=r[\"speed\"], duration=duration" in src      # the whole-reply call


def test_the_job_cli_lists_the_a1_tables():
    out = subprocess.run([sys.executable, "-c", "from eval.experiments.prosody_research import design as D; print(D.names())"],
                         capture_output=True, text=True, check=True).stdout
    assert "a1_ta_v1" in out
