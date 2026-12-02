"""The prosody_goal replies: the study's per-set checks, no overlap with the study's v1-v16 or with each other, v18 runs."""
import json
import re
from pathlib import Path

import pytest

from eval.experiments.prosody_goal import cases_goal as G
from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research import test_cases as study
from shared.paths import EVAL_DATA

STUDY = Path(C.HERE)
NAMES = [n for n in G.SETS if G.path_of(n).exists()]
VERSIONS = ["v17", "v18", "v19", "v20", "v21", "v22"]
SIZES = {"v17": 30, "v18": 20, "v19": 30, "v20": 30, "v21": 30, "v22": 90}
YEARS = {"2026", "2027", "2028"}


def test_every_registered_set_is_frozen():
    assert sorted(NAMES) == sorted(G.SETS) and len(G.SETS) == 2 * len(VERSIONS)


@pytest.mark.parametrize("name", NAMES)
def test_frozen_file_is_what_the_spec_writes(name):
    want = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in G.build_rows(name))
    assert G.path_of(name).read_text(encoding="utf-8") == want, "re-run: python -m eval.experiments.prosody_goal.cases_goal " + name


@pytest.mark.parametrize("name", NAMES)
def test_the_studys_checks_hold(name, monkeypatch):
    monkeypatch.setattr(C, "load", G.load)                       # the study's tests read through ``cases.load``
    study.test_the_frontend_still_writes_the_frozen_handoff_and_every_accepted_reading_is_in_it(name)
    study.test_controls_have_no_fact_and_name_a_fact_reply(name)


@pytest.mark.parametrize("name", NAMES)
def test_size_and_make_up(name):
    rows = G.load(name)
    v = name.split("_")[1]
    assert len(rows) == SIZES[v]
    kinds = [r["kind"] for r in rows]
    if v == "v18":
        assert kinds.count("fact") == 10 and kinds.count("run") == 10
        return
    k = 3 if v == "v22" else 1                                   # v22 is three v21-sized blocks
    assert (kinds.count("fact"), kinds.count("control"), kinds.count("medium")) == (16 * k, 6 * k, 8 * k)
    facts = {r["id"] for r in rows if r["kind"] == "fact"}
    made_of = [m for r in rows if r["kind"] == "medium" for m in re.findall(r"\b(\w+)\b", r["note"]) if m in facts]
    assert sorted(made_of) == sorted(facts), "every reply with facts is in exactly one message"
    assert all(len(r["note"].split(" + ")) == 2 for r in rows if r["kind"] == "medium")


def test_no_case_is_an_eval_set_reply():
    known = {json.loads(l)["text"].strip() for l in open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8")}  # noqa: SIM115 - handle lifetime kept as written
    known |= {json.loads(l)["text"].strip() for l in open(EVAL_DATA / "handwritten" / "final.jsonl", encoding="utf-8")}  # noqa: SIM115 - handle lifetime kept as written
    for name in NAMES:
        assert not [c["id"] for c in G.load(name) if c["text"].strip() in known]


# ------------------------------------------------------------------------------------------------ no overlap
def _keys(rows):
    """Fact values (money amount, day+month, hour+minute, code characters, span ends), digit groups of 3 or more digits
    (years 2026-2028 excepted) and reply texts of a list of rows."""
    out = set()
    for r in rows:
        out.add(("text", " ".join(r["text"].split())))
        flat = re.sub(r"(?<=\d),(?=\d)", "", r["text"])              # 2,330 is one number
        out |= {("digits", g) for g in re.findall(r"\d{3,}", flat) if g not in YEARS}
        for f in r["facts"]:
            v = f["value"]
            if f["cls"] == "MONEY":
                out.add(("money", v["amount"], v["scale"]))
            elif f["cls"] == "DATETIME" and v["kind"] == "date":
                out.add(("date", v["day"], v["month"]))
            elif f["cls"] == "DATETIME":
                out.add(("time", v["hour"], v["minute"]))
            elif f["cls"] == "RANGE":
                out.add(("span", v["from"]["value"], v["to"]["value"]))
            else:
                out.add(("code", v["chars"]))
    return out


def _study_rows():
    rows = []
    for p in sorted(STUDY.glob("cases_*_v*.jsonl")):
        rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def _mine(v):
    return [r for lang in ("ta", "hi") if G.path_of(f"{lang}_{v}").exists() for r in G.load(f"{lang}_{v}")]


@pytest.mark.parametrize("v", VERSIONS)
def test_no_overlap_with_the_studys_v1_to_v16(v):
    study_keys = _keys(_study_rows())
    assert {p.name for p in STUDY.glob("cases_*_v16.jsonl")} == {"cases_ta_v16.jsonl", "cases_hi_v16.jsonl"}
    clash = sorted(_keys(_mine(v)) & study_keys, key=str)
    assert not clash, clash


def test_the_sets_are_disjoint_from_each_other():
    keys = {v: _keys(_mine(v)) for v in VERSIONS}
    for i, a in enumerate(VERSIONS):
        for b in VERSIONS[i + 1:]:
            assert not (keys[a] & keys[b]), (a, b, sorted(keys[a] & keys[b], key=str))


@pytest.mark.parametrize("name", NAMES)
def test_ids_and_texts_are_unique_inside_a_set(name):
    rows = G.load(name)
    assert len({r["id"] for r in rows}) == len(rows)
    singles = [r["text"] for r in rows if r["kind"] != "medium"]
    assert len(set(singles)) == len(singles)


# ------------------------------------------------------------------------------------------------ v18: unmarked runs
MARKS = ",;:.!?।"


def runs(text):
    """Lengths of the runs of words with no mark between them: a mark ends a run when it closes a word (a comma inside
    ``₹2,330`` or ``5:30`` does not)."""
    out, n = [], 0
    for w in text.split():
        n += 1
        if w[-1] in MARKS:
            out.append(n)
            n = 0
    return out + [n]


@pytest.mark.parametrize("name", [n for n in NAMES if n.endswith("v18")])
def test_every_v18_reply_has_a_run_of_twelve_spoken_words(name):
    rows = G.load(name)
    for r in rows:
        assert max(runs(r["expected"])) >= 12, (r["id"], runs(r["expected"]))
        assert max(runs(r["text"])) >= 12, (r["id"], "in the written reply too", runs(r["text"]))
    assert sum(max(runs(r["expected"])) >= 16 for r in rows) >= 4, "a few runs of sixteen words or more"
    assert sum(r["kind"] == "fact" for r in rows) == len(rows) // 2


@pytest.mark.parametrize("name", [n for n in NAMES if n.endswith("v18")])
def test_v18_facts_sit_in_or_next_to_the_long_run(name, monkeypatch):
    for r in (r for r in G.load(name) if r["facts"]):
        segs, cur = [], []
        for w in r["expected"].split():
            cur.append(w)
            if w[-1] in MARKS:
                segs.append(cur)
                cur = []
        segs.append(cur)
        i = max(range(len(segs)), key=lambda k: len(segs[k]))
        near = " ".join(w for s in segs[max(0, i - 1):i + 4] for w in s)
        assert all(C.facts_said(r, near)), r["id"]


@pytest.mark.parametrize("v", ["v22"])
def test_v22_facts_are_distinct_inside_the_set(v):
    seen = {}
    for lang in ("ta", "hi"):
        keys = [k for r in G.load(f"{lang}_{v}") if r["kind"] == "fact" for k in _keys([r]) if k[0] != "text"]
        seen[lang] = keys
        assert len(keys) == len(set(keys)), [k for k in set(keys) if keys.count(k) > 1]
    assert set(seen["ta"]) == set(seen["hi"]), "Tamil and Hindi carry the same facts"
