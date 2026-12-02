"""The frozen development replies still mean what the audio arms assume."""
import pytest
from frontend.handoff import POLICIES, letters

from eval.experiments.prosody_research import cases as C
from eval.experiments.prosody_research.cases_author import SETS

SETS_FROZEN = [name for name in SETS if C.path_of(name).exists()]


@pytest.mark.parametrize("name", SETS_FROZEN)
def test_the_frontend_still_writes_the_frozen_handoff_and_every_accepted_reading_is_in_it(name):
    for case in C.load(name):
        h = C.handoff(case)                                        # raises when the plain handoff changed
        assert len(case["labels"]) == len(case["text"].split())
        assert all(C.facts_said(case, case["expected"])), case["id"]
        for policy in POLICIES:
            text = h.text(policy)
            assert letters(text) == letters(case["expected"]), (case["id"], policy)
            if policy != "joined":                                 # "…two oneக்கு": the same letters, but the word-level text
                assert all(C.facts_said(case, text)), (case["id"], policy)   # check no longer sees "one" as a word
            flat, at = letters(text), 0
            for g in h.groups():
                want = letters("".join(g["words"]))
                at = flat.index(want, at) + len(want)              # every protected reading whole and in spoken order


@pytest.mark.parametrize("name", SETS_FROZEN)
def test_controls_have_no_fact_and_name_a_fact_reply(name):
    rows = {c["id"]: c for c in C.load(name)}
    for c in rows.values():
        if c["kind"] == "control":
            assert rows[c["control_of"]]["kind"] == "fact" and not c["facts"]
            assert not any(ch.isdigit() for ch in c["text"])
        if c["kind"] == "fact":
            assert c["facts"] and len(c["text"].split()) <= 40          # a Part 3 reply has at most 40 words
        if c["kind"] in ("medium", "long"):
            assert len(c["text"].split()) > 20 and not c["facts"]       # read for timing and omissions, not scored as facts


def test_no_case_is_an_eval_set_reply():
    import json

    from shared.paths import EVAL_DATA
    known = {json.loads(l)["text"].strip() for l in open(EVAL_DATA / "clean" / "final.jsonl", encoding="utf-8")}  # noqa: SIM115 - handle lifetime kept as written
    known |= {json.loads(l)["text"].strip() for l in open(EVAL_DATA / "handwritten" / "final.jsonl", encoding="utf-8")}  # noqa: SIM115 - handle lifetime kept as written
    for name in SETS_FROZEN:
        assert not [c["id"] for c in C.load(name) if c["text"].strip() in known]
