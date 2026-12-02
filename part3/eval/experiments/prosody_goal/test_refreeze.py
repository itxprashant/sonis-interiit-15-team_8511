"""refreeze keeps a reply whose facts are still readable under the current renderer, drops the rest, and renames it."""
import json

from eval.experiments.prosody_goal import refreeze as R
from eval.experiments.prosody_research import cases as C


def a_case(lang="hi", kind="fact"):
    return next(dict(c) for c in C.load(f"{lang}_v1") if c["kind"] == kind and bool(c["facts"]) == (kind == "fact"))


def test_a_kept_case_is_renamed_and_carries_its_new_text():
    case = a_case()
    row, why = R.refreeze(case, "v1")
    assert why == "" and row["id"] == f"v1:{case['id']}" and row["source_set"] == "v1"
    assert row["text"] == case["text"] and row["labels"] == case["labels"] and row["facts"] == case["facts"]
    assert row["frozen_expected"] == case["expected"] and row["text_changed"] == (row["expected"] != case["expected"])
    assert C.handoff(row).text("current") == row["expected"]                         # loads like any study case


def test_a_stale_frozen_text_is_replaced_by_the_current_one():
    case = dict(a_case(), expected="a text the renderer no longer writes")
    row, _ = R.refreeze(case, "v2")
    assert row["text_changed"] and row["expected"] != case["expected"] and all(C.facts_said(row, row["expected"]))


def test_a_fact_with_no_accepted_reading_in_the_new_text_drops_the_case():
    case = a_case()
    case["facts"] = [dict(case["facts"][0], readings=["a reading nobody writes"], surface="9/9/9999")]
    row, why = R.refreeze(case, "v1")
    assert row is None and "9/9/9999" in why


def test_a_reply_the_renderer_cannot_read_is_dropped_with_the_reason():
    row, why = R.refreeze(dict(a_case(), labels=["EN"]), "v1")
    assert row is None and why.startswith("renderer")


def test_a_control_points_at_its_renamed_fact_reply():
    control = a_case(kind="control")
    row, _ = R.refreeze(dict(control, control_of="hx01"), "v3")
    assert row["control_of"] == "v3:hx01"


def test_pick_takes_single_replies_in_set_order_up_to_the_size_and_reports_drops():
    good, bad = a_case(), dict(a_case(), id="bad", facts=[dict(a_case()["facts"][0], readings=["nope"], surface="x")])
    sets = {"hi_v1": [good, bad, dict(good, kind="medium", id="m1"), dict(good, id="g2")], "hi_v2": [dict(good, id="g3"), dict(good, id="g4")]}
    kept, dropped = R.pick("hi", sets=("v1", "v2"), size=3, load=lambda n: sets[n])
    assert [r["id"] for r in kept] == [f"v1:{good['id']}", "v1:g2", "v2:g3"]
    assert [d["id"] for d in dropped] == ["v1:bad"]


def test_the_written_a1_files_are_sixty_loadable_replies_per_language():
    for lang in ("ta", "hi"):
        rows = [json.loads(l) for l in R.out_path(lang, "a1").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == R.A1_SIZE and len({r["id"] for r in rows}) == R.A1_SIZE
        assert {r["source_set"] for r in rows} <= set(R.A1_SETS) and all(r["kind"] in R.A1_KINDS for r in rows)
        assert all(r["id"].startswith(r["source_set"] + ":") for r in rows)
        for r in rows:
            assert C.handoff(r).text("current") == r["expected"] and all(C.facts_said(r, r["expected"]))
