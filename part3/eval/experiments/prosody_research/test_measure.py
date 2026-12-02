"""The CPU measurements on a fabricated run whose answer is known."""
import json

import pytest

from eval.experiments.prosody_research import design as D
from eval.experiments.prosody_research import job as J
from eval.experiments.prosody_research import measure as M


def fake_run(tmp_path, pause_after=None, shift=0.0):
    """A smoke-table run in which every word lasts 0.2 s with 0.02 s between words, plus the pauses asked for:
    ``pause_after[(arm, word index)] = seconds``. ``shift`` misplaces every aligned word of the composites."""
    pause_after = pause_after or {}
    requests = D.table("smoke_v1")
    table = J.case_table(requests)
    (tmp_path / "cases.json").write_text(json.dumps(table, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in requests), encoding="utf-8")
    (tmp_path / "bind.json").write_text(json.dumps({"design": "smoke_v1", "generator": {"frame_rate": 25.0}}), encoding="utf-8")
    tts, align, compose = [], [], []

    def layout(n_words, pauses, lead=0.1):
        t, times, sil = lead, [], [(0.0, lead)]
        for i in range(n_words):
            times.append([round(t, 3), round(t + 0.2, 3)])
            t += 0.2
            gap = pauses.get(i, 0.02)
            if i < n_words - 1:
                if gap >= 0.03:
                    sil.append((round(t, 3), round(t + gap, 3)))
                t += gap
        sil.append((round(t, 3), round(t + 0.1, 3)))
        return times, sil, round(t + 0.1, 3)

    for r in requests:
        if r["kind"] == "reply" and not r.get("same_as"):
            n = len(table[r["case"]]["words"])
            times, sil, total = layout(n, {i: s for (arm, i), s in pause_after.items() if arm == r["arm"]})
            tts.append({"id": r["id"], "frames": int(total * 25), "chunked": False, "pieces": [{"text": r["text"], "frames": int(total * 25)}],
                            "raw_seconds": total + 0.3, "raw_lead_silence": 0.2, "raw_trail_silence": 0.3, "generation_seconds": 1.0})
            one = {"times": times, "confidence": [0.9] * n, "score": -0.2, "dropped": 0, "unaligned": []}
            align.append({"id": r["id"], "seconds": total, "silences": [list(s) for s in sil], "single": one, "dual": one})
        if r["kind"] == "composite":
            n, b = len(table[r["case"]]["words"]), r["boundary"]
            times, sil, total = layout(n, {b: r["gap_s"] if r["gap_s"] else 0.0}, lead=0.0)
            sil = [s for s in sil if s[0] > 0 and s[1] < total]          # composites are cut to their speech
            moved = [[a + shift, e + shift] for a, e in times]
            compose.append({"id": r["id"], "left": r["left"], "right": r["right"], "gap_s": r["gap_s"], "boundary": b, "boundary_kind": r["boundary_kind"],
                                "left_end": times[b][1], "right_start": times[b + 1][0], "seconds": total})
            one = {"times": moved, "confidence": [0.9] * n, "score": -0.2, "dropped": 0, "unaligned": []}
            align.append({"id": r["id"], "seconds": total, "silences": [list(s) for s in sil], "single": one, "dual": one})
    for name, rows in (("tts", tts), ("align", align), ("compose", compose)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return M.Run(tmp_path), table


def test_a_correct_aligner_is_admitted_and_a_misplaced_one_is_not(tmp_path):
    (tmp_path / "good").mkdir()
    run, _ = fake_run(tmp_path / "good")
    val = M.validation(run)
    assert val["admitted"] and val["chosen"] and all(val["checks"].values())
    report = val["variants"][val["chosen"]]["report"]
    assert report["edge_median_s"] == 0 and report["attributed"] == 1 and report["no_false_pause"] == 1
    paired = M.paired_validation(run)
    assert paired["admitted"] and paired["variants"][paired["chosen"]]["report"]["on_boundary"] == 1
    assert paired["variants"][paired["chosen"]]["report"]["error_median_ms"] == 0
    (tmp_path / "bad").mkdir()
    run, _ = fake_run(tmp_path / "bad", shift=0.45)
    val = M.validation(run)
    assert not val["admitted"] and not val["checks"]["edge_median"]
    assert not M.paired_validation(run)["admitted"]                # words misplaced by 0.45 s put the silence on a neighbour


def test_pauses_land_in_the_class_of_their_boundary_and_arm_differences_are_paired(tmp_path):
    requests = D.table("smoke_v1")
    table = J.case_table(requests)
    case = table["ta06"]
    glued = next(b["index"] for b in case["boundaries"] if b["glued"])
    marked = next(b["index"] for b in case["boundaries"] if b["mark"] != "none" and not b["in_group"])
    inside = next(b["index"] for b in case["boundaries"] if b["in_group"])
    run, _ = fake_run(tmp_path, pause_after={("A", glued): 0.3, ("A", marked): 0.25, ("C", marked): 0.25, ("A", inside): 0.5})
    clips, bounds = M.clip_rows(run, "single", "edges")
    a = next(c for c in clips if c["id"] == "ta06.A.member_k_pvcmix_ta.r0")
    c = next(x for x in clips if x["id"] == "ta06.C.member_k_pvcmix_ta.r0")
    assert (a["pauses_glued"], a["pauses_inside_group"], a["pauses_minor"], a["unmarked_pauses"], a["long_pauses"]) == (1, 1, 1, 2, 1)
    assert (c["pauses_glued"], c["pauses_inside_group"], c["pauses_minor"], c["unmarked_pauses"]) == (0, 0, 1, 0)
    assert a["pauses"] == 3 and a["pause_seconds"] == pytest.approx(1.05) and a["articulation_rate"] > a["total_rate"]
    row = next(b for b in bounds if b["id"] == a["id"] and b["index"] == glued)
    assert row["cls"] == "glued" and row["pause"] and row["gap"] == pytest.approx(0.3)
    con = M.contrasts(run, clips, bounds)["member_k_pvcmix_ta"]["C - A"]
    assert con["unmarked_pauses"]["n"] == 2 and con["unmarked_pauses"]["negative"] == 2      # ta01 and ta06 both carry the layout
    assert con["glued_pause_share"]["mean"] < 0 and con["marked_pause_share"]["mean"] == 0
    assert "ta06" in con["unmarked_pauses"]["cases"]
    text = M.tables(run, M.validation(run), clips, bounds, M.contrasts(run, clips, bounds))
    assert "Aligner admission" in text and "C - A" in text


def test_boundary_class_and_generator_joins():
    b = {"in_group": False, "glued": False, "source_mark": "none", "mark": "none", "group_edge": False, "switch": True}
    assert M.boundary_class(b) == "switch"
    assert M.boundary_class(dict(b, group_edge=True)) == "group_edge"
    assert M.boundary_class(dict(b, source_mark="major")) == "lost_major"             # only the source had it
    assert M.boundary_class(dict(b, source_mark="major", mark="minor")) == "major"
    assert M.boundary_class(dict(b, glued=True, source_mark="minor")) == "glued"
    assert M.boundary_class(dict(b, in_group=True, mark="minor")) == "inside_group_marked"
    words = ["one", "two", "three", "four", "five"]
    assert M.join_boundaries(words, [{"text": "one two,"}, {"text": "three four."}, {"text": "five"}]) == [1, 3]


def test_bootstrap_is_deterministic_and_reports_direction():
    one = M.bootstrap([1.0, 2.0, 0.0, 1.0, 3.0], "x")
    assert one == M.bootstrap([1.0, 2.0, 0.0, 1.0, 3.0], "x")
    assert one["mean"] == 1.4 and one["positive"] == 4 and one["lo"] > 0 and one["excludes_zero"]
    assert not M.bootstrap([1.0, -1.0, 0.5, -0.5], "y")["excludes_zero"]
    assert M.bootstrap([], "z") == {"n": 0}
