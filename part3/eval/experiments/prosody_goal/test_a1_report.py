"""The A1 report on a fabricated run: paired differences against the as-is arm, E_ta's reading of the English words."""

from eval.experiments.prosody_goal import a1_report as R
from eval.experiments.prosody_research import measure as M

V = "voice1"
CASES = [f"v1:c{i:02d}" for i in range(12)]


def clip(case, arm, rate, dup=False):
    return {"id": f"{case}.{arm}.{V}.r0", "clip": f"{case}.{arm}.{V}.r0" if not dup else f"{case}.M_comma.{V}.r0", "duplicate": dup, "case": case, "kind": "fact",
                "arm": arm, "voice": V, "rep": 0, "articulation_rate": rate, "seconds": 5.0}


def bound(case, arm, cls, pause):
    return {"id": f"{case}.{arm}.{V}.r0", "clip": f"{case}.{arm}.{V}.r0", "duplicate": False, "case": case, "arm": arm, "voice": V, "rep": 0, "index": 0, "cls": cls,
                "gap": 0.2 if pause else 0.0, "pause": pause, "sure": True}


def asr(case, arm, heard, transcript="", dup=False):
    return {"id": f"{case}.{arm}.{V}.r0", "clip": f"{case}.{arm}.{V}.r0" if not dup else f"{case}.M_comma.{V}.r0", "duplicate": dup, "case": case, "arm": arm,
                "voice": V, "rep": 0, "facts": 2, "facts_heard": heard, "transcript": transcript}


def fabricated():
    clips, bounds, a = [], [], []
    for i, c in enumerate(CASES):
        for arm, paused, rate, heard in (("M_comma", False, 4.0, 2), ("M_semi", True, 4.2, 1), ("L_ta", False, 4.0, 2)):
            dup = arm == "L_ta"
            clips.append(clip(c, arm, rate + 0.01 * i, dup))
            if arm == "M_comma":
                clips[-1]["articulation_rate"] = 4.0 + 0.01 * i
            if arm == "M_semi":
                clips[-1]["articulation_rate"] = 4.2 + 0.01 * i
            bounds += [bound(c, arm, "minor", paused), bound(c, arm, "plain", arm == "M_semi" and i % 2 == 0)]
            a.append(asr(c, arm, heard, dup=dup))
    return clips, bounds, a


def test_arms_are_compared_to_the_as_is_arm_and_an_identical_request_is_left_out():
    clips, bounds, a = fabricated()
    rows = R.arm_rows(clips, bounds, a)[V]
    assert [r["arm"] for r in rows] == ["M_comma", "L_ta", "M_semi"]
    by = {r["arm"]: r for r in rows}
    assert by["M_comma"]["marks_paused"] == 0 and by["M_semi"]["marks_paused"] == 1 and by["M_comma"]["unmarked_per_reply"] == 0
    assert by["M_semi"]["unmarked_per_reply"] == 0.5 and by["M_semi"]["facts_heard"] == 12 and by["M_comma"]["facts_heard"] == 24
    p = by["M_semi"]["paired"]
    assert p["marks_paused"]["mean"] == 1.0 and p["marks_paused"]["n"] == 12 and p["marks_paused"]["excludes_zero"]
    assert p["unmarked_per_reply"]["mean"] == 0.5 and p["facts_heard"]["mean"] == -1.0 and abs(p["articulation_rate"]["mean"] - 0.2) < 1e-9
    assert by["L_ta"]["paired"]["marks_paused"]["n"] == 0 and by["L_ta"]["paired"]["marks_paused"]["identical"] == sorted(CASES)
    assert by["L_ta"]["generated"] == 0 and by["M_semi"]["generated"] == 12


def test_csv_values_come_back_typed(tmp_path):
    clips, bounds, a = fabricated()
    M.write_csv(tmp_path / "clips.csv", clips)
    M.write_csv(tmp_path / "boundaries.csv", bounds)
    back = R.read_csv(tmp_path / "boundaries.csv")
    assert back[0]["sure"] is True and back[0]["rep"] == 0 and isinstance(back[0]["gap"], float)
    again = R.arm_rows(R.read_csv(tmp_path / "clips.csv"), back, a)[V]
    assert [r["marks_paused"] for r in again] == [r["marks_paused"] for r in R.arm_rows(clips, bounds, a)[V]]


def test_english_words_read_in_latin_in_tamil_exactly_near_or_not():
    reqs = [{"case": "v1:c00", "voice": V, "arm": "E_ta", "etl": {"payment": "பேமென்ட்", "check": "செக்", "bank": "பேங்க்", "card": "கார்டு"}}]
    rows = [asr("v1:c00", "M_comma", 2, "your payment செக் பேங்க்கு"), asr("v1:c00", "E_ta", 2, "உங்கள் பேமென்ட் செக் பேங்க் கார்ட்")]
    out = R.english_reading(reqs, rows)[V]
    assert out["M_comma"] == {"words": 4, "latin": 1, "tamil_exact": 1, "tamil_near": 1, "other": 1, "replies": 1}
    assert out["E_ta"] == {"words": 4, "latin": 0, "tamil_exact": 3, "tamil_near": 1, "other": 0, "replies": 1}


def test_markdown_has_the_arms_and_the_e_ta_table():
    clips, bounds, a = fabricated()
    text = R.markdown("A1 fake", R.arm_rows(clips, bounds, a), R.english_reading([{"case": "v1:c00", "voice": V, "arm": "E_ta", "etl": {"bank": "பேங்க்"}}],
                                                                                [asr("v1:c00", "M_comma", 2, "bank"), asr("v1:c00", "E_ta", 2, "பேங்க்")]))
    assert "| M_semi |" in text and "= `M_comma` (same request)" in text and "how the recogniser wrote the English words" in text
