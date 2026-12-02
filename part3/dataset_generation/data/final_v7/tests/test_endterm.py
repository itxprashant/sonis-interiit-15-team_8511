"""Endterm cells (cells.NEW_CELLS), prompt v7b, the held-out filter and `write.py dry --cells new`."""
import contextlib
import io
import json

import pytest

from dataset_generation.data.final_v7 import cells as C
from dataset_generation.data.final_v7 import label as L
from dataset_generation.data.final_v7 import prompt as V7A
from dataset_generation.data.final_v7 import prompt_v7b as V7B
from dataset_generation.data.final_v7 import write as W
from shared.rng import rng_for

NEW = ["count_vs_id", "mixed_fraction", "dot_clock", "and_between", "bhojpuri", "proper_nouns"]


@pytest.fixture(autouse=True)
def _reset_cells():
    yield
    W.ACTIVE[:] = []


def test_v7b_edits_apply_once_and_change_the_prompt():
    assert V7B.VERSION == "v7b" and len(V7B.EDITS) >= 9
    for old, new in V7B.EDITS:
        assert V7A.SYSTEM.count(old) == 1 and old != new
    assert V7B.SYSTEM != V7A.SYSTEM
    s = V7B.SYSTEM
    assert "NAME: a proper noun" in s and "NAME is a PERSON only" not in s
    assert "3 1/2 (2 tokens)" in s and "12000 log" in s and "2.45 baje" in s and "Bhojpuri आ" in s and "रउआ" in s
    assert V7B.EXAMPLES == V7A.EXAMPLES and V7B.parse is V7A.parse
    msgs = V7B.build_messages({"pair": "hi-en", "tokens": ["Kyoto", "mein", "3", "1/2"]})
    assert msgs[0]["content"] == V7B.SYSTEM and len(msgs) == 6


def test_label_prompt_switch_changes_sha_and_default_is_v7a():
    sha_a = L.PROMPT_SHA
    try:
        L.use_prompt("v7b")
        assert L.P is V7B and L.PROMPT_SHA != sha_a and L.PROMPT_SHA == L.prompt_sha(V7B)
    finally:
        L.use_prompt("v7a")
    assert L.P is V7A and L.PROMPT_SHA == sha_a


def test_new_cells_make_briefs_with_slot_values():
    W.select_cells("new")
    assert W.ACTIVE == NEW and set(W.allocate(1300)) == set(NEW)
    bs = W.briefs(120)
    assert bs == W.briefs(120) and len(bs) == 120 and {b["cell"] for b in bs} == set(NEW)
    for b in bs:
        assert len(b["slots"]) == W.K
        for m in b["slots"]:
            assert m
            for s in m: assert s["phrase"] and s["leaf"] and s["cue"] and s["surface"] in s["phrase"]
        if b["cell"] == "bhojpuri":
            assert b["pair"] == "hi-en" and b["script"] == "devanagari" and b["lang_actual"] == "bho"
            assert any("Bhojpuri words" in m[0]["cue"] for m in b["slots"])
        else: assert "lang_actual" not in b
    W.ACTIVE[:] = []
    assert set(W.allocate(100)) == set(C.CELLS)                 # default table unchanged


def test_minimal_pairs_share_digits_and_flip_the_leaf():
    rng = rng_for("final_v7_synth", "test_pairs")
    ctx = {"pair": "hi-en", "domain": "election", "script": "latin"}
    one, two = C.g_count_vs_id(rng, ctx, 1), C.g_count_vs_id(rng, ctx, 2)
    assert one[0]["leaf"] == "CARDINAL" and two[0]["leaf"] == "ID" and one[0]["surface"].replace(",", "") == two[0]["surface"].lstrip("0")
    ctx = {"pair": "ta-en", "domain": "mixed", "script": "tamil"}
    bare, unit = C.g_mixed_fraction(rng, ctx, 1), C.g_mixed_fraction(rng, ctx, 2)
    assert bare[0]["leaf"] == "FRACTION" and len(bare[0]["phrase"].split()) == 2 and unit[0]["leaf"] == "MEASURE"
    assert unit[0]["phrase"].startswith(bare[0]["phrase"])
    ctx = {"pair": "hi-en", "domain": "mixed", "script": "devanagari"}
    clock, dec = C.g_dot_clock(rng, ctx, 1), C.g_dot_clock(rng, ctx, 2)
    assert clock[0]["leaf"] == "DATETIME" and dec[0]["leaf"] in ("MEASURE", "MONEY")
    ctx = {"pair": "hi-en", "domain": "bank", "script": "latin"}
    facts, rng_ = C.g_and_between(rng, ctx, 1), C.g_and_between(rng, ctx, 2)
    assert len(facts) == 2 and rng_[0]["leaf"] == "RANGE" and len(rng_) == 1


def test_clock_cue_before_the_time_stays_outside_the_span():
    seen = set()
    for i in range(60):
        rng = rng_for("final_v7_synth", f"clock{i}")
        s = C.g_dot_clock(rng, {"pair": "hi-en", "domain": "mixed", "script": "latin"}, 1)[0]
        seen.add((s["phrase"] == s["surface"], s["lang"]))
        if s["phrase"] != s["surface"]: assert s["phrase"].split()[0] in ("subah", "shaam") and s["surface"] == s["phrase"].split()[1]
    assert (False, None) in seen and any(a for a, _ in seen)


def test_heldout_filter_in_slots_and_rows(tmp_path):
    held = C.load_heldout()
    assert held and "श्रद्धालु" in held and "kyoto" in held                    # nested strings of every key are walked
    assert C.has_heldout("aaj 3 Fishermen aaye", held) and C.has_heldout("Kyoto-ல meeting") and not C.has_heldout("3 log aaye")
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"a": ["x y"], "b": {"c": ["Zed"]}}), encoding="utf-8")
    assert C.load_heldout(p) == {"x", "y", "zed"}
    assert C.load_heldout(tmp_path / "missing.json") == set()
    for name in ("count_vs_id", "mixed_fraction", "dot_clock", "and_between", "bhojpuri"):
        for i in range(30):
            slots = C.NEW_CELLS[name][3](rng_for("final_v7_synth", f"h{name}{i}"), {"pair": "hi-en", "domain": C.NEW_CELLS[name][2][0], "script": "latin"}, 1 + i % 5)
            assert not any(C.has_heldout(s["phrase"]) for s in slots)
    raw = [{"id": f"v7g:c:hi-en:0000{n}:1", "brief_id": f"v7g:c:hi-en:0000{n}", "pair": "hi-en", "cell": "count_vs_id", "domain": "bank", "script": "latin", "status": "ok",
                "text": t, "slots": [{"phrase": "4500", "surface": "4500", "leaf": "CARDINAL", "value": None, "lang": None, "cue": ""}]}
           for n, t in enumerate(["aaj 4500 log aaye hain bank mein", "aaj 4500 fishermen aaye hain bank mein"])]
    kept, drop = W.gate_rows(raw, lambda toks: None, heldout=held)
    assert [r["id"] for r in kept] == [raw[0]["id"]] and drop["heldout"] == 1
    kept, drop = W.gate_rows(raw, lambda toks: None)                      # no filter without a set (old behaviour)
    assert drop["heldout"] == 0 and len(kept) == 2


def test_proper_nouns_use_gazetteer_values_or_persons_only(monkeypatch):
    calls = []

    def fake(category, script, rng, gaz_dir=None, top=400):
        calls.append((category, script)); return {"person": "Ingrid Larsen", "place": "Lima", "org": "Acme Trust", "brand": "Foobar", "work": "Some Film"}[category]
    import dataset_generation.data.final_v7.gazetteer as G
    monkeypatch.setattr(G, "slot_values", fake)
    s = C.g_proper_nouns(rng_for("final_v7_synth", "pn"), {"pair": "hi-en", "domain": "mixed", "script": "latin"}, 1)
    assert s and all(x["leaf"] == "NAME" for x in s) and calls and {c for c, _ in calls} <= {"person", "place", "org", "brand", "work"}

    def missing(*a, **k): raise FileNotFoundError("no gazetteer")
    monkeypatch.setattr(G, "slot_values", missing)
    s = C.g_proper_nouns(rng_for("final_v7_synth", "pn2"), {"pair": "ta-en", "domain": "mixed", "script": "tamil"}, 1)
    assert s and all(x["leaf"] == "NAME" and "நாட்டு" not in x["phrase"] for x in s)       # persons from names.tsv, in the reply's script
    assert any(0x0B80 <= ord(ch) <= 0x0BFF for x in s for ch in x["phrase"])


def test_dry_prints_new_cell_prompts():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        W.main(["dry", "--cells", "new", "--n", "6", "--total", "300"])
    out = buf.getvalue()
    assert out.count("Items per message:") == 6 and "v7g:" in out
    assert any(c in out for c in NEW)
    with pytest.raises(SystemExit): W.main(["dry", "--cells", "nope"])


def test_bhojpuri_brief_text_and_plan_row_keeps_lang_actual():
    W.select_cells("bhojpuri")
    b = W.briefs(10)[0]
    user = W.messages(b)[1]["content"]
    assert "BHOJPURI" in user and "Language pair: hi-en (the language is BHOJPURI, not Hindi)" in user
    phrases = " ".join(x["phrase"] for x in b["slots"][0])
    r = {"id": b["brief_id"] + ":1", "brief_id": b["brief_id"], "pair": "hi-en", "cell": "bhojpuri", "domain": b["domain"], "script": "devanagari", "status": "ok",
             "text": f"रउआ के {phrases} बा आजु", "slots": b["slots"][0], "lang_actual": "bho"}
    row, why = W.plan_row(r)
    assert why == "ok" and row["lang_actual"] == "bho"
