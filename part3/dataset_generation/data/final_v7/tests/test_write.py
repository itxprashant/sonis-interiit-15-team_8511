from dataset_generation.data.final_v7 import cells as C
from dataset_generation.data.final_v7 import write as W
from shared import tags_v7 as T


def slot(phrase, surface=None, leaf="SCORE", value="out_of", lang=None):
    return {"phrase": phrase, "surface": surface or phrase, "leaf": leaf, "value": value, "lang": lang, "cue": ""}


def test_find_slot_punct_case_and_glued_suffix():
    toks = ["Aapke", "(8/10", "marks)", "aaye,", "25m-ல", "pahunch,", "DR.", "Iyer", "se", "baat"]
    assert W.find_slot(toks, slot("8/10 marks", "8/10")) == (1, 2)
    assert W.find_slot(toks, slot("25m")) == (4, 5)
    assert W.find_slot(toks, slot("Dr. Iyer", "Dr.")) == (6, 7)
    assert W.find_slot(toks, slot("9/10")) is None
    assert W.find_slot(["25mins", "ok"], slot("25m")) is None          # a longer Latin word is not a glued suffix


def test_find_slot_skips_taken_span():
    toks = ["2-1", "se", "jeete", "aur", "phir", "2-1"]
    assert W.find_slot(toks, slot("2-1"), taken=[(0, 1)]) == (5, 6)


def test_plan_row_and_dev_split():
    r = {"id": "v7g:a:hi-en:00001:1", "brief_id": "v7g:a:hi-en:00001", "pair": "hi-en", "cell": "SCORE.out_of", "domain": "school", "script": "latin",
             "status": "ok", "text": "beta ke 8/10 aaye hain", "slots": [slot("8/10")]}
    row, why = W.plan_row(r)
    assert why == "ok" and row["plan"] == [{"i": 2, "j": 3, "leaf": "SCORE", "value": "out_of", "lang": None, "cell": "SCORE.out_of"}]
    assert row["source"] == "v7gen" and row["split"] in ("train", "dev")
    r["slots"] = [slot("7/10")]
    assert W.plan_row(r) == (None, "plan_miss")


def test_allocate_exact_and_briefs_seeded():
    a = W.allocate(1000)
    assert sum(a.values()) == 1000 and set(a) == set(C.CELLS)
    b1, b2 = W.briefs(60), W.briefs(60)
    assert b1 == b2 and len(b1) == 60
    for b in b1:
        assert len(b["slots"]) == W.K and all(len(m) >= 1 for m in b["slots"])
        if C.CELLS[b["cell"]][1] == "hi": assert b["pair"] == "hi-en"
        if b["cell"] in W.LOCK: assert b["script"] in W.LOCKED[b["pair"]]


def test_every_cell_value_is_legal_for_its_surface():
    """a planned value must be one allowed() gives for the planned surface, else the plan's vote is wasted"""
    rng = W.rng_for("final_v7_synth", "test")
    for cell, (_w, prs, doms, gen) in C.CELLS.items():
        for pair in (["hi-en"] if prs == "hi" else ["hi-en", "ta-en"]):
            for d in doms:
                for k in range(1, 7):
                    for s in gen(rng, {"pair": pair, "domain": d, "script": "latin"}, k):
                        assert s["surface"] in s["phrase"], (cell, s)
                        if s["value"]:
                            lang = "hi" if pair == "hi-en" else "ta"
                            assert s["value"] in T.allowed(s["leaf"], s["surface"].split(), lang if s["leaf"] == "ORDINAL" else "en"), (cell, s)


def test_gate_rows_skeleton_cap_and_lid():
    raw = []
    for n in range(30):
        raw.append({"id": f"v7g:c:hi-en:00000:{n}", "brief_id": f"v7g:c:hi-en:{n:05d}", "pair": "hi-en", "cell": "SCORE.out_of", "domain": "school",
                        "script": "latin", "status": "ok", "text": f"aapke bete ke {n % 9 + 1}/10 marks aaye hain test {n} mein", "slots": [slot(f"{n % 9 + 1}/10")]})
    raw.append(dict(raw[0], id="v7g:c:hi-en:00000:99", text="your son scored 5/10 in the test today", slots=[slot("5/10")]))
    kept, drop = W.gate_rows(raw, lambda toks: None)
    assert drop["lid"] == 1 and len(kept) + drop["skeleton_cap"] + drop["near_duplicate"] + drop["duplicate"] == 30
    assert drop["skeleton_cap"] >= 10


def test_gate_word_labels():
    from dataset_generation.data.final_v7.gates import word_labels
    r = {"tokens": ["score", "2-1", "raha"], "tags": ["PLAIN", "SCORE", "PLAIN"], "langs": ["en", "en", "hi"],
             "spans": [{"i": 1, "j": 2, "leaf": "SCORE", "s": "SCORE.versus"}], "pair": "hi-en"}
    assert word_labels(r) == ["EN", "B-SCORE.en~versus", "HI"]
    r["spans"][0]["s"] = "SCORE.default|versus"
    assert word_labels(r)[1] == "B-SCORE.en"


def test_script_seen_and_other_scripts():
    hi = lambda t: {"pair": "hi-en", "tokens": t.split(), "text": t}
    assert W.script_seen(hi("aapka BP 120/80 hai")) == "latin"
    assert W.script_seen(hi("आपका BP 120/80 है")) == "devanagari"
    assert W.script_seen(hi("aapka BP 120/80 hai to check karo please धन्यवाद")) == "mixed"
    ta = lambda t: {"pair": "ta-en", "tokens": t.split(), "text": t}
    assert W.script_seen(ta("உங்க meeting-ல 3/4 share")) == "tamil"
    assert W.script_seen(ta("unga meeting-la share")) == "tanglish"
    assert W.script_seen(ta("మీ investment-ல share")) is None


def test_tanglish_lid():
    w = W.native_words()
    row = lambda t: {"pair": "ta-en", "tokens": t.split(), "text": t}
    assert W.lid_ok(row("Unga D.No. 622/5 file process aagiduchu, just wait till tomorrow 10 AM."), w)
    assert W.lid_ok(row("Profile-la 21k event-a choose pannunga. Rs 1200 fee pay panni registration mudingunga."), w)
    assert not W.lid_ok(row("Please call 1930 for quick help, the update will come in 10 mins today."), w)


def test_briefs_cover_both_pairs_in_a_small_run():
    assert {b["pair"] for b in W.briefs(30)} == {"hi-en", "ta-en"}


def test_plan_any_recovers_from_sibling_message():
    base = {"brief_id": "v7g:a:hi-en:00001", "pair": "hi-en", "cell": "SCORE.out_of", "domain": "school", "script": "latin", "status": "ok"}
    r1 = dict(base, id="v7g:a:hi-en:00001:1", k=1, text="beta ke 7/10 aaye hain", slots=[slot("8/10")])
    sib = {"v7g:a:hi-en:00001": {1: [slot("8/10")], 2: [slot("7/10")]}}
    row, why = W.plan_any(r1, sib)
    assert why == "ok" and row["slots_from"] == 2 and row["plan"][0]["i"] == 2
    row, why = W.plan_any(dict(r1, text="beta ke 9/10 aaye hain"), sib)
    assert row is None and why != "ok"


def _kept(cell, pair, script, n, asked=None):
    return [{"id": f"{cell}:{pair}:{script}:{i}", "cell": cell, "pair": pair, "script": script, "script_asked": asked or script} for i in range(n)]


def test_cap_roman_holds_the_base_share():
    n = 200
    base = W.briefs(n)
    for pair, rom in W.ROMAN.items():
        pb = [b for b in base if b["pair"] == pair]
        share = sum(b["script"] == rom for b in pb) / len(pb)
        assert 0 < share < 1
    rows = _kept("X", "hi-en", "latin", 500) + _kept("X", "hi-en", "devanagari", 50) + _kept("X", "ta-en", "tamil", 100)
    out, dropped = W.cap_roman(rows, n)
    hi = [r for r in out if r["pair"] == "hi-en"]
    pb = [b for b in base if b["pair"] == "hi-en"]
    share = sum(b["script"] == "latin" for b in pb) / len(pb)
    assert sum(r["script"] == "latin" for r in hi) == int(share / (1 - share) * 50) and dropped["hi-en"] == 500 - int(share / (1 - share) * 50)
    assert dropped["ta-en"] == 0 and sum(r["pair"] == "ta-en" for r in out) == 100
    assert out == W.cap_roman(rows, n)[0]                                     # seeded


def test_topup_briefs_target_short_groups_only():
    n = 200
    base = W.briefs(n)
    # every base brief yields K kept rows in its own (canon) script, except hi-en devanagari which yields nothing
    kept = []
    for b in base:
        sc = W.canon(b["script"])
        if b["pair"] == "hi-en" and sc == "devanagari": continue
        kept += _kept(b["cell"], b["pair"], sc, W.K, asked=b["script"])
    kept = [dict(r, id=f"{r['id']}:{j}") for j, r in enumerate(kept)]
    tb = W.topup_briefs(n, kept, 1)
    assert tb and {(b["pair"], b["script"]) for b in tb} == {("hi-en", "devanagari")}
    assert all(b["topup"] == 1 and b["brief_id"].startswith(f"v7g:{b['cell']}:hi-en:t1_") for b in tb)
    assert len({b["brief_id"] for b in tb}) == len(tb) and len(tb) <= 0.5 * n
    assert [b["brief_id"] for b in tb] == [b["brief_id"] for b in W.topup_briefs(n, kept, 1)]   # seeded
