"""C3 cells (cells.C3_CELLS): 24-hour hrs clocks vs h:mm durations, d/m slash dates vs slash fractions with a unit."""
import re

from dataset_generation.data.final_v7 import cells as C
from dataset_generation.data.final_v7 import write as W
from shared.rng import rng_for


def teardown_function():
    W.ACTIVE[:] = []
    W.C2[0] = False


def slots(name, pair, script, n=200):
    gen = C.C3_CELLS[name][3]
    out = []
    for i in range(n):
        ctx = dict(pair=pair, domain=C.C3_CELLS[name][2][0], script=script)
        out += [(1 + i % 5, s) for s in gen(rng_for("final_v7_synth", f"t{name}{i}"), ctx, 1 + i % 5)]
    return out


def test_select_c3():
    W.select_cells("c3")
    assert W.ACTIVE == list(C.C3_CELLS) and W.C2[0] == "c3" and set(W.allocate(100)) == set(C.C3_CELLS)
    W.select_cells("c3:slash_date")
    assert W.ACTIVE == ["slash_date"] and W.is_endterm_cell("slash_date")
    W.select_cells("c2")
    assert "hrs_clock" not in W.table()


def test_hrs_clock_shapes_never_collide():
    for pair, sc in (("hi-en", "latin"), ("ta-en", "tamil")):
        for k, s in slots("hrs_clock", pair, sc):
            t = s["surface"].split()[0]
            if k % 2:
                assert s["leaf"] == "DATETIME" and s["lang"] == "en" and s["exact"]
                assert re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d|([01]\d|2[0-3])[0-5]\d", t), t     # a leading zero or 4 digits, never 6:30
            else:
                assert s["leaf"] == "MEASURE" and re.fullmatch(r"[1-9]:[0-5]\d", t), t           # a duration: never a leading zero
            assert not re.search(r"(?i)\b(am|pm|baje)\b", s["phrase"])


def test_slash_date_vs_fraction():
    for pair, sc in (("hi-en", "latin"), ("hi-en", "devanagari"), ("ta-en", "latin"), ("ta-en", "tamil")):
        for k, s in slots("slash_date", pair, sc, 60):
            if k % 2:
                d, m = map(int, s["surface"].split("/"))
                assert s["leaf"] == "DATETIME" and 1 <= d <= 31 and 1 <= m <= 12 and s["phrase"].split()[-1] in C.SLASH_CUES[(pair, C.pick_script(dict(script=sc)))]
            else:
                assert s["leaf"] == "MEASURE" and len(s["phrase"].split()) == 2


def test_other_cells_slots():
    W.select_cells("c3")
    for name in ("short_forms", "date_formats", "money_formats", "phone_id", "run_times", "roman_letters", "fraction_count", "unit_symbols"):
        for pair, sc in (("hi-en", "latin"), ("ta-en", "tamil"), ("hi-en", "devanagari")):
            for k, s in slots(name, pair, sc, 40):
                assert s["surface"] in s["phrase"] and s["leaf"] in ("SHORT", "TITLE", "NAME", "DATETIME", "ID", "MONEY", "CARDINAL", "PHONE", "MEASURE", "LETTERS", "FRACTION"), (name, s)
    assert C._indian(3675834) == "36,75,834" and C._indian(4500) == "4,500" and C._indian(999) == "999"


def test_briefs_find_their_slots_in_a_faithful_reply():
    """a reply that writes every item verbatim plans every slot (find_slot works on the shapes: commas, slashes, brackets)"""
    W.select_cells("c3")
    for b in W.briefs(70):
        for msg in b["slots"]:
            toks = " ".join(["ok"] + [s["phrase"] + " ok" for s in msg]).split()
            taken = []
            for s in msg:
                sp = W.find_slot(toks, s, taken)
                assert sp is not None, (b["cell"], s["phrase"])
                taken.append(sp)


def test_c3b_never_writes_heldout_symbols():
    import json
    from shared.paths import TAGGER
    held = json.load(open(TAGGER / "tests" / "regress" / "heldout_vocab.json", encoding="utf-8"))
    bad = set(held["symbols"]) | set(held["count_nouns"]) | set(held["units"])
    for name in ("fraction_count", "unit_symbols"):
        for pair, sc in (("hi-en", "latin"), ("hi-en", "devanagari"), ("ta-en", "tamil")):
            for _k, s in slots(name, pair, sc, 80):
                assert not any(b in s["phrase"] for b in bad), s["phrase"]


def test_c3_filter_rules():
    from dataset_generation.data.final_v7 import c3_filter as F
    def row(toks, tags, id="v7g:roman_letters:hi-en:00001:1", salvage=None):
        r = dict(id=id, tokens=toks.split(), tags=tags.split())
        if salvage: r["salvage"] = salvage
        return r
    assert F.why_drop(row("Sem VI ki fees", "PLAIN ID PLAIN PLAIN")) == "roman_ID"
    assert F.why_drop(row("Sem VI ki fees", "PLAIN CARDINAL PLAIN PLAIN")) is None
    assert F.why_drop(row("Sem VI ki fees", "PLAIN CARDINAL PLAIN PLAIN", salvage="agreed_off_plan")) == "agreed_off_plan"
    assert F.why_drop(row("run 42:18 mein", "PLAIN DATETIME PLAIN", id="v7g:run_times:hi-en:00002:1")) == "run_DATETIME"
    assert F.why_drop(row("run 42:18 mein", "PLAIN MEASURE PLAIN", id="v7g:run_times:hi-en:00002:1")) is None
    assert F.why_drop(row("start 10:30 baje", "PLAIN DATETIME DATETIME", id="v7g:run_times:hi-en:00002:2")) is None


def test_c4_cells_and_prompt_v7d():
    from dataset_generation.data.final_v7 import label as L, prompt_v7d as D
    W.select_cells("c4")
    assert set(W.table()) == set(C.C4_CELLS)
    for b in W.briefs(40):
        for msg in b["slots"]:
            toks = " ".join(["ok"] + [("(" if "brackets" in s["cue"] else "") + s["phrase"] + " ok" for s in msg]).split(); taken = []
            for s in msg:
                sp = W.find_slot(toks, s, taken); assert sp is not None, s["phrase"]; taken.append(sp)
    try:
        L.use_prompt("v7d"); assert "40 x 30 x 20 cm (6 tokens)" in L.P.SYSTEM and "₹2,499 (₹1,999 + ₹500 delivery)" in L.P.SYSTEM
    finally:
        L.use_prompt("v7a")
