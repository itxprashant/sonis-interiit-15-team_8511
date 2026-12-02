"""C2 mix: prompt v7c, new swap families, relabel_fix, category name swaps, C2 cells, plan checks. No network; the renderer gate is
switched off except in one test that needs starlark."""
import json

import pytest

from dataset_generation.data.final_v7 import cells as C
from dataset_generation.data.final_v7 import label as L
from dataset_generation.data.final_v7 import name_swaps as ns
from dataset_generation.data.final_v7 import prompt_v7b as V7B
from dataset_generation.data.final_v7 import prompt_v7c as V7C
from dataset_generation.data.final_v7 import reconcile as R
from dataset_generation.data.final_v7 import relabel_fix as RF
from dataset_generation.data.final_v7 import swaps as S
from dataset_generation.data.final_v7 import write as W
from dataset_generation.data.final_v7.gazetteer import COLUMNS
from shared import tags_v7 as T
from shared.rng import rng_for


@pytest.fixture(autouse=True)
def _reset():
    yield
    W.ACTIVE[:] = []
    W.C2[0] = False
    S._HELD["symbols"] = []
    S._HELD["words"] = None


def mk(tokens, spans, langs=None, pair="hi-en", id="r1", subs=None):
    tags = ["PLAIN"] * len(tokens)
    sp = []
    for i, j, leaf in spans:
        sp.append({"i": i, "j": j, "leaf": leaf, "s": (subs or {}).get(leaf, f"{leaf}.default")})
        for k in range(i, j): tags[k] = leaf
    return {"id": id, "pair": pair, "tokens": tokens, "langs": langs or ["hi"] * len(tokens), "spans": sp, "tags": tags, "source": "gemma", "file": "f", "split": "train"}


# ---------------------------------------------------------------------------------------------------------------- prompt v7c
def test_v7c_edits_apply_once_and_register():
    assert V7C.VERSION == "v7c" and len(V7C.EDITS) >= 5
    for old, new in V7C.EDITS:
        assert V7B.SYSTEM.count(old) == 1 and old != new
    s = V7C.SYSTEM
    for need in ("Crocin 500 mg", "NEVER MONEY or MEASURE", "⅜", "m²", "≥ 18", "≥18", "romanised Hindi or Tamil word is PLAIN", "Tab tak", "Pro+"):
        assert need in s, need
    assert V7C.EXAMPLES == V7B.EXAMPLES and V7C.parse is V7B.parse
    try:
        L.use_prompt("v7c")
        assert L.P is V7C and L.PROMPT_SHA == L.prompt_sha(V7C) and L.PROMPT_SHA != L.prompt_sha(V7B)
    finally:
        L.use_prompt("v7a")
    msgs = V7C.build_messages({"pair": "hi-en", "tokens": ["Tab", "tak", "ruko"]})
    assert msgs[0]["content"] == V7C.SYSTEM


# ---------------------------------------------------------------------------------------------------------------- swaps
HELD = {"words": set()}


def run_family(rows, fam, tmp_path, symbols=None, heldout=None, per=500):
    stats = S.run(rows, tmp_path, per_family=per, heldout=heldout, gate=False, families=[fam], symbols=symbols, log=lambda *_: None)
    return [json.loads(l) for l in open(tmp_path / f"{fam}.jsonl", encoding="utf-8")], stats


def test_unicode_fraction_covers_all_fractions_and_skips_heldout_symbols(tmp_path):
    rows = [mk(f"aadha {i}/5 hissa hai".split(), [(1, 2, "FRACTION")], id=f"r{i}") for i in range(1, 5)]
    rows = [dict(rows[i % 4], id=f"r{i}") for i in range(400)]
    out, _ = run_family(rows, "unicode_fraction", tmp_path, symbols=["⅖", "⅗", "⅘", "⅚"], per=400)
    text = " ".join(" ".join(r["tokens"]) for r in out)
    for ch in "½⅓⅔¼¾⅕⅙⅛⅜⅝⅞": assert ch in text, ch
    for ch in "⅖⅗⅘⅚": assert ch not in text
    assert "⁄" in text and any(len(r["tokens"]) == 5 for r in out)               # fraction slash and spaced mixed (2 tokens) occur
    for r in out:
        assert S.consistent(r) and r["id"].startswith("swap:unicode_fraction:") and r["source"] == "swap"
    # deterministic
    out2, _ = run_family(rows, "unicode_fraction", tmp_path / "b", symbols=["⅖", "⅗", "⅘", "⅚"], per=400)
    assert [r["tokens"] for r in out] == [r["tokens"] for r in out2]


def test_unicode_fraction_measure_keeps_unit_and_suffix(tmp_path):
    r = mk(["1/2", "kg", "chahiye"], [(0, 2, "MEASURE")])
    new, span = S.a_unicode_fraction(r, 0, "measure", rng_for("t"))
    assert new["tokens"][-2:] == ["kg", "chahiye"] and new["tags"][span[0]] == "MEASURE" and S.consistent(new)
    r = mk(["1/2-ல", "தான்"], [(0, 1, "FRACTION")])
    new, _ = S.a_unicode_fraction(r, 0, "fraction", rng_for("t2"))
    assert any(t.endswith("-ல") for t in new["tokens"])


def test_superscript_unit():
    r = mk(["flat", "1200", "sq", "ft", "hai"], [(1, 4, "MEASURE")])
    (k, _), = S.c_superscript(r)
    new, span = S.a_superscript(r, k, None, rng_for("t"))
    j = " ".join(new["tokens"][span[0]:span[1]])
    assert "ft²" in j and "sq" not in j and S.consistent(new) and new["tokens"][-1] == "hai"
    r = mk(["plot", "25", "m2", "ka"], [(1, 3, "MEASURE")])
    assert S.c_superscript(r)
    new, span = S.a_superscript(r, 0, None, rng_for("t"))
    assert "m²" in " ".join(new["tokens"])
    S._HELD["symbols"] = ["m²"]
    with pytest.raises(ValueError): S.a_superscript(r, 0, None, rng_for("t"))
    assert not S.c_superscript(mk(["5", "kg"], [(0, 2, "MEASURE")]))


def test_unit_variety_draws_in_script_and_excludes_heldout(tmp_path):
    table_w, table_n = S.unit_table(None)["latin"]
    assert len(table_w) > 40 and table_n and all(len(w) <= 2 for _k, ws in table_w for w in ws)
    held = {"tbsp", "dozen"}
    hw, _ = S.unit_table(held)["latin"]
    assert not any("tbsp" in w for _k, ws in hw for w in ws)
    rows = [mk(["aap", "1/2", "cup", "chini", "daalein"], [(1, 3, "MEASURE")], id=f"a{i}") for i in range(300)]
    rows += [mk(["आधा", "1/2", "कप", "चीनी"], [(1, 3, "MEASURE")], id=f"b{i}") for i in range(300)]
    out, _ = run_family(rows, "unit_variety", tmp_path, heldout=held, per=600)
    units_lat = {r["tokens"][-3] if len(r["tokens"]) == 6 else r["tokens"][2] for r in out if r["id"].startswith("swap:unit_variety:a")}
    assert len(units_lat) > 10
    dev = [r for r in out if ":b" in r["id"]]
    assert dev and all(S.consistent(r) for r in out)
    from dataset_generation.data.final_v7.gazetteer import script_of
    for r in dev:
        sp = r["spans"][0]
        unit_tokens = [t for t in r["tokens"][sp["i"]:sp["j"]] if any(ch.isalpha() for ch in t)]
        assert unit_tokens and all(script_of(t) == "devanagari" for t in unit_tokens), r["tokens"]


def test_mixed_contrast_keeps_pieces_separate(tmp_path):
    rows = [mk(["share", "3/4", "ko", "dena"], [(1, 2, "FRACTION")], id=f"r{i}") for i in range(200)]
    out, _ = run_family(rows, "mixed_contrast", tmp_path, per=200)
    kinds = set()
    for r in out:
        assert S.consistent(r)
        leaves = [s["leaf"] for s in r["spans"]]
        kinds.add(tuple(leaves))
        for s in r["spans"]:
            if s["leaf"] == "FRACTION": assert "/" in r["tokens"][s["i"]]
    assert ("CARDINAL", "FRACTION") in kinds and ("DATETIME",) in kinds and ("SCORE",) in kinds
    sc = [s for r in out for s in r["spans"] if s["leaf"] == "SCORE"]
    assert sc and all(s["s"] == "SCORE.out_of" for s in sc)
    # a noun after the fraction: only the list / and variants (never a date or a score by cue)
    r = mk(["share", "3/4", "hissa", "dena"], [(1, 2, "FRACTION")])
    (k, nd), = S.c_mixed_contrast(r)
    assert nd[2] is False
    assert all(len(S.a_mixed_contrast(r, k, nd, rng_for("x", str(i)))[0]["spans"]) == 2 for i in range(30))


def test_new_families_cap_and_gate_error_free(tmp_path):
    rows = [mk(["1/2", "kg", "chahiye"], [(0, 2, "MEASURE")], id=f"r{i}") for i in range(50)]
    stats = S.run(rows, tmp_path, families=["unicode_fraction"], caps={"unicode_fraction": 7}, gate=False, log=lambda *_: None)
    assert stats["unicode_fraction"][0]["written"] == 7


def test_unicode_fraction_renderer_gate(tmp_path):
    pytest.importorskip("starlark")
    rows = [mk(["aadha", "1/4", "hissa", "hai"], [(1, 2, "FRACTION")], id=f"r{i}") for i in range(60)]
    S.run(rows, tmp_path, families=["unicode_fraction"], caps={"unicode_fraction": 40}, gate=True, log=lambda *_: None)
    with open(tmp_path / "unicode_fraction.jsonl", encoding="utf-8") as _fh2:
        out = [json.loads(l) for l in _fh2]
    assert len(out) > 20


# ---------------------------------------------------------------------------------------------------------------- relabel_fix
def test_relabel_fix_rules():
    r = mk(["Tab", "tak", "ruko", "aap"], [(0, 1, "SHORT")], langs=["en", "hi", "hi", "hi"])
    new, _done = RF.fix_row(r)
    assert new["tags"][0] == "PLAIN" and new["langs"][0] == "hi" and new["spans"] == [] and new["relabel_fix"] == ["tab_to_plain_hi"]
    assert r["tags"][0] == "SHORT"                                                 # input untouched
    for toks, span in [(["Tab.", "500", "mg", "khao"], (0, 1)), (["1/2", "tab", "ke", "baad"], (1, 2))]:
        r = mk(toks, [(span[0], span[1], "SHORT")], langs=["en"] * len(toks))
        assert RF.fix_row(r)[0] is r
    r = mk(["tab", "tak", "ruko"], [], langs=["en", "hi", "hi"])
    new, _ = RF.fix_row(r)
    assert new["langs"][0] == "hi"
    r = mk(["tab", "tak", "ruko"], [], langs=["en", "hi", "hi"], pair="ta-en")
    assert RF.fix_row(r)[0] is r                                                   # ta-en: left alone
    # aap: the party AAP stays LETTERS, a Title-case Aap goes
    r = mk(["Vote", "for", "AAP", "ke", "liye"], [(2, 3, "LETTERS")], langs=["en"] * 5)
    assert RF.fix_row(r)[0] is r
    r = mk(["Aap", "kaise", "hain"], [(0, 1, "LETTERS")], langs=["en", "hi", "hi"])
    assert RF.fix_row(r)[0]["tags"][0] == "PLAIN"
    # maa: one-token NAME goes, MAA airport and the multi-token name stay
    r = mk(["Love", "you", "Maa"], [(2, 3, "NAME")], langs=["en", "en", "hi"])
    assert RF.fix_row(r)[0]["tags"][2] == "PLAIN"
    r = mk(["hamari", "MAA", "branch"], [(1, 2, "LETTERS")], langs=["hi", "en", "en"])
    assert RF.fix_row(r)[0] is r
    r = mk(["Maa", "Sarasvati", "ki", "jay"], [(0, 2, "NAME")])
    assert RF.fix_row(r)[0] is r
    # abhi: lower-case goes, titled person stays, sentence-initial with a Hindi verb goes
    r = mk(["abhi", "aaiye"], [(0, 1, "NAME")])
    assert RF.fix_row(r)[0]["tags"][0] == "PLAIN"
    r = mk(["Mr.", "Abhi", "ji", "aaye"], [(1, 2, "NAME")])
    assert RF.fix_row(r)[0] is r
    r = mk(["Abhi", "kro", "na"], [(0, 1, "NAME")])
    assert RF.fix_row(r)[0]["tags"][0] == "PLAIN"
    # a multi-token span keeps its other tokens
    r = mk(["Maa", "abhi", "Rao"], [(0, 3, "NAME")])
    assert RF.fix_row(r)[0] is r


def test_relabel_fix_run_and_valid_rows(tmp_path):
    rows = [mk(["Tab", "tak", "ruko"], [(0, 1, "SHORT")], langs=["en", "hi", "hi"], id="a"), mk(["sab", "theek", "hai"], [], id="b")]
    inp = tmp_path / "in.jsonl"
    inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    cnt, ex, n, changed = RF.run(inp, tmp_path / "out.jsonl", tmp_path / "stats.md")
    assert n == 2 and changed == 1 and cnt["tab_to_plain_hi"] == 1 and "tab_to_plain_hi" in ex
    with open(tmp_path / "out.jsonl", encoding="utf-8") as _fh1:
        out = [json.loads(l) for l in _fh1]
    T.check_row(out[0])
    assert "language consistency" in (tmp_path / "stats.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- category name swaps
def write_gaz(d):
    def put(name, rows, cat, country):
        (d / f"{name}.tsv").write_text("\n".join(["\t".join(COLUMNS)] + ["\t".join([f"Q{i}", en, hi, ta, "50", cat, country]) for i, (en, hi, ta) in enumerate(rows)]) + "\n", encoding="utf-8")
    put("person_china", [("Zhang Wei", "झांग वेई", "")], "person", "china")
    put("place_in_cities", [("Madurai", "मदुरै", "மதுரை"), ("Pune", "पुणे", "புனே"), ("Salem", "सेलम", "சேலம்")], "place", "india")
    put("place_world_cities", [("Lisbon", "लिस्बन", ""), ("Oslo", "ओस्लो", "")], "place", "world")
    put("org_global", [("Toyota", "टोयोटा", ""), ("Nintendo", "निनटेंडो", "")], "brand", "world")


NAME = lambda i, j: {"i": i, "j": j, "leaf": "NAME", "s": "NAME.default"}


def test_category_swaps_only_on_merged_rows_and_same_category(tmp_path):
    write_gaz(tmp_path)
    pool = ns.person_pool(tmp_path, set())
    cats = ns.Categories(tmp_path, set())
    assert cats.lookup("Madurai") == ("place", "place_in_cities") and cats.lookup("madurai") and cats.lookup("Nobody") is None
    assert cats.lookup("Zhang Wei") is None
    def row(tokens, spans, merged):
        r = {"id": "r1", "tokens": tokens, "tags": ["PLAIN"] * len(tokens), "spans": spans, "langs": ["hi"] * len(tokens), "pair": "hi-en", "source": "gemma_v5_synth"}
        for s in spans:
            for x in range(s["i"], s["j"]): r["tags"][x] = "NAME"
        if merged: r["name_merge"] = {"added": 1, "disputed": 0}
        return r
    r = row(["Madurai", "mein", "Toyota", "dekho"], [NAME(0, 1), NAME(2, 3)], True)
    seen_cat, seen_lang = set(), set()
    for k in range(40):
        new, infos = ns.swap_row(r, pool, k, cats)
        assert new is not None and len(new["tokens"]) == 4
        assert new["tokens"][0] in {"Pune", "Salem", "Lisbon", "Oslo"} and new["tokens"][2] in {"Nintendo"}
        ns.validate(new)
        seen_cat |= {x["category"] for x in infos}
        seen_lang.add(new["langs"][0])
    assert seen_cat == {"place", "brand"} and seen_lang == {"hi", "en"}                # Indian place hi, world place en
    # not merged: category spans are not touched (they are stored persons); unknown name in a merged row: skipped
    assert ns.swap_row(row(["Madurai", "x"], [NAME(0, 1)], False), pool, 0, cats)[1][0]["category"] == "person"
    assert ns.swap_row(row(["Zork", "x"], [NAME(0, 1)], True), pool, 0, cats)[0] is None
    # devanagari place -> devanagari place of the same category, lang hi
    new, infos = ns.swap_row(row(["मदुरै", "में"], [NAME(0, 1)], True), pool, 0, cats)
    assert ns.script_of(new["tokens"][0]) == "devanagari" and new["langs"][0] == "hi" and infos[0]["category"] == "place"
    # a place that is also a person name is never swapped by category
    (tmp_path / "person_india.tsv").write_text("\t".join(COLUMNS) + "\nQ1\tPune\tपुणे\t\t50\tperson\tindia\n", encoding="utf-8")
    assert ns.Categories(tmp_path, set()).lookup("Pune") is None


def test_category_run_end_to_end(tmp_path):
    write_gaz(tmp_path)
    rows = [{"id": "m1", "tokens": ["Madurai", "mein"], "tags": ["NAME", "PLAIN"], "langs": ["hi", "hi"], "pair": "hi-en", "spans": [NAME(0, 1)], "source": "gemma", "name_merge": {"added": 1, "disputed": 0}}]
    inp = tmp_path / "in.jsonl"
    inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    ns.run(inp, tmp_path, tmp_path / "out", 10, 3, None, categories=True, categories_only=True)
    with open(tmp_path / "out" / "name_swaps.jsonl", encoding="utf-8") as _fh:
        out = [json.loads(l) for l in _fh]
    assert out and all(o["id"].startswith("nswap:m1:") and o["swap"]["orig"] == "m1" for o in out)
    assert "Swaps by category" in (tmp_path / "out" / "stats.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- C2 cells
NEW_C2 = ["products_models", "unicode_math", "homographs", "bhojpuri", "proper_nouns"]


def test_c2_table_sizes_and_selection():
    assert list(C.C2_CELLS) == NEW_C2
    assert {k: v[0] for k, v in C.C2_CELLS.items()} == {"products_models": 4000, "unicode_math": 3000, "homographs": 4000, "bhojpuri": 10000, "proper_nouns": 4000}
    W.select_cells("c2")
    assert W.ACTIVE == NEW_C2 and W.C2[0] and set(W.allocate(2500)) == set(NEW_C2)
    W.select_cells("c2:homographs,bhojpuri")
    assert W.ACTIVE == ["homographs", "bhojpuri"] and set(W.table()) == {"homographs", "bhojpuri"}
    W.select_cells("new")
    assert not W.C2[0] and W.table()["bhojpuri"][0] == 3000                           # the endterm table is untouched
    with pytest.raises(SystemExit): W.select_cells("c2:nope")


def test_c2_briefs_deterministic_and_own_namespace():
    W.select_cells("c2")
    a = W.briefs(120)
    assert a == W.briefs(120) and {b["cell"] for b in a} == set(NEW_C2)
    W.select_cells("new")
    b = W.briefs(120)
    assert [x["brief_id"] for x in b] != [x["brief_id"] for x in a]
    W.select_cells("c2")
    for br in a:
        assert len(br["slots"]) == W.K
        for m in br["slots"]:
            for s in m:
                assert s["phrase"] and s["leaf"] and s["cue"] and s["surface"] in s["phrase"].split() or s["surface"] in s["phrase"]
                assert not C.has_heldout(s["phrase"]), s["phrase"]


def test_c2_cells_never_use_heldout_vocabulary_or_symbols():
    W.select_cells("c2")
    held = C.load_heldout()
    syms = C.load_heldout_symbols()
    assert syms and "⅖" in syms or not syms                                           # the file may predate the key; then there is nothing to check
    for br in W.briefs(1500):
        for m in br["slots"]:
            for s in m:
                assert not any(C.norm(w) in held for w in s["phrase"].split()), s["phrase"]
                assert not any(x in s["phrase"] for x in syms), s["phrase"]


def test_products_models_shapes():
    W.select_cells("c2:products_models")
    seen = {"med_syn": 0, "cardinal": 0, "id": 0, "money": 0, "measure": 0}
    for br in W.briefs(300):
        for m in br["slots"]:
            for s in m:
                if s.get("synthetic"): seen["med_syn"] += 1
                if s["leaf"] == "CARDINAL": seen["cardinal"] += 1
                if s["leaf"] == "ID": seen["id"] += 1; assert any(ch.isalpha() for ch in s["surface"]) and any(ch.isdigit() for ch in s["surface"])
                if s["leaf"] == "MONEY": seen["money"] += 1; assert "₹" in s["surface"]
                if s["leaf"] == "MEASURE": seen["measure"] += 1; assert s["surface"].endswith(" mg")
                if s["leaf"] == "NAME": assert s["lang"] == "en" and s["exact"]
                if s["leaf"] == "CARDINAL": assert s["surface"].isdigit() and s["exact"]
    assert all(v > 0 for v in seen.values()), seen


def test_unicode_math_shapes():
    W.select_cells("c2:unicode_math")
    kinds = set()
    for br in W.briefs(400):
        for m in br["slots"]:
            for s in m:
                p = s["phrase"]
                if p.startswith(("≥ ", "≤ ", "≠ ", "≈ ", "± ")): assert p.split(" ", 1)[1].startswith(s["surface"]) and s["surface"] != p; kinds.add("spaced")
                elif p[:1] in "≥≤≠≈±": assert s["surface"] == p; kinds.add("glued")
                if "⁄" in p: kinds.add("slash")
                if any(x in p for x in ("ft²", "m²", "cm²", "yd²")): kinds.add("sup")
                if "°" in p: kinds.add("deg")
                if "×" in p or "÷" in p: kinds.add("op")
    assert kinds >= {"spaced", "glued", "slash", "sup", "deg", "op"}, kinds


def test_homographs_senses_and_plain_slots():
    W.select_cells("c2:homographs")
    langs = {"hi-en": set(), "ta-en": set()}
    for br in W.briefs(200):
        assert br["script"] in ("latin", "tanglish")
        for k, m in enumerate(br["slots"], 1):
            (s,) = m
            assert s["leaf"] == "PLAIN" and s["exact"] and s["surface"] in s["phrase"].split() and s["lang"] in ("native", "en")
            langs[br["pair"]].add(s["lang"])
        phrases = [m[0]["phrase"] for m in br["slots"]]
        assert len(set(phrases)) >= 3
    assert langs["hi-en"] == langs["ta-en"] == {"native", "en"}


def test_bhojpuri_c2_uses_table_words_and_no_heldout():
    W.select_cells("c2:bhojpuri")
    table = set(C.bho_words())
    held = C.load_heldout()
    hits = 0
    for br in W.briefs(60):
        cue = br["slots"][0][0]["cue"]
        words = cue.split("Bhojpuri words: ")[1].split(", ")
        assert len(words) == 11
        assert not any(C.norm(w) in held for w in words)
        hits += sum(w in table for w in words)
    assert hits > 60


# ---------------------------------------------------------------------------------------------------------------- plan checks
def test_plan_check_plain_exact_and_lang():
    chosen = {(3, 5, "MEASURE", "hi")}
    assert R.plan_check([{"i": 0, "j": 1, "leaf": "PLAIN", "lang": "hi"}], chosen) is None
    assert R.plan_check([{"i": 3, "j": 4, "leaf": "PLAIN"}], chosen) == "plan_disagree"
    vers = {"gemma": {"langs": ["hi", "en"]}, "qwen": {"langs": ["hi", "hi"]}}
    assert R.plan_check([{"i": 0, "j": 1, "leaf": "PLAIN", "lang": "hi"}], chosen, vers) is None
    assert R.plan_check([{"i": 1, "j": 2, "leaf": "PLAIN", "lang": "hi"}], chosen, vers) == "plan_lang"
    assert R.plan_check([{"i": 3, "j": 5, "leaf": "MEASURE", "exact": True}], chosen) is None
    assert R.plan_check([{"i": 3, "j": 4, "leaf": "MEASURE", "exact": True}], chosen) == "plan_span"
    assert R.plan_check([{"i": 3, "j": 4, "leaf": "MEASURE"}], chosen) is None


def test_plan_row_carries_exact_and_synthetic():
    r = {"id": "x", "pair": "hi-en", "text": "aaj Dexmide 5 lijiye", "slots": [
        C.S("Dexmide 5", "NAME", None, "c", "Dexmide", "en", exact=True, synthetic=True), C.S("Dexmide 5", "CARDINAL", None, "c", "5", exact=True)],
        "brief_id": "b1", "cell": "products_models", "domain": "pharmacy", "script": "latin"}
    row, why = W.plan_row(r)
    assert why == "ok" and row["synthetic_names"] is True and [p.get("exact") for p in row["plan"]] == [True, True]
    assert [(p["i"], p["j"]) for p in row["plan"]] == [(1, 2), (2, 3)] and row["plan"][0]["lang"] == "en"
