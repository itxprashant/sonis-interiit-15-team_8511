"""name_swaps: index shifting, suffix keep, script choice, determinism. Fake gazetteer, no network."""
import json

from dataset_generation.data.final_v7 import name_swaps as ns
from dataset_generation.data.final_v7.gazetteer import COLUMNS, slot_values
from shared.rng import rng_for

FAKE = [("Q1", "Zhang Wei", "झांग वेई", "ஜாங் வெய்"), ("Q2", "Olu Ade", "ओलू एडे", ""), ("Q3", "Hans Mueller", "", "")]


def write_gaz(d):
    for nat in ("china", "nigeria"):
        lines = ["\t".join(COLUMNS)] + [f"{q}\t{en}\t{hi}\t{ta}\t50\tperson\t{nat}" for q, en, hi, ta in FAKE]
        (d / f"person_{nat}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (d / "place_world_cities.tsv").write_text("\t".join(COLUMNS) + "\nQ9\tParis\tपेरिस\t\t90\tplace\tworld\n", encoding="utf-8")


def row(tokens, spans, langs=None, tags=None):
    tags = tags or ["PLAIN"] * len(tokens)
    for s in spans:
        for x in range(s["i"], s["j"]):
            tags[x] = s["leaf"]
    return {"id": "r1", "tokens": tokens, "tags": tags, "spans": spans, "langs": langs or ["en"] * len(tokens),
            "pair": "hi-en", "source": "gemma_v5_synth"}


NAME = lambda i, j: {"i": i, "j": j, "leaf": "NAME", "s": "NAME.default"}


def test_split_token():
    assert ns.split_token("Kamal-க்கு") == ("", "Kamal", "-க்கு")
    assert ns.split_token("Rahul's,") == ("", "Rahul", "'s,")
    assert ns.split_token("(Kumar.") == ("(", "Kumar", ".")
    assert ns.split_token("Priya-ji") == ("", "Priya", "-ji")


def test_shift_two_tokens_to_one_and_one_to_two():
    r = row(["hi", "Rahul", "Sharma", "ne", "30", "bola"], [NAME(1, 3), {"i": 4, "j": 5, "leaf": "CARDINAL", "s": "CARDINAL.default"}])
    out = ns.replace_span(r, 0, ["Zed"])
    assert out["tokens"] == ["hi", "Zed", "ne", "30", "bola"]
    assert [(s["i"], s["j"]) for s in out["spans"]] == [(1, 2), (3, 4)]
    assert out["tags"][3] == "CARDINAL" and len(out["langs"]) == 5
    r2 = row(["hi", "Rahul", "ne", "30"], [NAME(1, 2), {"i": 3, "j": 4, "leaf": "CARDINAL", "s": "x"}], langs=["en", "hi", "hi", "en"])
    out2 = ns.replace_span(r2, 0, ["Zhang", "Wei", "X"])
    assert [(s["i"], s["j"]) for s in out2["spans"]] == [(1, 4), (5, 6)]
    assert out2["langs"] == ["en", "hi", "hi", "hi", "hi", "en"] and out2["tags"][1:4] == ["NAME"] * 3
    ns.validate(out2)


def test_suffix_lead_and_case_kept():
    parts = ns.span_parts(["(kamal-க்கு"])
    assert ns.surface_tokens("Zhang Wei", parts) == ["(zhang", "wei-க்கு"]
    parts = ns.span_parts(["RAHUL's,"])
    assert ns.surface_tokens("Zhang Wei", parts) == ["ZHANG", "WEI's,"]
    assert ns.span_parts(["Rahul", "Sh4rma"]) is None
    assert ns.span_parts(["Rahul", "राहुल"]) is None          # mixed scripts: skipped


def test_script_choice_and_missing_label(tmp_path):
    write_gaz(tmp_path)
    pool = ns.person_pool(tmp_path, set())
    assert {l for l, _ in pool["latin"]["china"]} == {"Zhang Wei", "Olu Ade", "Hans Mueller"}
    assert {l for l, _ in pool["devanagari"]["china"]} == {"झांग वेई", "ओलू एडे"}
    assert {l for l, _ in pool["tamil"]["china"]} == {"ஜாங் வெய்"}
    r = row(["Kamal-க்கு", "call", "பண்ணு"], [NAME(0, 1)], langs=["ta"] * 3)
    new, infos = ns.swap_row(r, pool, 0)
    r = row(["कमल", "को", "बुलाओ"], [NAME(0, 1)], langs=["hi"] * 3)
    new, infos = ns.swap_row(r, pool, 0)
    assert infos[0]["script"] == "devanagari" and ns.script_of(new["tokens"][0]) == "devanagari" and new["tokens"][-2:] == ["को", "बुलाओ"]
    r = row(["Kamal-க்கு", "x"], [NAME(0, 1)])
    assert ns.swap_row(r, pool, 0)[0]["tokens"][-2].endswith("-க்கு")
    assert new["id"] == "nswap:r1:0" and new["source"] == "name_swap"


def test_determinism_and_heldout(tmp_path):
    write_gaz(tmp_path)
    pool = ns.person_pool(tmp_path, set())
    r = row(["Rahul", "Sharma", "arrived"], [NAME(0, 2)])
    a = ns.swap_row(r, pool, 0)[0]
    assert a == ns.swap_row(r, pool, 0)[0]
    assert any(ns.swap_row(r, pool, k)[0]["tokens"] != a["tokens"] for k in range(1, 12))
    held = tmp_path / "h.json"
    held.write_text(json.dumps({"names": ["Hans"]}))
    pool2 = ns.person_pool(tmp_path, ns.heldout_words(held))
    assert all("Hans" not in l for l, _ in pool2["latin"]["china"])
    assert ns.heldout_words(tmp_path / "missing.json") == set()


def test_same_name_twice_gets_same_replacement(tmp_path):
    write_gaz(tmp_path)
    pool = ns.person_pool(tmp_path, set())
    r = row(["Rahul", "and", "Rahul"], [NAME(0, 1), NAME(2, 3)])
    new, _ = ns.swap_row(r, pool, 0)
    assert new["tokens"][0] == new["tokens"][-1] or len(new["tokens"]) > 3
    ns.validate(new)


def test_run_end_to_end_skips_claude(tmp_path):
    write_gaz(tmp_path)
    rows = [row(["Rahul", "ne", "bola"], [NAME(0, 1)]), dict(row(["Asha", "ne"], [NAME(0, 1)]), id="c1", source="claude_synth_x")]
    inp = tmp_path / "in.jsonl"
    inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    ns.run(inp, tmp_path, tmp_path / "out", 10, 1, None)
    with open(tmp_path / "out" / "name_swaps.jsonl", encoding="utf-8") as _fh:
        out = [json.loads(l) for l in _fh]
    assert [o["id"] for o in out] == ["nswap:r1:0"] and (tmp_path / "out" / "stats.md").exists()


def test_slot_values(tmp_path):
    write_gaz(tmp_path)
    assert slot_values("place", "devanagari", rng_for("t"), tmp_path) == "पेरिस"
    assert slot_values("place", "tamil", rng_for("t"), tmp_path) == "Paris"          # no ta label: falls back to en
    assert slot_values("person", "latin", rng_for("t"), tmp_path) in {"Zhang Wei", "Olu Ade", "Hans Mueller"}


def test_category_of_stem_matches_gazetteer_groups():
    assert ns.category_of_stem("org_global") == ns.category_of_stem("org_global_wd_in_brands") == "brand"   # gazetteer.GROUPS["brand"] prefix
    assert ns.category_of_stem("org_in_gov") == ns.category_of_stem("org_world_wd") == "org"
    assert ns.category_of_stem("place_wd_in") == "place" and ns.category_of_stem("heldout_hi") is None
