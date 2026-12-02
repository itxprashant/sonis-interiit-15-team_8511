"""gazetteer v2: spelling fallback + src columns, 7- and 9-column loaders, pooled uniform sampling. Fake data, no network."""
import os
from collections import Counter

from dataset_generation.data.final_v7 import gazetteer as G
from shared.rng import rng_for


def b(**kw):
    return {k: {"value": v} for k, v in kw.items()}


Q = "http://www.wikidata.org/entity/"


def test_pick_spelling_order_and_script():
    c = {"label": [], "alias": ["Latin only", "(नासा)"], "wiki": ["नासा (संस्था)"], "mr": ["मराठी"]}
    assert G.pick_spelling(c, "hi", "NASA") == ("नासा", "wiki")                  # alias unusable (Latin / bracketed); title loses its disambiguator
    assert G.pick_spelling({"alias": ["ஜான்", "ஜான் ஸ்மித்"], "wiki": ["x"]}, "ta", "John Smith") == ("ஜான் ஸ்மித்", "alias")   # word count nearest en
    assert G.pick_spelling({"mr": ["मराठी"], "ne": ["नेपाली"]}, "hi", "X") == ("मराठी", "mr")
    assert G.pick_spelling({"mr": ["abc"], "ne": []}, "hi", "X") == ("", "")
    assert G.pick_spelling({"mr": ["मराठी"]}, "ta", "X") == ("", "")             # mr / ne are Devanagari-only: never used for ta


def test_rows_from_and_fill_spellings():
    bind = [b(item=Q + "Q1", en="Alpha Beta", hi="अल्फा बीटा", ta="Alpha", sl="50"),
            b(item=Q + "Q2", en="Gamma Delta", sl="40")]
    rows = G.rows_from(bind, {"category": "person", "country": "x"})
    assert rows[0][7:] == ["label", ""] and rows[0][3] == ""                      # a Latin "ta label" is not a Tamil spelling
    enr = [b(item=Q + "Q1", kind="alias_ta", val="ஆல்பா பீட்டா"),
           b(item=Q + "Q2", kind="wiki_hi", val="गामा डेल्टा (गायक)"),
           b(item=Q + "Q2", kind="ne_hi", val="गामा नेपाली"),
           b(item=Q + "Q2", kind="alias_ta", val="காமா")]
    G.fill_spellings(rows, enr)
    assert rows[0][2:4] == ["अल्फा बीटा", "ஆல்பா பீட்டா"] and rows[0][7:] == ["label", "alias"]
    assert rows[1][2:4] == ["गामा डेल्टा", "காமா"] and rows[1][7:] == ["wiki", "alias"]


def test_q_enrich_is_a_read_only_select():
    q = G.q_enrich(["Q1", "Q2"])
    assert q.count("SELECT") == 1 and "VALUES ?item { wd:Q1 wd:Q2 }" in q and "hi.wikipedia.org" in q and "ta.wikipedia.org" in q


def test_load_file_reads_old_new_and_extra_columns(tmp_path):
    (tmp_path / "a.tsv").write_text("\t".join(G.COLUMNS) + "\nQ1\tA\tअ\tஅ\t5\tperson\tx\n", encoding="utf-8")
    (tmp_path / "b.tsv").write_text("\t".join(G.COLUMNS_V2) + "\nQ1\tA\tअ\tஅ\t5\tperson\tx\talias\t\n", encoding="utf-8")
    (tmp_path / "c.tsv").write_text("\t".join(G.COLUMNS_V2 + ["more"]) + "\nQ1\tA\tअ\tஅ\t5\tperson\tx\tgemma\twiki\tzzz\n", encoding="utf-8")
    old, new, extra = (G.load_file(tmp_path / f"{n}.tsv")[0] for n in "abc")
    assert old["hi_src"] == "" and old["ta_src"] == "" and old["country"] == "x"
    assert new["hi_src"] == "alias" and new["ta_src"] == ""
    assert extra["hi_src"] == "gemma" and extra["ta_src"] == "wiki" and "more" not in extra     # src is a free string


def write(d, stem, n, cat="place"):
    lines = ["\t".join(G.COLUMNS_V2)] + [f"{stem}{i}\t{stem}_en{i}\t{stem}_hi{i}\t\t{100 - i}\t{cat}\tx\tlabel\t" for i in range(n)]
    (d / f"{stem}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_slot_values_every_entry_equally_likely(tmp_path):
    write(tmp_path, "place_in_states", 5)
    write(tmp_path, "place_in_cities", 95)
    rng = rng_for("pool")
    draws = Counter(G.slot_values("place", "latin", rng, tmp_path, top=None).rsplit("_en", 1)[0] for _ in range(4000))
    assert 0.02 < draws["place_in_states"] / 4000 < 0.09                          # about 5 of 100 entries, not half of the draws


def test_slot_values_v1_folder_keeps_file_first_draw(tmp_path):
    for stem, n in (("place_in_states", 5), ("place_in_cities", 95)):
        lines = ["\t".join(G.COLUMNS)] + [f"{stem}{i}\t{stem}_en{i}\t\t\t{100 - i}\tplace\tx" for i in range(n)]
        (tmp_path / f"{stem}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rng = rng_for("v1")
    draws = Counter(G.slot_values("place", "latin", rng, tmp_path, top=None).rsplit("_en", 1)[0] for _ in range(4000))
    assert 0.4 < draws["place_in_states"] / 4000 < 0.6                            # a file first: the short file gets half the draws


def test_slot_values_rereads_a_changed_file(tmp_path):
    write(tmp_path, "place_in_cities", 1)
    assert G.slot_values("place", "latin", rng_for("c"), tmp_path) == "place_in_cities_en0"
    p = tmp_path / "place_in_cities.tsv"
    p.write_text(p.read_text(encoding="utf-8").replace("_en0", "_new0"), encoding="utf-8")
    os.utime(p, ns=(p.stat().st_atime_ns, p.stat().st_mtime_ns + 10**9))
    assert G.slot_values("place", "latin", rng_for("c"), tmp_path) == "place_in_cities_new0"


def test_slot_values_top_per_file_and_none(tmp_path):
    write(tmp_path, "place_in_cities", 50)
    rng = rng_for("top")
    assert {G.slot_values("place", "latin", rng, tmp_path, top=3) for _ in range(200)} == {f"place_in_cities_en{i}" for i in range(3)}
    assert len({G.slot_values("place", "latin", rng, tmp_path, top=None) for _ in range(800)}) > 40


def test_slot_values_deterministic_and_group_files(tmp_path):
    for stem in ("org_in_gov", "org_world_gov", "org_intl", "org_global"):
        write(tmp_path, stem, 4, "org")
    a = [G.slot_values("org", "devanagari", rng_for("d"), tmp_path) for _ in range(5)]
    assert a == [G.slot_values("org", "devanagari", rng_for("d"), tmp_path) for _ in range(5)]
    seen = {G.slot_values("org", "latin", rng_for("s", str(i)), tmp_path).rsplit("_en", 1)[0] for i in range(80)}
    assert {"org_in_gov", "org_world_gov", "org_intl"} <= seen and "org_global" not in seen     # org draws world gov + intl, never the brand file
    assert G.slot_values("org", "tamil", rng_for("t"), tmp_path).rsplit("_en", 1)[-1] in "0123"  # no ta label anywhere: the en label
    assert G.slot_values("brand", "latin", rng_for("b"), tmp_path).startswith("org_global")
