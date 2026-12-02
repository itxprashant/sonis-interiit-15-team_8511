"""wiki_lists: title selection, type filter, categorisation, hi/ta precedence, dedupe, the 9-column writer. Fake data, no network."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dataset_generation.data.final_v7 import wiki_lists as W

HI = "कखग"          # three Devanagari letters (fake)
HI2 = "घङ"
TA = "கங"
TA2 = "சஞ"
CLASSES = {"Chuman": {"Q5"}, "Ccity": {"Q486972"}, "Ccomp": {"Q4830453"}, "Cgov": {"Q327333", "Q43229"}, "Cfilm": {"Q386724"},
           "Cwar": set(), "Cfict": {"Q5", "Q95074"}, "Capp": {"Q7397"}}


class TitleRules(unittest.TestCase):
    def test_relevant_lists(self):
        for t in ("List of Indian film actors", "List of airports in India", "List of banks in Germany", "List of Bollywood films of 2019",
                  "List of video games", "List of largest companies by revenue"):
            self.assertIsNotNone(W.classify_title(t), t)

    def test_excluded_lists(self):
        for t in ("List of minor planets: 1001-2000", "List of Friends episodes", "List of battles of World War II",
                  "List of chemical elements", "List of Pokemon characters", "List of 2019 earthquakes", "List of birds of India",
                  "List of people who disappeared mysteriously", "List of lists of lists"):
            self.assertIsNone(W.classify_title(t), t)

    def test_tier_and_india(self):
        self.assertEqual(W.classify_title("List of Indian actors")["tier"], 1)
        self.assertEqual(W.classify_title("List of banks in France")["tier"], 2)
        self.assertEqual(W.classify_title("List of villages in Poland")["tier"], 3)
        self.assertEqual(W.classify_title("List of Indian actors")["india"], 1)

    def test_year_only_allowed_for_works(self):
        self.assertIsNotNone(W.classify_title("List of American films of 1999"))
        self.assertIsNone(W.classify_title("List of companies founded in 1999"))

    def test_select_writes_lists_tsv(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "all_lists.txt").write_text("List of Indian cricketers\nList of rivers\nList of nothing\nList of chemical elements\n")
            chosen = W.select_lists(out)
            self.assertEqual([c["title"] for c in chosen], ["List of Indian cricketers", "List of rivers"])
            back = W.read_lists(out)
            self.assertEqual(back[0]["rule"].split(":")[0], "person")


class Types(unittest.TestCase):
    def test_type_priority_and_drop(self):
        self.assertEqual(W.entity_type(["Chuman"], CLASSES), ("person", False))
        self.assertEqual(W.entity_type(["Ccity"], CLASSES), ("place", False))
        self.assertEqual(W.entity_type(["Cgov"], CLASSES), ("org", True))
        self.assertEqual(W.entity_type(["Capp"], CLASSES)[0], "brand")
        self.assertEqual(W.entity_type(["Cfilm"], CLASSES)[0], "work")
        self.assertEqual(W.entity_type(["Cwar"], CLASSES)[0], None)
        self.assertEqual(W.entity_type(["Cfict"], CLASSES)[0], None)          # fictional character is dropped even though human-ish
        self.assertEqual(W.entity_type([], CLASSES)[0], None)

    def test_label_filter(self):
        self.assertTrue(W.keep_en("Foo Bar"))
        self.assertFalse(W.keep_en("12345"))
        self.assertFalse(W.keep_en("Foo (disambiguation)"))
        self.assertFalse(W.keep_en("a b c d e f g"))
        self.assertFalse(W.keep_en("Q123"))


class Spellings(unittest.TestCase):
    def test_precedence(self):
        e = {"label_hi": HI, "alias_hi": [HI2], "wiki_hi": [HI2 + " (x)"], "label_mr": HI2}
        self.assertEqual(W.pick_spelling(e, "hi", "Foo"), (HI, "label"))
        self.assertEqual(W.pick_spelling({"alias_hi": [HI2], "wiki_hi": [HI]}, "hi", "Foo"), (HI2, "alias"))
        self.assertEqual(W.pick_spelling({"wiki_hi": [HI + " (film)"], "label_mr": HI2}, "hi", "Foo"), (HI, "wiki"))
        self.assertEqual(W.pick_spelling({"label_mr": HI2, "label_ne": HI}, "hi", "Foo"), (HI2, "mr"))
        self.assertEqual(W.pick_spelling({"label_ne": HI}, "hi", "Foo"), (HI, "ne"))

    def test_tamil_has_no_mr_ne_and_scripts_checked(self):
        self.assertEqual(W.pick_spelling({"label_mr": HI, "label_ne": HI}, "ta", "Foo"), ("", ""))
        self.assertEqual(W.pick_spelling({"label_ta": HI}, "ta", "Foo"), ("", ""))             # wrong script
        self.assertEqual(W.pick_spelling({"label_ta": TA + " (x)"}, "ta", "Foo"), ("", ""))     # bracketed
        self.assertEqual(W.pick_spelling({"alias_ta": [TA2]}, "ta", "Foo"), (TA2, "alias"))


def ent(en, p31, **kw):
    return {"label_en": en, "sl": kw.pop("sl", "10"), "p31": p31, **kw}


class Build(unittest.TestCase):
    def setUp(self):
        self.lists = [{"title": "List of A", "rule": "person:x", "tier": 1, "india": 1}, {"title": "List of B", "rule": "org:x", "tier": 2, "india": 0},
                      {"title": "List of C", "rule": "place:x", "tier": 2, "india": 0}]
        self.ents = {f"Q{i}": ent(f"Person {i}", ["Chuman"], c27=["Q668"], sl=str(100 - i), label_hi=HI, label_ta=TA) for i in range(1, 7)}
        self.ents["Q50"] = ent("Some City", ["Ccity"], c17=["Q668"], sl="500")           # place cited by a person list: noise
        self.ents["Q60"] = ent("Foreign Person", ["Chuman"], c27=["Q30"], sl="90")
        self.ents["Q70"] = ent("Some Company", ["Ccomp"], c17=["Q668"], sl="40")
        self.ents["Q71"] = ent("World Agency", ["Cgov"], c17=["Q30"], sl="30")
        self.ents["Q72"] = ent("World Firm", ["Ccomp"], c17=["Q30"], sl="35")
        for i in (73, 74, 75):
            self.ents[f"Q{i}"] = ent(f"Other Firm {i}", ["Ccomp"], c17=["Q30"], sl="20")
        for i in range(51, 56):
            self.ents[f"Q{i}"] = ent(f"Town {i}", ["Ccity"], c17=["Q668"], sl="5")
        self.ents["Q80"] = ent("A War", ["Cwar"])
        self.ents["Q81"] = ent("Bad (label)", ["Chuman"])
        self.links = {"List of A": ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q50", "Q60", "Q80", "Q81", "Q1"],
                      "List of B": ["Q70", "Q71", "Q72", "Q73", "Q74", "Q75", "Q50"],
                      "List of C": ["Q50", "Q51", "Q52", "Q53", "Q54", "Q55"]}

    def test_files_dedupe_and_noise(self):
        files, prov = W.build_rows(self.lists, self.links, self.ents, CLASSES)
        self.assertEqual(set(files), {"person_wl_in", "person_wl_world", "org_in_wl", "org_global_wl_gov", "org_global_wl", "place_wl_in"})
        allq = [r[0] for rows in files.values() for r in rows]
        self.assertEqual(len(allq), len(set(allq)))
        self.assertNotIn("Q80", allq)
        self.assertNotIn("Q81", allq)
        self.assertIn("Q50", [r[0] for r in files["place_wl_in"]])
        self.assertEqual(prov["Q50"], ["List of A", "List of B", "List of C"])
        self.assertEqual(files["place_wl_in"][0][0], "Q50")
        self.assertEqual([r[0] for r in files["person_wl_world"]], ["Q60"])
        self.assertEqual([r[0] for r in files["org_global_wl_gov"]], ["Q71"])
        self.assertEqual([r[0] for r in files["org_in_wl"]], ["Q70"])

    def test_sorted_by_sitelinks_and_nine_columns(self):
        files, _ = W.build_rows(self.lists, self.links, self.ents, CLASSES)
        rows = files["person_wl_in"]
        self.assertEqual([r[0] for r in rows], [f"Q{i}" for i in range(1, 7)])
        self.assertTrue(all(len(r) == 9 for r in rows))
        self.assertEqual(rows[0][7:], ["label", "label"])
        self.assertEqual(rows[0][6], "Q668")

    def test_noise_dropped_when_type_differs_from_every_citing_list(self):
        links = {"List of A": ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q50"]}
        files, _ = W.build_rows(self.lists, links, self.ents, CLASSES)
        self.assertNotIn("Q50", [r[0] for rows in files.values() for r in rows])

    def test_writer_roundtrip(self):
        files, _ = W.build_rows(self.lists, self.links, self.ents, CLASSES)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.tsv"
            W.write_tsv(p, files["person_wl_in"])
            lines = p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0].split("\t"), W.COLUMNS_V2)
            self.assertTrue(all(len(line.split("\t")) == 9 for line in lines[1:]))

    def test_class_with_no_root_means_no_type(self):
        files, _ = W.build_rows(self.lists, self.links, {"Q1": ent("Person 1", ["Cunknown"])}, CLASSES)
        self.assertEqual(files, {})


class Routing(unittest.TestCase):
    def test_indian_brand_goes_to_the_brand_file(self):
        self.assertEqual(W.file_for("brand", True, False), "org_global_wl_in_brands")
        self.assertEqual(W.file_for("brand", False, False), "org_global_wl")
        self.assertEqual(W.file_for("org", True, False), "org_in_wl")
        self.assertEqual(W.file_for("org", False, True), "org_global_wl_gov")
        self.assertTrue(W.file_for("brand", True, False).startswith("org_global"))      # the prefix of the `brand` group

    def test_brand_class_beats_company_class(self):
        classes = {"Cboth": {"Q431289", "Q4830453"}}
        self.assertEqual(W.entity_type(["Cboth"], classes)[0], "brand")

    def test_priority_topics_are_tier_zero(self):
        self.assertEqual(W.classify_title("List of neighbourhoods in Chennai")["tier"], 0)
        self.assertEqual(W.classify_title("List of malls in India")["tier"], 0)
        self.assertEqual(W.classify_title("List of Tamil films of 1999")["tier"], 0)
        self.assertEqual(W.classify_title("List of newspapers in France")["tier"], 2)

    def test_native_selection_keeps_every_list_page(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "all_lists_ta.txt").write_text(f"x {W.NATIVE_MARK['ta']}\ny {W.NATIVE_MARK['ta']}\n")
            chosen = W.select_native(out, "ta")
            self.assertEqual(len(chosen), 2)
            self.assertEqual(W.read_lists(out, "ta")[0]["rule"], "ta:list")

    def test_keep_head_keeps_the_cached_prefix_in_place(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "all_lists.txt").write_text("List of Indian cricketers\nList of rivers\nList of Indian malls\n")
            W.select_lists(out)
            first = [c["title"] for c in W.read_lists(out)]
            W.select_lists(out, keep_head=1)
            again = [c["title"] for c in W.read_lists(out)]
            self.assertEqual(again[0], first[0])
            self.assertEqual(sorted(again), sorted(first))


class Sparql(unittest.TestCase):
    def test_query_text_is_read_only_and_batched(self):
        for q in (W.q_entities_a(["Q1", "Q2"]), W.q_entities_b(["Q1", "Q2"])):
            self.assertIn("VALUES ?item { wd:Q1 wd:Q2 }", q)
            self.assertNotIn("INSERT", q)


if __name__ == "__main__":
    unittest.main()
