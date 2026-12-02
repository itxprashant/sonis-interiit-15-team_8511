"""wiki_dumps: INSERT parser (escapes, both dump layouts), column check, redirects, the linktarget join, classification, India, labels,
the pagelinks filter and the writer. Fake dump files, no network."""
from __future__ import annotations

import gzip
import shutil
import tempfile
import unittest
from pathlib import Path

from dataset_generation.data.final_v7 import wiki_dumps as D

HI = "कखग"
TA = "கங"


def write_dump(out: Path, wiki: str, table: str, header: str, body: str) -> Path:
    p = D.dump_path(wiki, table, out)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wb") as f:
        f.write(f"-- fake\nDROP TABLE IF EXISTS `{table}`;\nCREATE TABLE `{table}` (\n{header}) ENGINE=InnoDB;\n{body}".encode("utf-8"))
    return p


PAGE_HEAD = ("  `page_id` int(8) unsigned NOT NULL,\n  `page_namespace` int(11) NOT NULL,\n  `page_title` varbinary(255) NOT NULL,\n"
             "  `page_is_redirect` tinyint(1) unsigned NOT NULL,\n  `page_is_new` tinyint(1),\n  PRIMARY KEY (`page_id`)\n")
PAGE_ROWS = ("INSERT INTO `page` VALUES\n"
             "(1,0,'Alpha_Town',0,0,0.1,'2024','2024',1,10,'wikitext',NULL),\n"
             "(2,0,'Old_Alpha',1,0,0.1,'2024','2024',1,10,'wikitext',NULL),\n"
             "(3,1,'Talk:Alpha_Town',0,0,0.1,'2024','2024',1,10,'wikitext',NULL),\n"
             "(4,0,'It\\'s_a_\\\\Name',0,0,0.1,'2024','2024',1,10,'wikitext',NULL),\n"
             "(5,0,'List_of_things',0,0,0.1,'2024','2024',1,10,'wikitext',NULL),\n"
             "(6,0,'Redirect_hop',1,0,0.1,'2024','2024',1,10,'wikitext',NULL);\n")


class Parser(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_unescape(self):
        self.assertEqual(D.unescape(rb"It\'s a \\ \"x\" \n"), "It's a \\ \"x\" \n")
        self.assertEqual(D.unescape("பெயர்".encode()), "பெயர்")

    def test_page_namespace_zero_and_escapes_one_row_per_line(self):
        write_dump(self.tmp, "en", "page", PAGE_HEAD, PAGE_ROWS)
        self.assertEqual(D.parse_page("en", self.tmp), 5)
        lines = (self.tmp / "parsed/en_page.tsv").read_text(encoding="utf-8").splitlines()
        self.assertIn("1\t0\tAlpha_Town", lines)
        self.assertIn("2\t1\tOld_Alpha", lines)
        self.assertIn("4\t0\tIt's_a_\\Name", lines)
        self.assertFalse(any(l.startswith("3\t") for l in lines))        # namespace 1 is dropped

    def test_old_single_line_layout(self):
        body = "INSERT INTO `page` VALUES (1,0,'A_b',0,0,0.1,'x','x',1,1,'wikitext',NULL),(2,0,'It\\'s',1,0,0.1,'x','x',1,1,'wikitext',NULL);\n"
        write_dump(self.tmp, "en", "page", PAGE_HEAD, body)
        self.assertEqual(D.parse_page("en", self.tmp), 2)

    def test_column_order_is_checked(self):
        bad = PAGE_HEAD.replace("page_id", "page_x")
        p = write_dump(self.tmp, "en", "page", bad, PAGE_ROWS)
        with self.assertRaises(RuntimeError):
            D.check_columns(p, "page")
        good = write_dump(self.tmp, "ta", "page", PAGE_HEAD, PAGE_ROWS)
        self.assertEqual(D.check_columns(good, "page")[:4], D.EXPECTED_COLUMNS["page"])

    def test_pagelinks_header_is_the_current_one(self):
        head = "  `pl_from` int(8) unsigned NOT NULL,\n  `pl_from_namespace` int(11) NOT NULL,\n  `pl_target_id` bigint(20) unsigned NOT NULL,\n  PRIMARY KEY (`pl_from`,`pl_target_id`)\n"
        p = write_dump(self.tmp, "en", "pagelinks", head, "INSERT INTO `pagelinks` VALUES\n(1,0,10),\n(2,0,11);\n")
        self.assertEqual(D.check_columns(p, "pagelinks"), ["pl_from", "pl_from_namespace", "pl_target_id"])
        old = head.replace("pl_target_id", "pl_title")
        p2 = write_dump(self.tmp, "ta", "pagelinks", old, "INSERT INTO `pagelinks` VALUES (1,0,'x');\n")
        with self.assertRaises(RuntimeError):
            D.check_columns(p2, "pagelinks")

    def test_props_and_langlinks_aggregate_per_page(self):
        write_dump(self.tmp, "en", "page_props", "  `pp_page` int,\n  `pp_propname` varbinary(60),\n  `pp_value` blob,\n  `pp_sortkey` float,\n  PRIMARY KEY (`pp_page`)\n",
                   "INSERT INTO `page_props` VALUES\n(1,'wikibase-shortdesc','Village in Alpha\\'s district, India',NULL),\n(1,'wikibase_item','Q42',NULL),\n"
                   "(2,'disambiguation','',NULL),\n(2,'wikibase_item','Q43',NULL),\n(3,'page_image','x.jpg',NULL);\n")
        self.assertEqual(D.parse_props("en", self.tmp), 2)
        rows = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in (self.tmp / "parsed/en_props.tsv").read_text(encoding="utf-8").splitlines()}
        self.assertEqual(rows["1"], ["1", "Q42", "Village in Alpha's district, India", "0"])
        self.assertEqual(rows["2"][3], "1")
        write_dump(self.tmp, "en", "langlinks", "  `ll_from` int,\n  `ll_lang` varbinary(35),\n  `ll_title` varbinary(255),\n  PRIMARY KEY (`ll_from`,`ll_lang`)\n",
                   f"INSERT INTO `langlinks` VALUES\n(1,'de','Alpha'),\n(1,'hi','{HI}'),\n(1,'ta','{TA}'),\n(1,'zh-yue','x\\'y'),\n(9,'fr','B');\n")
        D.parse_langlinks("en", self.tmp)
        got = {l.split("\t")[0]: l.rstrip("\n").split("\t") for l in (self.tmp / "parsed/en_langlinks.tsv").read_text(encoding="utf-8").splitlines()}
        self.assertEqual(got["1"], ["1", "4", HI, TA])
        self.assertEqual(got["9"][1], "1")

    def test_redirect_resolution_and_linktarget_join(self):
        write_dump(self.tmp, "en", "page", PAGE_HEAD, PAGE_ROWS)
        D.parse_page("en", self.tmp)
        write_dump(self.tmp, "en", "redirect", "  `rd_from` int,\n  `rd_namespace` int,\n  `rd_title` varbinary(255),\n  `rd_interwiki` varbinary(32),\n  `rd_fragment` varbinary(255),\n  PRIMARY KEY (`rd_from`)\n",
                   "INSERT INTO `redirect` VALUES\n(2,0,'Redirect_hop',NULL,NULL),\n(6,0,'Alpha_Town','',NULL),\n(7,0,'Elsewhere','wikt',NULL);\n")
        D.parse_redirect("en", self.tmp)
        got = D.resolve_titles("en", {"Old_Alpha", "Alpha_Town", "Missing"}, self.tmp)
        self.assertEqual(got["Old_Alpha"], (1, "Alpha_Town"))               # two hops
        self.assertEqual(got["Alpha_Town"], (1, "Alpha_Town"))
        self.assertNotIn("Missing", got)
        write_dump(self.tmp, "en", "linktarget", "  `lt_id` bigint,\n  `lt_namespace` int,\n  `lt_title` varbinary(255),\n  PRIMARY KEY (`lt_id`)\n",
                   "INSERT INTO `linktarget` VALUES\n(10,0,'Alpha_Town'),\n(11,0,'It\\'s_a_\\\\Name'),\n(12,14,'Cat'),\n(13,0,'Other');\n")
        self.assertEqual(D.linktarget_titles("en", {10, 11, 12}, self.tmp), {10: "Alpha_Town", 11: "It's_a_\\Name"})

    def test_pagelinks_filter(self):
        if not shutil.which("gcc"):
            self.skipTest("no gcc")
        head = "  `pl_from` int,\n  `pl_from_namespace` int,\n  `pl_target_id` bigint,\n  PRIMARY KEY (`pl_from`)\n"
        write_dump(self.tmp, "en", "pagelinks", head, "INSERT INTO `pagelinks` VALUES\n(1,0,10),\n(2,0,11),\n(1,0,12),(3,0,13),(1,1,14);\n")
        pairs = D.pagelinks_pairs("en", {1, 3}, self.tmp)
        self.assertEqual(sorted(pairs.read_text().split("\n")[:-1]), ["1\t10", "1\t12", "1\t14", "3\t13"])


D.set_foreign(["France", "French", "Fiji", "Chad", "Georgia", "Pakistani", "Sri Lanka"])


class Rules(unittest.TestCase):
    def test_classify_desc(self):
        cases = {"Indian actress": ("person", ""), "Indian cricketer (born 1975)": ("person", ""), "Politician (1920-1990)": ("person", ""),
                 "(born 1975)": ("person", ""), "American singer-songwriter": ("person", ""), "Village in Tamil Nadu, India": ("place", ""),
                 "Metro station in Delhi": ("place", ""), "Capital of France": ("place", ""), "River in India": ("place", ""),
                 "Indian multinational conglomerate": ("org", "company"), "Public university in Chennai": ("org", "body"),
                 "Political party in India": ("org", "body"), "Indian cricket team": ("org", "body"), "Private bank headquartered in Mumbai": ("org", "company"),
                 "2019 Indian film": ("work", ""), "American television series": ("work", ""), "Indian motorcycle brand": ("product", "brand"),
                 "Mobile app": ("product", "product"), "Anti-inflammatory drug": ("product", "product"), "Indian smartphone": ("product", "product")}
        for desc, want in cases.items():
            self.assertEqual(D.classify_desc(desc), want, desc)
        for desc in ("", "Species of beetle", "Minister of Home Affairs", "Concept in physics"):
            self.assertIsNone(D.classify_desc(desc), desc)
        self.assertEqual(D.classify_desc("President of India (2002-2007)"), ("person", ""))
        self.assertIsNone(D.classify_desc("Group of seven Hindu temples in Uttarakhand, India"))      # plural: a class
        self.assertEqual(D.classify_desc("Chain of supermarkets in Chennai"), None)
        self.assertEqual(D.classify_desc("Supermarket chain in Chennai"), ("org", "company"))
        self.assertIsNone(D.classify_desc("Roadside restaurants in the Indian subcontinent"))
        self.assertIsNone(D.classify_desc("Type of cuisine"))
        self.assertIsNone(D.classify_desc("Compulsory enrollment into national or military service"))
        self.assertEqual(D.classify_desc("Extinct Karluk Turkic language"), None)
        self.assertEqual(D.TOPIC_TITLE.search("Geography of South Dakota") is not None, True)
        self.assertEqual(D.TOPIC_TITLE.search("Sports Authority of India") is None, True)

    def test_india(self):
        self.assertTrue(D.india_of("Village in Karnataka", []))
        self.assertTrue(D.india_of("Indian-American actor", [False]))
        self.assertTrue(D.india_of("Film director in Chennai", [False]))
        self.assertFalse(D.india_of("Pakistani film", [True]))              # a foreign cue beats list membership
        self.assertFalse(D.india_of("French actress", [True], True))
        self.assertFalse(D.india_of("Plateau located in the northeast of Chad", [True]))
        self.assertFalse(D.india_of("Island in the Indian Ocean", [False]))
        self.assertTrue(D.india_of("Singer", [True, True]))                 # no cue: every enwiki list that links it is an India list
        self.assertFalse(D.india_of("Singer", [True, False]))               # ... and one world list makes it world
        self.assertFalse(D.india_of("Singer", [], True))                    # a description and only ta / hi lists: no evidence
        self.assertTrue(D.india_of("", [], True))                           # no description: a ta / hi list is enough
        self.assertFalse(D.india_of("", [True, False]))
        self.assertFalse(D.india_of("", [True], False, "Fiji_national_cricket_team"))
        self.assertFalse(D.india_of("Forest in Indiana, U.S.", [True]))
        self.assertTrue(D.INDIA_LIST.search("List of Hindi films of 1949") is not None)
        self.assertTrue(D.INDIA_LIST.search("List of Indiana state forests") is None)
        self.assertTrue(D.INDIA_LIST.search("List of islands in the Indian Ocean") is None)

    def test_derive_demonyms_and_service_and_group(self):
        descs = ["Pakistani singer"] * 30 + ["Musical artist"] * 40 + ["Indian actor"] * 50 + ["Swedish footballer"] * 26
        lists = ["List of Pakistani singers"] * 3 + ["List of Musical artists"] * 5 + ["List of Indian actors"] * 9 + ["List of Swedish footballers"] * 4
        self.assertEqual(D.derive_demonyms(descs, lists), {"Pakistani", "Swedish"})
        self.assertEqual(D.classify_desc("Indian police service"), ("org", "body"))
        self.assertEqual(D.classify_desc("Indian food delivery service"), ("product", "product"))
        self.assertIsNone(D.classify_desc("Ethnic group"))
        self.assertEqual(D.classify_desc("Indian musical group"), ("org", "body"))
        self.assertTrue(D.INDIA_LIST.search("List of people from Jammu & Kashmir"))
        self.assertIsNone(D.classify_desc("Alcoholic beverage of Naga origin"))
        self.assertEqual(D.classify_desc("Indian motorcycle brand"), ("product", "brand"))
        self.assertEqual(D.classify_desc("Firefighting service in India"), ("org", "body"))
        self.assertFalse(D.india_of("West Indian cricketer", [bool(D.INDIA_LIST.search("List of West India Test cricketers"))]))
        self.assertIsNone(D.INDIA_LIST.search("List of Cleveland Indians players"))

    def test_proper_name(self):
        en_words = {"conscription", "dhaba"}
        for ok in ("Alpha Town", "iPhone", "Bank of India", "Jean de la Fontaine", "1. Liga Classic", "Mel-Man"):
            self.assertTrue(D.proper_name(ok, en_words), ok)
        for bad in ("Green building council", "Jacobsen v. Katzer", "Conscription", "Roadside restaurant"):
            self.assertFalse(D.proper_name(bad, en_words), bad)

    def test_clean_en(self):
        self.assertEqual(D.clean_en("Alpha_Town_(film)"), "Alpha Town")
        self.assertEqual(D.clean_en("A_B"), "A B")
        for bad in ("1984", "2019_in_film", "List_of_towns", "One_two_three_four_five_six_seven", "(film)", "२०१९"):
            self.assertEqual(D.clean_en(bad), "", bad)

    def test_native_label(self):
        self.assertEqual(D.native_label(f"{HI}_(फिल्म)", "hi"), HI)
        self.assertEqual(D.native_label("Latin", "hi"), "")
        self.assertEqual(D.native_label(TA, "hi"), "")
        self.assertEqual(D.native_label(TA, "ta"), TA)


class EndToEnd(unittest.TestCase):
    """edges -> classify -> writer on a tiny parsed folder"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        pd = D.pdir(self.tmp)
        (pd / "en_page.tsv").write_text("\n".join(f"{i}\t0\t{t}" for i, t in
                                                  [(1, "Alpha_Town"), (2, "Beta_Corp"), (3, "Gamma_Singh"), (4, "Delta_(disambiguation)"), (5, "Untyped_One"),
                                                   (6, "Navbox_Thing"), (7, "Eps_Film"), (8, "Lonely_Thing")]) + "\n", encoding="utf-8")
        (pd / "en_props.tsv").write_text("\n".join(["1\tQ1\tVillage in Tamil Nadu, India\t0", "2\tQ2\tAmerican multinational company\t0",
                                                    "3\tQ3\tIndian actor (born 1975)\t0", "4\tQ4\tx\t1", "5\tQ5\t\t0", "8\tQ8\t\t0", "6\tQ6\tConcept in physics\t0",
                                                    "7\tQ7\t2019 Indian film\t0"]) + "\n", encoding="utf-8")
        (pd / "en_langlinks.tsv").write_text(f"1\t9\t{HI}\t{TA}\n2\t30\t\t\n3\t5\t{HI}\t\n5\t3\t{HI}\t\n7\t2\t\t\n", encoding="utf-8")
        e = ["1\ten\tList of villages in India\tplace:villages\t1\t1\t", "2\ten\tList of companies\torg:companies\t2\t0\t",
             "3\ten\tList of actors\tperson:actors\t1\t1\t", "4\ten\tList of x\tplace:x\t1\t0\t",
             "5\ten\tList of a\torg:a\t1\t0\t", "5\ten\tList of b\torg:b\t2\t0\t", "8\ten\tList of a\torg:a\t1\t0\t", "8\ten\tList of b\torg:b\t2\t0\t",          # no description, two lists of one group: kept
             "6\ten\tList of x\tplace:x\t1\t0\t", "6\ten\tList of towns\tplace:towns\t1\t0\t",   # a physics concept linked from place lists: dropped
             "2\ten\tList of films\twork:films\t1\t0\t",                                       # a company linked from a film list: its class is fine for org list only
             f"7\thi\tसूची\thi:list\t0\t0\t{HI}"]
        (pd / "edges_en.tsv").write_text("\n".join(x for x in e if "\ten\t" in x) + "\n", encoding="utf-8")
        (pd / "edges_hi.tsv").write_text("\n".join(x for x in e if "\thi\t" in x) + "\n", encoding="utf-8")

    def test_classify_and_write(self):
        rows, stats = D.classify(self.tmp, lists_dir=self.tmp)
        by = {r["qid"]: (stem, r) for stem, rs in rows.items() for r in rs}
        self.assertEqual(by["Q1"][0], "place_wd_in")
        self.assertEqual((by["Q1"][1]["hi"], by["Q1"][1]["ta"], by["Q1"][1]["sitelinks"], by["Q1"][1]["hi_src"]), (HI, TA, 10, "wiki"))
        self.assertEqual(by["Q2"][0], "org_global_wd")
        self.assertEqual(by["Q2"][1]["category"], "brand")
        self.assertEqual(by["Q3"][0], "person_wd_in")
        self.assertEqual(by["Q5"][0], "org_global_wd")                                   # untyped but two org lists agree: kept (world company)
        self.assertEqual(by["Q5"][1]["country"], "world")
        self.assertNotIn("Q8", by)                                                         # no description and no hi / ta title
        self.assertEqual(stats["drop_no_desc_no_native_title"], 1)
        self.assertNotIn("Q4", by)                                                         # disambiguation
        self.assertNotIn("Q6", by)                                                         # navbox-style link: class does not match the lists
        self.assertEqual(by["Q7"][0], "work_wd_in")
        self.assertEqual(by["Q7"][1]["hi"], HI)                                            # from a hi list, no en langlink for hi
        self.assertEqual(stats["kept_no_desc_two_lists"], 1)
        self.assertEqual(stats["drop_disambiguation"], 1)

    def test_writer_format_dedupe_and_order(self):
        rows, _ = D.classify(self.tmp, lists_dir=self.tmp)
        rows["person_wd_world"] = [dict(rows["person_wd_in"][0], qid="Q99", en="Zed Name", sitelinks=50, country="world", lists=["L"])]
        dest = self.tmp / "g"
        counts = D.write_gazetteer(rows, dest)
        self.assertEqual(counts["person_wd_world"], 1)
        head = (dest / "person_wd_world.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(head[0].split("\t"), D.COLUMNS_V2)
        self.assertEqual(len(head[1].split("\t")), 9)
        self.assertEqual((dest / "provenance.tsv").read_text(encoding="utf-8").splitlines()[0], "qid\tlists")
        self.assertTrue(D.FILES[("org", "body", False)][0] == "org_world_wd")
        from dataset_generation.data.final_v7 import gazetteer as gz        # the prefixes are the ones the groups draw
        stems = {v[0] for v in D.FILES.values()}
        for stem in stems:
            if stem.startswith("org_global"):
                self.assertTrue(stem.startswith(gz.GROUPS["brand"]))
            if stem.startswith("org_in_"):
                self.assertTrue(stem.startswith(gz.GROUPS["org"]))
        self.assertEqual({v[1] for v in D.FILES.values()}, {"person", "place", "org", "brand", "work"})


if __name__ == "__main__":
    unittest.main()
