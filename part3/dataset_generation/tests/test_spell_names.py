"""spell_names: parser, validation, CER, merge that never overwrites Wikidata values. Fake responses, no network."""
from __future__ import annotations

import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

from dataset_generation.data.final_v7 import spell_names as S

HI = "कखग"
HI2 = "घङच"
TA = "கஙச"
TA2 = "ஞடட"


class Validate(unittest.TestCase):
    def test_pure_script(self):
        self.assertTrue(S.valid("Foo", HI, "hi")[0])
        self.assertTrue(S.valid("Foo Bar", HI + " " + HI2, "hi")[0])
        self.assertTrue(S.valid("Foo-Bar", HI + "-" + HI2, "hi")[0])
        self.assertEqual(S.valid("Foo", HI + "a", "hi"), (False, "script"))
        self.assertEqual(S.valid("Foo", HI + "1", "hi"), (False, "script"))
        self.assertEqual(S.valid("Foo", TA, "hi"), (False, "script"))
        self.assertEqual(S.valid("Foo", HI, "ta"), (False, "script"))
        self.assertTrue(S.valid("Foo", TA, "ta")[0])
        self.assertEqual(S.valid("Foo", HI + ".", "hi"), (False, "script"))
        self.assertEqual(S.valid("Foo", "", "hi"), (False, "empty"))

    def test_words_and_ratio(self):
        self.assertEqual(S.valid("Foo", HI + " " + HI + " " + HI, "hi"), (False, "words"))
        self.assertEqual(S.valid("Foo Bar Baz Qux", HI, "hi"), (False, "words"))
        self.assertEqual(S.valid("Foo", HI * 10, "hi"), (False, "ratio"))
        self.assertEqual(S.valid("Foobarbazquxquux", HI, "hi"), (False, "ratio"))


class Parse(unittest.TestCase):
    def test_json_and_fences(self):
        self.assertEqual(S.parse_response(json.dumps({"1": HI, "2": HI2}), 2), {1: HI, 2: HI2})
        self.assertEqual(S.parse_response("```json\n" + json.dumps({"1": HI}) + "\n```", 2), {1: HI})
        self.assertEqual(S.parse_response("<think>x</think>" + json.dumps({"1": HI}), 1), {1: HI})

    def test_out_of_range_and_bad(self):
        self.assertEqual(S.parse_response(json.dumps({"1": HI, "9": HI2}), 2), {1: HI})
        self.assertEqual(S.parse_response("no json at all", 2), {})
        self.assertEqual(S.parse_response(json.dumps({"1": 5}), 1), {})

    def test_line_fallback(self):
        self.assertEqual(S.parse_response(f"1. {HI}\n2: \"{HI2}\"", 2), {1: HI, 2: HI2})


class Scoring(unittest.TestCase):
    def test_edit_distance_and_cer(self):
        self.assertEqual(S.edit_distance("abc", "abd"), 1)
        self.assertEqual(S.edit_distance("", "ab"), 2)
        r = S.score([("abcd", "abcd"), ("abcd", "abce"), ("abcd", "")])
        self.assertEqual((r["asked"], r["accepted"]), (3, 2))
        self.assertAlmostEqual(r["exact_accepted"], 0.5)
        self.assertAlmostEqual(r["cer_corpus"], 1 / 8)
        self.assertAlmostEqual(r["reject_rate"], 1 / 3)


def tsv(path, header, rows):
    path.write_text("\t".join(header) + "\n" + "\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")


class Merge(unittest.TestCase):
    def test_fill_never_overwrites_and_heldout(self):
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d) / "in", Path(d) / "out"
            inp.mkdir()
            tsv(inp / "person_x.tsv", S.COLUMNS_V2,
                [["Q1", "Foo", HI, "", "9", "person", "Q668", "label", ""],            # hi is Wikidata, ta empty
                 ["Q2", "Bar", "", "", "8", "person", "", "", ""],
                 ["Q3", "Baz", "", TA, "7", "person", "", "", "alias"],
                 ["Q4", "Qux", HI2, TA2, "6", "person", "", "label", "label"]])
            tsv(inp / "old7.tsv", S.COLUMNS_V2[:7], [["Q5", "Old", HI2, "", "5", "work", "india"]])
            (inp / "provenance.tsv").write_text("qid\tlists\nQ1\tList of A\n")
            files = S.read_folder(inp)
            self.assertEqual(set(files), {"person_x", "old7"})                          # provenance.tsv is not a gazetteer file
            self.assertEqual(files["old7"][0][7], "label")                              # 7-column hi value counts as a Wikidata label
            shots = {"hi": [], "ta": []}
            a = SimpleNamespace(out=str(out), heldout_max=100, limit=0, inp=str(inp), model="m", snap="", batch=25, top=0)
            need, held = S.tasks_for(files, 100, 0, shots)
            self.assertIn(("Bar", "person"), need["hi"])
            self.assertIn(("Foo", "person"), need["hi"])                                 # held-out entries are asked too
            self.assertEqual({h[0] for h in held["hi"]}, {"Q1", "Q4", "Q5"})
            self.assertEqual({h[0] for h in held["ta"]}, {"Q4"})                         # Q3's ta is an alias: not a label, not held out
            (out / "_work").mkdir(parents=True)
            got = {("hi", "Bar", "person"): HI2, ("hi", "Foo", "person"): HI2, ("hi", "Baz", "person"): "latin text",
                   ("ta", "Foo", "person"): TA2, ("ta", "Bar", "person"): TA, ("ta", "Qux", "person"): TA2}
            with open(out / "_work" / "spell.s0of1.jsonl", "w", encoding="utf-8") as f:
                for (s, en, cat), v in got.items():
                    f.write(json.dumps({"s": s, "en": en, "cat": cat, "v": v}) + "\n")
            stats = S.run_merge(a, files, shots)
            res = {r[0]: r for rows in S.read_folder(out).values() for r in rows}
            self.assertEqual(res["Q1"][2], HI)                                          # Wikidata value kept although Gemma answered differently
            self.assertEqual((res["Q1"][3], res["Q1"][8]), (TA2, "gemma"))
            self.assertEqual((res["Q2"][2], res["Q2"][7]), (HI2, "gemma"))
            self.assertEqual((res["Q2"][3], res["Q2"][8]), (TA, "gemma"))
            self.assertEqual((res["Q3"][2], res["Q3"][7]), ("", ""))                    # rejected: stays empty
            self.assertEqual((res["Q3"][3], res["Q3"][8]), (TA, "alias"))
            self.assertEqual(res["Q4"][2:4], [HI2, TA2])
            h = (out / "heldout_hi.tsv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(h[0], "qid\ten\tlabel\tgemma")
            self.assertIn(f"Q1\tFoo\t{HI}\t{HI2}", h)
            self.assertEqual(stats["fill"]["hi"]["filled"], 1)
            self.assertEqual(stats["fill"]["hi"]["rejects"].get("script"), 1)
            S.write_sources(a, files, shots, stats)
            self.assertIn("temperature 0, seed 4", (out / "SOURCES.md").read_text(encoding="utf-8"))

    def test_fewshot_is_wikidata_and_seeded(self):
        files = {"p": [[f"Q{i}", f"Name{i}", "नाम", TA, str(100 - i), "person", "", "label", "label"] for i in range(30)]}
        a = S.fewshot(files, "hi")
        self.assertTrue(a)
        self.assertEqual(a, S.fewshot(files, "hi"))
        self.assertTrue(all(sp == "नाम" for _, sp, _ in a))
        _, held = S.tasks_for(files, 100, 0, {"hi": a, "ta": []})
        self.assertFalse({en for en, _, _ in a} & {h[1] for h in held["hi"]})

    def test_fewshot_skips_a_translated_title(self):
        files = {"w": [["Q1", "One Hundred Years of Solitude", "एकांत के सौ वर्ष", "", "99", "work", "", "label", ""],
                       ["Q2", "The Office", "द ऑफ़िस", "", "1", "work", "", "label", ""]]}
        self.assertEqual([en for en, _, _ in S.fewshot(files, "hi")], ["The Office"])

    def test_sounds_alike(self):
        self.assertTrue(S.sounds_alike("Alfred Hitchcock", "एल्फ़्रेड हिचकॉक"))
        self.assertTrue(S.sounds_alike("Indian Premier League", "இந்தியன் பிரீமியர் லீக்"))
        self.assertTrue(S.sounds_alike("Gandhi", "காந்தி"))                          # க covers g
        self.assertFalse(S.sounds_alike("Wikimedia Foundation", "विकिमीडिया संस्थान"))
        self.assertFalse(S.sounds_alike("Abu Dhabi", "அபுதாபி"))                     # word count

    def test_smoke_limit_keeps_heldout_names(self):
        files = {"p": [[f"Q{i}", f"N{i:03d}", HI if i % 2 else "", "", "1", "person", "", "label" if i % 2 else "", ""]
                       for i in range(200)]}
        need, held = S.tasks_for(files, 100, 20, {"hi": [], "ta": []})
        self.assertEqual(len(held["hi"]), 10)                                          # half of the limit, scored
        self.assertEqual(len(need["hi"]), 20)
        self.assertTrue({(h[1], h[2]) for h in held["hi"]} <= set(need["hi"]))

    def test_top_asks_only_the_most_linked(self):
        files = {"p": [["Q1", "Low", "", "", "1", "person", "", "", ""], ["Q2", "High", "", "", "90", "person", "", "", ""],
                       ["Q3", "Mid", "", TA, "50", "person", "", "", "label"], ["Q4", "Ref", HI, "", "2", "person", "", "label", ""]],
                 "q": [["Q5", "Other", "", "", "", "place", "", "", ""]]}
        need, held = S.tasks_for(files, 100, 0, {"hi": [], "ta": []}, top=2)
        self.assertEqual(need["hi"], [("High", "person"), ("Mid", "person"), ("Other", "place"), ("Ref", "person")])
        self.assertEqual(need["ta"], [("High", "person"), ("Mid", "person"), ("Other", "place")])  # Mid: held out; Low, Ref: past the top 2
        self.assertEqual([h[0] for h in held["hi"]], ["Q4"])                                  # held out although it is not in the top 2
        self.assertEqual(S.tasks_for(files, 100, 0, {"hi": [], "ta": []})[0]["ta"],
                         [("High", "person"), ("Low", "person"), ("Mid", "person"), ("Other", "place"), ("Ref", "person")])

    def test_gen_asks_the_most_important_first(self):
        files = {"person_wd_world": [["Q1", "Wlow", "", "", "1", "person", "", "", ""], ["Q2", "Whigh", "", "", "90", "person", "", "", ""],
                                     ["Q6", "Wref", HI, "", "3", "person", "", "label", ""]],
                 "place_wd_in": [["Q3", "Ilow", "", TA, "0", "place", "india", "", "label"], ["Q4", "Ihigh", "", TA, "5", "place", "india", "", "label"]]}
        _, held = S.tasks_for(files, 100, 0, {"hi": [], "ta": []})
        pri = S.priority(files, held)
        self.assertEqual(pri["hi"][("Wref", "person")], (0, 0.0))                     # held out in hi: asked first
        self.assertEqual(pri["ta"][("Wref", "person")], (2, 1 / 3))
        self.assertEqual(pri["hi"][("Ihigh", "place")], (1, 0.0))
        asked = []

        def fake(url, body, timeout):
            names = [line.split(". ", 1)[1].split(" [")[0] for line in body["messages"][-1]["content"].splitlines() if ". " in line]
            asked.append((body["messages"][0]["content"], names))
            return {"content": "{}"}, {}
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(S, "post_chat", fake):
            a = SimpleNamespace(out=d, heldout_max=100, limit=0, top=0, shard="0/1", batch=1, workers=1, model="m", url="u")
            S.run_gen(a, files, {"hi": [], "ta": []})
        hi = [n[0] for sysmsg, n in asked if "Devanagari" in sysmsg]
        self.assertEqual(hi, ["Wref", "Ihigh", "Ilow", "Whigh", "Wlow"])
        self.assertEqual([n[0] for _, n in asked][:2], ["Wref", "Ihigh"])               # hi and ta interleave by priority
        self.assertEqual([n[0] for sysmsg, n in asked if "Tamil" in sysmsg], ["Ihigh", "Ilow", "Whigh", "Wref", "Wlow"])

    def test_messages(self):
        m = S.build_messages("hi", [("Foo", "person"), ("Bar", "place")], [("Baz", HI, "brand")])
        self.assertIn("1. Foo [person]", m[1]["content"])
        self.assertIn("Devanagari", m[0]["content"])


class Reference(unittest.TestCase):
    def test_wiki_title_is_a_reference_alias_is_not(self):
        files = {"place_wd_in": [["Q7", "Agra", "आगरा", TA, "9", "place", "india", "wiki", "alias"]]}
        _, held = S.tasks_for(files, 100, 0, {"hi": [], "ta": []})
        self.assertEqual([h[0] for h in held["hi"]], ["Q7"])                          # a Wikipedia article title scores Gemma (dumps folders have no labels)
        self.assertEqual(held["ta"], [])
        self.assertEqual(S.fewshot(files, "hi", k=2)[0][:2], ("Agra", "आगरा"))


if __name__ == "__main__":
    unittest.main()
