from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from shared.semiotic import TAGGER_CLASSES, TAGGER_LANGS
from tagger.data.token_gold_425.from_bench import (
    BENCH_BASES,
    DIRECT,
    SOURCE,
    SPLITS,
    audit_source,
    map_num,
    map_upi,
    remap_file,
    remap_labels,
)


class MappingTableTests(unittest.TestCase):
    def test_direct_and_splits_partition_bases(self):
        self.assertEqual(set(DIRECT) | SPLITS, BENCH_BASES)
        self.assertFalse(set(DIRECT) & SPLITS)
        self.assertTrue(set(DIRECT.values()) <= set(TAGGER_CLASSES))

    def test_one_to_one(self):
        toks = ["Meera", "Mr.", "₹500", "4:30", "Nov", "20%"]
        gold = ["NAME", "ABBR", "AMT", "TIME", "DATE", "PCT"]
        types, langs = remap_labels(toks, gold, "hi-en")
        self.assertEqual(
            types,
            ["NAME", "ABBREVIATION", "MONEY", "DATETIME", "DATETIME", "MEASURE"],
        )
        self.assertEqual(len(langs), 6)
        self.assertTrue(set(langs) <= set(TAGGER_LANGS))

    def test_word_splits_are_not_all_plain(self):
        types, langs = remap_labels(["hai"], ["HI"], "hi-en")
        self.assertEqual(types, ["PLAIN"])
        self.assertEqual(langs, ["hi"])
        types, langs = remap_labels(["please"], ["EN"], "hi-en")
        self.assertEqual(types, ["PLAIN"])
        self.assertEqual(langs, ["en"])
        types, langs = remap_labels(["OTP"], ["EN"], "hi-en")
        self.assertEqual(types, ["LETTERS"])
        self.assertEqual(langs, ["en"])
        types, langs = remap_labels(["din"], ["HI"], "hi-en")
        self.assertEqual(types, ["PLAIN"])
        self.assertEqual(langs, ["hi"])
        types, langs = remap_labels(["?"], ["O"], "hi-en")
        self.assertEqual(types, ["PLAIN"])
        self.assertEqual(langs, ["hi"])

    def test_num_splits_seen_in_the_set(self):
        self.assertEqual(map_num("5"), "CARDINAL")
        self.assertEqual(map_num("6th"), "ORDINAL")
        self.assertEqual(map_num("1985"), "DATETIME")
        self.assertEqual(map_num("2001-2006"), "RANGE")
        self.assertEqual(map_num("4.9/10"), "RANGE")
        self.assertEqual(map_num("1/2"), "FRACTION")

    def test_upi_and_phone(self):
        self.assertEqual(map_upi("priya99@ybl"), "EMAIL")
        self.assertEqual(map_upi("meena.k@gmail.com"), "EMAIL")
        self.assertEqual(map_upi("rahul.sharma@oksbi"), "EMAIL")
        types, _ = remap_labels(["1800-103-1906"], ["ID"], "hi-en")
        self.assertEqual(types, ["PHONE"])
        types, _ = remap_labels(["+91", "98765", "43210"], ["ID", "ID", "ID"], "hi-en")
        self.assertEqual(types, ["PHONE", "PHONE", "PHONE"])
        types, _ = remap_labels(["RJ", "14", "PA", "8081"], ["ID"] * 4, "hi-en")
        self.assertEqual(types, ["ID", "ID", "ID", "ID"])

    def test_measure_neighbour_and_lakh_acres(self):
        types, _ = remap_labels(["15", "kg."], ["NUM", "EN"], "ta-en")
        self.assertEqual(types, ["MEASURE", "MEASURE"])
        types, langs = remap_labels(
            ["5", "lakh", "acres"],
            ["NUM", "EN", "EN"],
            "hi-en",
        )
        self.assertEqual(types, ["MEASURE", "MEASURE", "MEASURE"])
        types, langs = remap_labels(
            ["லட்சம்", "ஏக்கரில்"],
            ["TA", "TA"],
            "ta-en",
        )
        self.assertEqual(types, ["MEASURE", "MEASURE"])
        self.assertEqual(langs, ["ta", "ta"])
        types, _ = remap_labels(["20", "minutes"], ["NUM", "EN"], "hi-en")
        self.assertEqual(types, ["MEASURE", "MEASURE"])
        types, _ = remap_labels(["2", "hours"], ["NUM", "EN"], "hi-en")
        self.assertEqual(types, ["MEASURE", "MEASURE"])
        types, _ = remap_labels(["3", "din"], ["NUM", "HI"], "hi-en")
        self.assertEqual(types, ["MEASURE", "MEASURE"])
        types, _ = remap_labels(["1.5", "மணி", "நேரம்"], ["NUM", "TA", "TA"], "ta-en")
        self.assertEqual(types, ["MEASURE", "MEASURE", "MEASURE"])
        types, _ = remap_labels(["18:45", "hrs"], ["TIME", "TIME"], "ta-en")
        self.assertEqual(types, ["DATETIME", "DATETIME"])
        types, _ = remap_labels(["1985", "ம்", "ஆண்டு"], ["NUM", "TA", "TA"], "ta-en")
        self.assertEqual(types, ["DATETIME", "PLAIN", "PLAIN"])
        types, _ = remap_labels(["AC"], ["EN"], "hi-en")
        self.assertEqual(types, ["PLAIN"])
        types, _ = remap_labels(["A/C"], ["EN"], "hi-en")
        self.assertEqual(types, ["PLAIN"])
        types, _ = remap_labels(["Txn"], ["EN"], "hi-en")
        self.assertEqual(types, ["PLAIN"])

    def test_every_token_has_spoken_lang(self):
        types, langs = remap_labels(
            ["Bhagwati", "Prasad", "ji,", "account", "XXXX9012", "?"],
            ["NAME", "NAME", "HI", "EN", "ID", "O"],
            "hi-en",
        )
        self.assertEqual(types[0], "NAME")
        self.assertEqual(len(types), len(langs))
        self.assertTrue(all(x in TAGGER_LANGS for x in langs))
        self.assertEqual(langs[2], "hi")
        self.assertEqual(langs[3], "en")
        self.assertEqual(langs[5], "en")


class FullSetTests(unittest.TestCase):
    def test_source_file_has_only_mapped_bases(self):
        self.assertTrue(SOURCE.is_file(), SOURCE)
        counts = audit_source(SOURCE)
        self.assertEqual(set(counts), BENCH_BASES)
        self.assertEqual(sum(counts.values()), 8477)

    def test_every_row_maps_into_tagger_classes_with_lang(self):
        rows = [
            json.loads(line)
            for line in SOURCE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(rows), 425)
        for row in rows:
            types, langs = remap_labels(row["tokens"], row["gold"], row.get("pair"))
            self.assertEqual(len(types), len(row["tokens"]), row["id"])
            self.assertEqual(len(langs), len(row["tokens"]), row["id"])
            for g in types:
                self.assertIn(g, TAGGER_CLASSES, (row["id"], g))
            for lang in langs:
                self.assertIn(lang, TAGGER_LANGS, (row["id"], lang))

    def test_real_085_lakh_acres_is_measure(self):
        rows = [
            json.loads(line)
            for line in SOURCE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        row = next(r for r in rows if r["id"] == "real-085")
        types, langs = remap_labels(row["tokens"], row["gold"], row["pair"])
        i = row["tokens"].index("லட்சம்")
        self.assertEqual(types[i], "MEASURE")
        self.assertEqual(types[i + 1], "MEASURE")
        self.assertEqual(row["tokens"][i + 1], "ஏக்கரில்")
        self.assertEqual(langs[i], "ta")

    def test_upi_handles_are_email_on_the_set(self):
        rows = [
            json.loads(line)
            for line in SOURCE.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        hit = 0
        for row in rows:
            types, _ = remap_labels(row["tokens"], row["gold"], row.get("pair"))
            for tok, g, vg in zip(row["tokens"], types, row["gold"]):
                if vg.split(".")[0] != "UPI":
                    continue
                hit += 1
                self.assertEqual(g, "EMAIL", (row["id"], tok, g))
        self.assertGreater(hit, 0)

    def test_remap_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "out.jsonl"
            n, t = remap_file(SOURCE, dst)
            self.assertEqual((n, t), (425, 8477))
            first = json.loads(dst.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(first["id"], "eval-184")
            self.assertEqual(first["gold"][:5], ["PLAIN", "PLAIN", "PLAIN", "NAME", "NAME"])
            self.assertEqual(first["lang"][:5], ["hi", "hi", "hi", "hi", "hi"])
            self.assertEqual(len(first["lang"]), len(first["gold"]))


if __name__ == "__main__":
    unittest.main()
