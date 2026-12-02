from __future__ import annotations

import unittest

from dataset_generation.data.harvest.coarse import coarse_tag
from dataset_generation.data.harvest.const import HARVEST_SEED, INJECT_N, POOL_TARGET
from dataset_generation.data.harvest.inject import inventory
from dataset_generation.data.harvest.text import (
    has_nsw_signal,
    keep_sentence,
    langs_for,
    n_words,
    script_of,
    text_hash,
    unicode_ok,
    word_count_ok,
)
from shared.rng import rng_for, seeded_take


class SeedTests(unittest.TestCase):
    def test_same_family_as_scorer_sample(self):
        self.assertEqual(HARVEST_SEED, 4)

    def test_rng_for_is_stable_and_source_independent(self):
        a = [rng_for("cucom", "take").random() for _ in range(8)]
        b = [rng_for("cucom", "take").random() for _ in range(8)]
        c = [rng_for("massive", "take").random() for _ in range(8)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_seeded_take_not_file_prefix(self):
        rows = [{"id": f"x/{i:04d}"} for i in range(50)]
        rng = rng_for("unit", "take")
        got = seeded_take(rows, 10, rng)
        self.assertEqual(got, seeded_take(rows, 10, rng_for("unit", "take")))
        self.assertNotEqual([r["id"] for r in got], [r["id"] for r in rows[:10]])
        self.assertEqual([r["id"] for r in got], sorted(r["id"] for r in got))


class FilterTests(unittest.TestCase):
    def test_word_cap(self):
        self.assertTrue(word_count_ok("one two three four five"))
        self.assertFalse(word_count_ok("one two three four"))
        self.assertEqual(n_words("  a   b  c "), 3)

    def test_nsw_and_mix(self):
        self.assertTrue(has_nsw_signal("refund ₹200 now please"))
        self.assertTrue(has_nsw_signal("meeting-ல at 4:30"))
        self.assertTrue(has_nsw_signal("mera account pending hai please check"))
        self.assertFalse(has_nsw_signal("hello world this is english only"))
        self.assertTrue(keep_sentence("pay rahul@okicici five thousand rupees"))
        self.assertFalse(keep_sentence("ok"))

    def test_script(self):
        self.assertEqual(script_of("hello"), "latin")
        self.assertEqual(script_of("नमस्ते"), "deva")
        self.assertEqual(script_of("வணக்கம்"), "tamil")
        self.assertEqual(script_of("नमस्ते hello"), "mixed-deva-latin")
        self.assertEqual(script_of("வணக்கம் hello"), "mixed-tamil-latin")

    def test_hash_folds_digits_and_space(self):
        self.assertEqual(text_hash("Rs १२"), text_hash("Rs 12"))
        self.assertEqual(text_hash("a   b"), text_hash("a b"))

    def test_unicode_ok(self):
        self.assertTrue(unicode_ok("குப்பை 3 நாட்கள்"))
        self.assertFalse(unicode_ok("bad \ufffd text here now"))
        self.assertFalse(unicode_ok("private \uE000 use char xx"))

    def test_langs_for(self):
        self.assertEqual(langs_for("hi-en"), ("hi", "en"))
        self.assertEqual(langs_for("ta-en"), ("ta", "en"))
        self.assertEqual(langs_for("bho"), ("bho",))


class CoarseTests(unittest.TestCase):
    def test_money_upi_time(self):
        t = coarse_tag("pay ₹2.5 cr to rahul@okicici at 4:30", matrix_hint="hi")
        self.assertIn("MONEY", t["coarse_classes"])
        self.assertIn("IDENTIFIER", t["coarse_classes"])
        self.assertIn("TIME", t["coarse_classes"])
        self.assertEqual(t["primary_nsw_bucket"], "money")
        self.assertEqual(t["slice"], "hi-en")

    def test_no_overlap(self):
        t = coarse_tag("call +91 98765 43210 now please", matrix_hint="en")
        spans = t["coarse_spans"]
        for i, a in enumerate(spans):
            for b in spans[i + 1 :]:
                self.assertTrue(a["end"] <= b["start"] or b["end"] <= a["start"])


class InjectTests(unittest.TestCase):
    def test_closed_inventory(self):
        a = inventory()
        b = inventory()
        self.assertEqual(len(a), INJECT_N)
        self.assertEqual(a, b)
        kinds = {k for k, _ in a}
        self.assertEqual(
            kinds,
            {"upi", "pnr", "vehicle", "pan", "phone", "pin", "ifsc", "flight", "money", "time", "score", "range"},
        )


class SplitTests(unittest.TestCase):
    def _rows(self, n: int, *, inject: int = 0, slice_name: str = "hi-en") -> list[dict]:
        rows = []
        for i in range(n):
            rows.append(
                {
                    "id": f"{slice_name}/{i:04d}",
                    "slice": slice_name,
                    "script": "latin",
                    "primary_nsw_bucket": "money",
                    "has_inject": i < inject,
                    "matrix_lang": "hi",
                    "langs": ["hi", "en"],
                    "text": f"pay {i} rupees please now",
                }
            )
        return rows

    def test_disjoint_and_stable(self):
        from dataset_generation.data.harvest.split import split_rows

        rows = self._rows(200)
        a = split_rows(rows)
        b = split_rows(rows)
        self.assertEqual([r["id"] for r in a["val"]], [r["id"] for r in b["val"]])
        ids = {s: {r["id"] for r in a[s]} for s in a}
        self.assertFalse(ids["val"] & ids["test"])
        self.assertFalse(ids["val"] & ids["train"])
        self.assertFalse(ids["test"] & ids["train"])
        self.assertEqual(sum(len(a[s]) for s in a), 200)
        self.assertAlmostEqual(len(a["val"]) / 200, 0.05, delta=0.02)
        self.assertAlmostEqual(len(a["test"]) / 200, 0.10, delta=0.02)

    def test_small_cell_train_only(self):
        from dataset_generation.data.harvest.split import split_rows

        parts = split_rows(self._rows(10))
        self.assertEqual(len(parts["train"]), 10)
        self.assertEqual(parts["val"], [])
        self.assertEqual(parts["test"], [])

    def test_inject_at_most_half_holdout(self):
        from dataset_generation.data.harvest.split import split_rows

        parts = split_rows(self._rows(80, inject=70))
        hold = parts["val"] + parts["test"]
        n_inj = sum(1 for r in hold if r["has_inject"])
        self.assertLessEqual(n_inj, len(hold) // 2)


class QuotaTests(unittest.TestCase):
    def test_slice_pct_add_to_100(self):
        from dataset_generation.data.harvest.const import (
            KEEP_CELLS,
            KEEP_SOURCES,
            SLICE_SCRIPT_QUOTA,
        )

        total = sum(n for _, _, n in SLICE_SCRIPT_QUOTA)
        self.assertEqual(total, POOL_TARGET)
        hi_en = sum(n for s, _, n in SLICE_SCRIPT_QUOTA if s == "hi-en")
        ta_en = sum(n for s, _, n in SLICE_SCRIPT_QUOTA if s == "ta-en")
        native = sum(
            n
            for s, sc, n in SLICE_SCRIPT_QUOTA
            if (s, sc) in {("en", "latin"), ("hi", "deva"), ("ta", "tamil")}
        )
        self.assertGreaterEqual(POOL_TARGET, 100_000)
        self.assertGreater(native, hi_en + ta_en)
        self.assertEqual(hi_en, 18_000)
        self.assertEqual(ta_en, 8_400)
        self.assertIn("ta_mix", KEEP_SOURCES)
        self.assertEqual(sum(n for s, _, n in SLICE_SCRIPT_QUOTA if s == "en"), 20_000)
        self.assertEqual(sum(n for s, _, n in SLICE_SCRIPT_QUOTA if s == "bho"), 0)
        self.assertNotIn("l3cube", KEEP_SOURCES)
        self.assertNotIn("hiner", KEEP_SOURCES)
        self.assertNotIn("dravidian_codemix", KEEP_SOURCES)
        self.assertNotIn("bhltr", KEEP_SOURCES)
        self.assertTrue(all(w > 0 for *_, w in KEEP_CELLS))

    def test_allocate_weighted(self):
        from dataset_generation.data.harvest.assemble import allocate_weighted

        eq = allocate_weighted(90, {"a": 100, "b": 100, "c": 100}, {"a": 1, "b": 1, "c": 1})
        self.assertEqual(eq, {"a": 30, "b": 30, "c": 30})
        biased = allocate_weighted(
            100, {"good": 1000, "ok": 1000}, {"good": 3, "ok": 1}
        )
        self.assertEqual(biased["good"], 75)
        self.assertEqual(biased["ok"], 25)
        capped = allocate_weighted(
            100, {"good": 10, "ok": 1000}, {"good": 3, "ok": 1}
        )
        self.assertEqual(capped["good"], 10)
        self.assertEqual(capped["ok"], 90)
        goat = allocate_weighted(
            2500,
            {"civicdex": 61, "dravidian": 7027, "tanglish": 55744},
            {"civicdex": 2, "dravidian": 3, "tanglish": 3},
        )
        self.assertEqual(goat["civicdex"], 61)
        self.assertEqual(sum(goat.values()), 2500)
        self.assertAlmostEqual(goat["dravidian"], goat["tanglish"], delta=1)


class MixTests(unittest.TestCase):
    def test_island_is_stable_and_content(self):
        from dataset_generation.data.harvest.mix_ta import plan_island
        from shared.rng import rng_for

        en = "please confirm the refund for this ticket today"
        a = plan_island(en, rng_for("ta_mix", "island", "unit"))
        b = plan_island(en, rng_for("ta_mix", "island", "unit"))
        self.assertEqual(a, b)
        self.assertIsNotNone(a)
        toks = en.split()
        island = " ".join(toks[a[0] : a[1]])
        self.assertTrue(any(w.lower() not in {"the", "for", "this"} for w in island.split()))

    def test_stitch_mixed_tamil_latin(self):
        from dataset_generation.data.harvest.mix_ta import mixed_ok, stitch

        text = stitch("உங்கள் நாளை", "meeting refund", "நடக்கும்")
        self.assertTrue(mixed_ok(text))
        self.assertIn("meeting", text)

    def test_mix_pairs_sets_slice(self):
        from dataset_generation.data.harvest.mix_ta import mix_pairs

        donors = [
            {
                "id": "massive/ta/1",
                "text": "உங்கள் நாளை கூட்டம் நடக்கும் இப்போது",
            }
        ]
        got = mix_pairs(
            donors,
            ["your meeting is tomorrow now"],
            ["உங்கள் நாளை"],
            ["நடக்கும் இப்போது"],
            ["meeting"],
        )
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["source"], "ta_mix")
        self.assertEqual(got[0]["slice"], "ta-en")
        self.assertEqual(got[0]["script"], "mixed-tamil-latin")


class AuditTests(unittest.TestCase):
    def test_csv_name(self):
        from dataset_generation.data.harvest.audit import csv_name

        self.assertEqual(
            csv_name("hi-en", "mixed-deva-latin", "comi_lingua"),
            "hi-en_mixed-deva-latin_comi_lingua.csv",
        )


if __name__ == "__main__":
    unittest.main()
