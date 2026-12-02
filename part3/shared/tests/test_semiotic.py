from __future__ import annotations

import unittest

from shared.preprocess import fold_native_digits
from shared.semiotic import TAGGER_CLASSES, TAGGER_LANGS


class ClassSetTests(unittest.TestCase):
    def test_tagger_classes(self):
        self.assertEqual(
            TAGGER_CLASSES,
            ("PLAIN", "CARDINAL", "ORDINAL", "FRACTION", "MONEY", "MEASURE", "DATETIME", "RANGE", "EMAIL", "PHONE", "ID",
             "LETTERS", "ABBREVIATION", "NAME"),
        )
        self.assertEqual(len(set(TAGGER_CLASSES)), 14)

    def test_tagger_langs(self):
        self.assertEqual(TAGGER_LANGS, ("en", "hi", "ta"))

    def test_native_digits_fold_to_ascii(self):
        self.assertEqual(fold_native_digits("०१२ ௦௧௨ 12"), "012 012 12")
        self.assertEqual(fold_native_digits("₹2.5 cr"), "₹2.5 cr")


if __name__ == "__main__":
    unittest.main()
