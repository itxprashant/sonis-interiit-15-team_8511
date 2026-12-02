import re
import unittest

from dataset_generation.data.pronunciation_editor.context_scope import pair
from frontend.editor.facts import plans, realize, transform_record
from frontend.editor.value_mask import NumberMaskTokenizer
from frontend.experiments.pronunciation_editor.grounding import evidence_positions


class Encoded(dict):
    def sequence_ids(self):
        return [None, 0, None]+[1]*(len(self["input_ids"])-4)+[None]


class CharacterTokenizer:
    """Small offset fixture; real MuRIL tokenization is checked on the cluster."""
    is_fast, pad_token_id, mask_token_id, mask_token = True, 0, 103, "[MASK]"

    def __call__(self, lang, text, **kwargs):
        tokens = list(re.finditer(r"\[MASK\]|.", text, re.DOTALL))
        ids = [103 if m.group() == "[MASK]" else 200+ord(m.group()) for m in tokens]
        offsets = [(0, 0), (0, len(lang)), (0, 0)]+[m.span() for m in tokens]+[(0, 0)]
        return Encoded(input_ids=[101, 31, 102]+ids+[102], attention_mask=[1]*len(offsets),
                       token_type_ids=[0]*3+[1]*(len(offsets)-3), offset_mapping=offsets)


def encode(text, lang="en"):
    return NumberMaskTokenizer(CharacterTokenizer())(lang, text, return_offsets_mapping=True, truncation=False)


def positions(encoded, plan):
    return [i for i, ((a, b), seq) in enumerate(zip(encoded["offset_mapping"], encoded.sequence_ids()))
            if seq == 1 and b > plan["start"] and a < plan["end"]]


class ValueMaskTests(unittest.TestCase):
    def test_money_features_ignore_value_but_execution_preserves_value_currency_and_context(self):
        texts = ["Pay ₹2.5 cr today.", "Pay ₹7.5 cr today."]
        encoded = [encode(text) for text in texts]
        self.assertEqual(encoded[0]["input_ids"], encoded[1]["input_ids"])
        chosen = [max((p for p in plans(text, "en") if p["operation"] == "MONEY"),
                      key=lambda p: p["end"]-p["start"]) for text in texts]
        self.assertEqual(positions(encoded[0], chosen[0]), positions(encoded[1], chosen[1]))
        self.assertEqual(transform_record(chosen[0]["fact"], {"kind": "value", "ratio": "3"}), chosen[1]["fact"])
        spoken = [realize(text, "en", p) for text, p in zip(texts, chosen)]
        self.assertNotEqual(*spoken)
        self.assertTrue(all(s.startswith("Pay ") and s.endswith(" today.") and "rupees" in s for s in spoken))

    def test_extra_identifier_zero_changes_the_record_even_with_identical_model_features(self):
        texts = ["Code 0804, approved.", "Code 00804, approved."]
        encoded = [encode(text) for text in texts]
        self.assertEqual(encoded[0]["input_ids"], encoded[1]["input_ids"])
        chosen = [next(p for p in plans(text, "en") if p["operation"] == "DIGITS") for text in texts]
        self.assertEqual([p["fact"]["digits"] for p in chosen], ["0804", "00804"])
        self.assertEqual(positions(encoded[0], chosen[0]), positions(encoded[1], chosen[1]))
        self.assertIn("zero zero eight zero four", realize(texts[1], "en", chosen[1]))

    def test_native_source_offsets_and_postfixed_currency_survive_mask_length_changes(self):
        text = "रकम ०२.५ cr INR बाकी है।"
        encoded = encode(text, "hi")
        for token, (a, b), seq in zip(encoded["input_ids"], encoded["offset_mapping"], encoded.sequence_ids()):
            if seq != 1:
                continue
            self.assertEqual(text[a:b], "०२.५" if token == 103 else chr(token-200))
        money = max((p for p in plans(text, "hi") if p["operation"] == "MONEY"), key=lambda p:p["end"]-p["start"])
        at = positions(encoded, money)
        self.assertEqual(encoded["offset_mapping"][at[0]][0], money["start"])
        self.assertEqual(encoded["offset_mapping"][at[-1]][1], money["end"])

    def test_grounding_token_targets_remain_aligned_after_zero_insertion(self):
        tokenizer = NumberMaskTokenizer(CharacterTokenizer())
        for lang in ("en", "hi", "ta"):
            intervention = pair(531, lang, "quantity_zero", "train", 0)
            evidence = []
            for side in ("original", "mutation"):
                row = intervention[side]
                encoded = tokenizer(lang, row["text"], return_offsets_mapping=True, truncation=False)
                inputs = {k:v for k,v in encoded.items() if k != "offset_mapping"}
                inputs["context_source_mask"] = [int(seq == 1 and b > a)
                    for seq,(a,b) in zip(encoded.sequence_ids(),encoded["offset_mapping"])]
                evidence.append(evidence_positions(row, tokenizer, {"inputs": inputs}))
            self.assertEqual(*evidence)

    def test_context_interventions_still_change_model_features(self):
        for lang in ("en", "hi", "ta"):
            intervention = pair(531, lang, "context", "train", 0)
            a, b = [encode(intervention[side]["text"], lang)["input_ids"] for side in ("original", "mutation")]
            self.assertNotEqual(a, b)

    def test_ambiguous_anchor_or_inexact_mask_token_is_rejected(self):
        for text in ("no number", "two values 12 and 34"):
            with self.assertRaisesRegex(ValueError, "one-anchor"):
                encode(text)
        class BrokenTokenizer(CharacterTokenizer):
            def __call__(self, *args, **kwargs):
                encoded = super().__call__(*args, **kwargs)
                encoded["input_ids"] = [0 if i == self.mask_token_id else i for i in encoded["input_ids"]]
                return encoded
        with self.assertRaisesRegex(ValueError, "exactly aligned"):
            NumberMaskTokenizer(BrokenTokenizer())("en", "value 123", return_offsets_mapping=True, truncation=False)
        with self.assertRaisesRegex(ValueError, "untruncated"):
            NumberMaskTokenizer(CharacterTokenizer())("en", "value 123", return_offsets_mapping=True, truncation=True)


if __name__ == "__main__":
    unittest.main()
