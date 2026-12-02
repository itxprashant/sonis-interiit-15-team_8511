"""Target independence checks; runnable with unittest in the offline GPU env."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch dependency")
class InferenceTests(unittest.TestCase):
    def setUp(self):
        import torch

        from frontend.retrieval.ranker import Coder

        class Tokenizer:
            cls_token_id, sep_token_id, unk_token_id, pad_token_id = 1, 2, 3, 0

            def encode(self, text, **kwargs):
                return [4 + ord(char) % 23 for char in text]

        class Scorer(torch.nn.Module):
            def forward(self, ids, attention, types, mask, prior):
                return (ids.float() * mask).sum(1) / mask.sum(1) + prior

        self.coder = Coder(Tokenizer())
        self.model = Scorer()
        self.rows = [{"id": "two", "tag": "CARDINAL", "lang": "hi", "orig": "3", "left": [], "right": [],
                          "cands": ["तीन", "चार"], "feat": [-1.0, -2.0]},
                     {"id": "empty", "tag": "CARDINAL", "lang": "ta", "orig": "4", "left": [], "right": [], "cands": []}]

    def test_predictions_ignore_targets_and_keep_empty_candidate_decisions(self):
        from frontend.retrieval.ranker import infer
        original = infer(self.model, self.coder, self.rows, device="cpu")
        poisoned = [dict(row, acceptable=object()) for row in self.rows]
        self.assertEqual(original, infer(self.model, self.coder, poisoned, device="cpu"))
        self.assertEqual([row["id"] for row in original], ["two", "empty"])
        self.assertEqual(original[1]["pick"], 0)
        self.assertEqual(len(original[1]["logits"]), 1)

    def test_target_free_and_supervised_batches_score_identically(self):
        import torch

        from frontend.retrieval.ranker import scores
        labeled = [dict(row, acceptable=[0] if row["cands"] else []) for row in self.rows]
        logits, target = scores(self.model, self.coder, labeled, "cpu")
        free_logits, no_target = scores(self.model, self.coder, self.rows, "cpu", supervised=False)
        self.assertTrue(torch.equal(logits, free_logits))
        self.assertIsNone(no_target)
        self.assertTrue(bool(target[1, 0]))
        with self.assertRaisesRegex(ValueError, "explicit acceptable"):
            scores(self.model, self.coder, self.rows, "cpu")

    def test_inference_restores_model_mode_including_failure(self):
        from frontend.retrieval.ranker import infer
        self.model.eval()
        infer(self.model, self.coder, self.rows, device="cpu")
        self.assertFalse(self.model.training)
        self.model.train()
        infer(self.model, self.coder, self.rows, device="cpu")
        self.assertTrue(self.model.training)
        self.model.forward = lambda *args: (_ for _ in ()).throw(ValueError("failed encoder"))
        with self.assertRaisesRegex(ValueError, "failed encoder"):
            infer(self.model, self.coder, self.rows, device="cpu")
        self.assertTrue(self.model.training)


if __name__ == "__main__":
    unittest.main()
