import copy
import json
import tempfile
import unittest
from pathlib import Path

from frontend.experiments.retrieval_research.llm import sha

from .program_source_transfer import cached_validation_parity

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "allocated torch required")
class SourceCacheReplayTests(unittest.TestCase):
    def example(self, run):
        previous = {"hidden": torch.ones(2, 3), "logits": torch.zeros(2, 2),
            "source_tokens": torch.tensor([[[1., 2.], [3., 4.], [0., 0.]], [[5., 6.], [7., 8.], [0., 0.]]], dtype=torch.bfloat16),
            "source_mask": torch.tensor([[True, True, False], [True, True, False]]), "descriptors": torch.ones(2, 2, 11)}
        (run / "cache").mkdir()
        torch.save(previous, run / "cache/features.pt")
        (run / "feature_manifest.json").write_text(json.dumps({"feature_sha256": sha(run / "cache/features.pt")}))
        current = {k: (v[:, :2].clone() if k.startswith("source_") else v.clone()) for k, v in previous.items()}
        prepared = [{"id": "a", "source_token_indices": [3, 4]}, {"id": "b", "source_token_indices": [5, 6]}]
        return prepared, current, previous

    def test_replay_restores_historical_padding_and_checks_source_states_not_just_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            prepared, current, previous = self.example(run)
            check = cached_validation_parity(run, prepared, current, prepared)
            self.assertTrue(check["all_tensors_identical"])
            self.assertEqual(check["additional_masked_padding"], 1)
            self.assertTrue(all(torch.equal(current[k], previous[k]) for k in previous))
            current["source_tokens"][0, 0, 0] += 1
            with self.assertRaises(ValueError):
                cached_validation_parity(run, prepared, current, prepared)

    def test_changed_source_mask_encoding_or_cache_digest_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            prepared, current, _ = self.example(run)
            changed = copy.deepcopy(prepared)
            changed[0]["source_token_indices"] = [4, 5]
            with self.assertRaises(ValueError):
                cached_validation_parity(run, changed, current, prepared)
            current["source_mask"][0, 0] = False
            with self.assertRaises(ValueError):
                cached_validation_parity(run, prepared, current, prepared)
            (run / "feature_manifest.json").write_text(json.dumps({"feature_sha256": "0" * 64}))
            with self.assertRaises(ValueError):
                cached_validation_parity(run, prepared, current, prepared)
