import copy
import json
import tempfile
import unittest
from pathlib import Path

from frontend.editor.facts import plans
from frontend.editor.group_program import FEATURES, build, descriptors

try:
    import torch
except ImportError:
    torch = None


class DescriptorTests(unittest.TestCase):
    def test_selected_predictions_advance_only_until_the_policy_freezes(self):
        from .program_group import checkpoint_predictions
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            checkpoint_predictions(path, [{"id": "x", "spoken": "पहला", "pick": 0}])
            winner = [{"id": "x", "spoken": "दूसरा", "pick": 1}]
            checkpoint_predictions(path, winner)
            self.assertEqual([json.loads(x) for x in path.read_text().splitlines()], winner)
            self.assertIn("दूसरा", path.read_text())
            self.assertFalse(path.with_suffix(".jsonl.tmp").exists())
            (path.parent / "freeze.json").write_text("{}")
            with self.assertRaises(ValueError):
                checkpoint_predictions(path, [{"id": "x", "pick": 2}])
            self.assertEqual([json.loads(x) for x in path.read_text().splitlines()], winner)

    def test_source_binding_and_value_independent_relative_groups(self):
        a = {"text": "Pay ₹2.5 cr today.", "lang": "en"}
        b = {"text": "Please pay ₹7.5 cr today.", "lang": "en"}
        choices = plans(a["text"], a["lang"])
        values = descriptors(a, choices)
        self.assertEqual(values, descriptors(b, plans(b["text"], b["lang"])))
        self.assertEqual(values[::-1], descriptors(a, choices[::-1]))
        self.assertEqual(values, descriptors(dict(a, id="poison", target_fact=None,
            target_span=[0, 0], target_operation="COPY", context_template="poison"), choices))
        money = [v for p, v in zip(choices, values) if p["operation"] == "MONEY"]
        self.assertGreater(len(money), 1)
        self.assertEqual(len({tuple(v) for v in money}), len(money))
        self.assertEqual(values[0], [1.] + [0.] * (len(FEATURES) - 1))
        self.assertTrue(all(sum(v) == 3 for v in values[1:]))

    def test_dropped_duplicate_and_fabricated_candidates_are_rejected(self):
        row = {"text": "Pay ₹2.5 cr today.", "lang": "hi"}
        choices = plans(row["text"], row["lang"])
        forged = copy.deepcopy(choices)
        forged[1]["fact"]["numerator"] += 1
        for invalid in (choices[:-1], choices[:-1] + [choices[0]], forged):
            with self.assertRaises(ValueError):
                descriptors(row, invalid)


@unittest.skipIf(torch is None, "allocated torch required")
class GroupTensorTests(unittest.TestCase):
    def test_zero_initialization_and_nonzero_candidate_permutation_equivariance(self):
        model = build(8, rank=4, device="cpu")
        hidden = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16
        base = torch.arange(10, dtype=torch.float32).reshape(2, 5) / 10
        candidates = torch.arange(110, dtype=torch.float32).reshape(2, 5, 11) / 110
        self.assertTrue(torch.equal(model(hidden, base, candidates), base))
        with torch.no_grad():
            model.up.weight.copy_(torch.arange(44).reshape(11, 4) / 44)
            model.bias.copy_(torch.arange(11) / 11)
        order = [4, 1, 3, 0, 2]
        expected = model(hidden, base, candidates)[:, order]
        self.assertTrue(torch.equal(expected, model(hidden, base[:, order], candidates[:, order])))
        # There is no fixed ten-index output layer.
        self.assertEqual(model(hidden, base[:, :3], candidates[:, :3]).shape, (2, 3))
        self.assertEqual(sum(p.numel() for p in build(5120, device="cpu").parameters()), 20535)

    def test_masked_padding_has_no_gradient_and_real_parameters_learn(self):
        from frontend.experiments.pronunciation_editor.program_bias import (
            multi_positive_ce,
        )
        model = build(8, device="cpu")
        hidden = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16
        candidates = torch.eye(11)[:4].repeat(2, 1, 1).requires_grad_()
        base = torch.tensor([[.1, .3, .8, 1e6], [.6, .2, .1, -1e6]], requires_grad=True)
        legal = torch.tensor([[True, True, True, False]] * 2)
        good = torch.tensor([[False, True, False, False], [False, False, True, False]])
        loss = multi_positive_ce(model(hidden, base, candidates), legal, good, torch.full((2,), .5))
        loss.backward()
        self.assertTrue(torch.equal(base.grad[:, -1], torch.zeros(2)))
        self.assertTrue(torch.equal(candidates.grad[:, -1], torch.zeros(2, 11)))
        self.assertGreater(float(model.up.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.bias.grad.abs().sum()), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_language_offset_design_and_loss_allow_equivalent_positive_plans(self):
        from .program_bias import multi_positive_ce
        from .program_group import offset_design
        features = torch.zeros(2, 4, 11, dtype=torch.float64)
        features[:, :, 1] = 1
        design = offset_design(features, torch.tensor([0, 2]))
        self.assertEqual(design.shape, (2, 4, 33))
        self.assertTrue(torch.equal(design[0, :, :11], features[0]))
        self.assertTrue(torch.equal(design[1, :, 22:], features[1]))
        self.assertEqual(float(design[0, :, 11:].abs().sum()), 0)
        offsets = torch.zeros(33, dtype=torch.float64, requires_grad=True)
        logits = torch.tensor([[.2, .4, .6, 100.]] * 2, dtype=torch.float64) + design @ offsets
        legal = torch.tensor([[True, True, True, False]] * 2)
        good = torch.tensor([[False, True, True, False]] * 2)
        loss = multi_positive_ce(logits, legal, good, torch.full((2,), .5, dtype=torch.float64))
        loss.backward()
        self.assertTrue(torch.isfinite(offsets.grad).all())
