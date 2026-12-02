"""Optional torch tests, also runnable with unittest in an allocated environment."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency")
class ConsistencyTests(unittest.TestCase):
    def test_equivalent_fact_mass_does_not_require_identical_surface_choices(self):
        from frontend.editor.model import projected_js
        left = torch.tensor([.1, .5, .4]).log().requires_grad_()
        right = torch.tensor([.6, .4]).log().requires_grad_()
        loss = projected_js(left, right, [0, 0, 1], [0, 1], 2)
        self.assertLess(abs(float(loss)), 1e-7)
        loss.backward()
        self.assertTrue(torch.isfinite(left.grad).all())

    def test_wrong_fact_change_produces_finite_nonzero_gradient(self):
        from frontend.editor.model import projected_js
        left = torch.tensor([3., -2.], requires_grad=True)
        right = torch.tensor([-2., 3.], requires_grad=True)
        loss = projected_js(left, right, [0, 1], [0, 1], 2)
        self.assertGreater(float(loss), .5)
        loss.backward()
        self.assertGreater(float(right.grad.abs().sum()), 0.)

    def test_context_operation_change_is_aligned_before_consistency(self):
        from dataset_generation.data.pronunciation_editor.build import pair
        from frontend.editor.facts import plans
        from frontend.editor.model import consistency_loss
        p = pair(482, "hi", "context", "train", 0)
        prepared, logits = [], []
        for side in ("original", "mutation"):
            row = p[side]; choices = plans(row["text"], row["lang"])
            prepared.append({"id": row["id"], "plans": choices})
            logits.append(torch.tensor([8. if c["fact"] == row["target_fact"] else -8. for c in choices], requires_grad=True))
        facts, operations = consistency_loss(logits, prepared, [p])
        self.assertLess(abs(float(facts+operations)), 1e-6)
        with self.assertRaisesRegex(ValueError, "alignment"):
            consistency_loss(logits, prepared[::-1], [p])


if __name__ == "__main__":
    unittest.main()
