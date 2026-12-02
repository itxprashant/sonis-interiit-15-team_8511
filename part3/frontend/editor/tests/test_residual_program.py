import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch'), 'torch available in allocated environment')
class ResidualProgramTests(unittest.TestCase):
    def test_initial_policy_is_exact_and_learning_changes_only_the_residual(self):
        import torch

        from frontend.editor.residual_program import build
        torch.manual_seed(4)
        model = build(8, rank=2, labels=3, device='cpu')
        features = torch.arange(16, dtype=torch.float32).reshape(2, 8)/16
        baseline = torch.tensor([[2., 1., 0.], [0., 1., 2.]])
        original = baseline.clone()
        self.assertTrue(torch.equal(model(features, baseline), baseline))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        loss = torch.nn.functional.cross_entropy(model(features, baseline), torch.tensor([1, 1]))
        loss.backward()
        self.assertTrue(torch.isfinite(model.up.weight.grad).all())
        self.assertGreater(float(model.up.weight.grad.abs().sum()), 0)
        optimizer.step()
        self.assertFalse(torch.equal(model(features, baseline), baseline))
        self.assertTrue(torch.equal(baseline, original))

    def test_frozen_baseline_can_be_scored_without_a_trainable_model(self):
        import torch

        from dataset_generation.data.pronunciation_editor.context_scope import pair
        from frontend.editor.facts import plans
        from frontend.experiments.pronunciation_editor.program_residual import evaluate
        p = pair(401, 'en', 'context', 'validation', 0)
        rows = [p['original'], p['mutation']]
        prepared = [{'id': r['id'], 'plans': plans(r['text'], r['lang'])} for r in rows]
        logits = torch.full((2, 10), -3.)
        for i, (row, features) in enumerate(zip(rows, prepared)):
            index = next(j for j, plan in enumerate(features['plans']) if plan['operation'] == row['target_operation'])
            logits[i, index] = 3.
        macro, result, predictions = evaluate(None, {'context':{'validation': [p]}},
            {'hidden': torch.ones(2, 8), 'logits': logits}, prepared, {r['id']:i for i,r in enumerate(rows)})
        self.assertEqual(macro, 1.)
        self.assertEqual(result['context']['slices']['all']['complete_edit'], 2)
        self.assertEqual(len(predictions['context']), 2)
