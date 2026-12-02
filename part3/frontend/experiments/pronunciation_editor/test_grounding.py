import copy
import math
import unittest

from dataset_generation.data.pronunciation_editor.context_scope import ROLES, pair

from .grounding import evidence_span


class RoleEvidenceTests(unittest.TestCase):
    def check_role_swap(self, lang):
        intervention = pair(531, lang, "context", "train", 0)
        phrases = []
        for side in ("original", "mutation"):
            row = intervention[side]
            a, b = evidence_span(row)
            phrases.append(row["text"][a:b])
            broken = copy.deepcopy(row)
            broken["text"] += " " + ROLES[lang][0]
            with self.assertRaisesRegex(ValueError, "exactly one"):
                evidence_span(broken)
        self.assertEqual(phrases, list(ROLES[lang]))

    def test_english_same_words_can_ground_different_roles(self):
        self.check_role_swap("en")

    def test_hindi_same_words_can_ground_different_roles(self):
        self.check_role_swap("hi")

    def test_tamil_same_words_can_ground_different_roles(self):
        self.check_role_swap("ta")


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency; run on allocated GPU")
class GroundingLossTests(unittest.TestCase):
    def test_evidence_mass_has_correct_gradient_and_excludes_masked_tokens(self):
        from .grounding import grounding_loss
        logits = torch.tensor([[1000., 0., 0., 0., 1000.]], requires_grad=True)
        mask = torch.tensor([[False, True, True, True, False]])
        loss = grounding_loss([logits], [mask], [[0]], [[1]])
        self.assertAlmostEqual(float(loss), math.log(3), places=6)
        loss.backward()
        self.assertEqual(float(logits.grad[0, [0, 4]].abs().sum()), 0.)
        self.assertLess(float(logits.grad[0, 1]), 0.)
        self.assertGreater(float(logits.grad[0, 2:4].min()), 0.)
        # Two acceptable phrase tokens share probability; no arbitrary demand
        # for one particular token or uniform attention within the phrase.
        mass = grounding_loss([logits], [mask], [[0]], [[1, 2]])
        self.assertAlmostEqual(float(mass), math.log(1.5), places=6)
        replicated = grounding_loss([logits.expand(3, -1)], [mask.expand(3, -1)], [[0, 1, 2]], [[1, 2]])
        torch.testing.assert_close(mass, replicated)

    def test_empty_misaligned_or_masked_evidence_cannot_be_trained(self):
        from .grounding import grounding_loss
        logits = torch.zeros(2, 5)
        mask = torch.tensor([[False, True, True, False, False]]*2)
        for edits, tokens in [([0], [0]), ([], [1]), ([0], []), ([0], [1, 1]), ([2], [1])]:
            with self.assertRaises(ValueError):
                grounding_loss([logits], [mask], [edits], [tokens])
        with self.assertRaises(ValueError):
            grounding_loss([logits], [mask], [[0]], [])


if __name__ == "__main__":
    unittest.main()
