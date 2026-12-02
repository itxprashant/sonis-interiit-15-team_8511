"""Meaningful masking/gradient checks, run in the allocated torch environment."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch dependency")
class ContextReadoutTests(unittest.TestCase):
    def test_padding_prefix_and_group_cannot_enter_the_direct_context_readout(self):
        from frontend.editor.context_model import WIDTH, context_pool
        torch.manual_seed(4)
        query, key, value = [torch.nn.Linear(8, WIDTH, bias=False) for _ in range(3)]
        states = torch.randn(1, 5, 8, requires_grad=True)
        pooled = torch.zeros(1, 8)
        source = torch.tensor([[0, 1, 1, 1, 0]])
        group = torch.tensor([[0, 0, 1, 0, 0]])
        result = context_pool(states, pooled, source, group, query, key, value)
        changed = states.detach().clone()
        changed[:, [0, 2, 4]] += 1000
        same = context_pool(changed, pooled, source, group, query, key, value)
        torch.testing.assert_close(result, same)
        result.square().sum().backward()
        self.assertEqual(float(states.grad[:, [0, 2, 4]].abs().sum()), 0.)
        self.assertGreater(float(states.grad[:, [1, 3]].abs().sum()), 0.)

    def test_missing_surrounding_words_has_finite_zero_context_and_gradients(self):
        from frontend.editor.context_model import WIDTH, context_pool
        torch.manual_seed(4)
        query, key, value = [torch.nn.Linear(8, WIDTH, bias=False) for _ in range(3)]
        states = torch.randn(2, 4, 8, requires_grad=True)
        source = torch.tensor([[0, 1, 0, 0], [0, 1, 1, 0]])
        result = context_pool(states, states[:, 1], source, source, query, key, value)
        self.assertTrue(torch.equal(result, torch.zeros_like(result)))
        result.sum().backward()
        self.assertTrue(torch.isfinite(states.grad).all())

    def test_auxiliary_mask_is_not_forwarded_to_the_public_encoder(self):
        from types import SimpleNamespace

        from frontend.editor.context_model import HEADS, ContextEditor, heads
        class Encoder(torch.nn.Module):
            def forward(self, input_ids, attention_mask, token_type_ids):
                return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1).expand(-1, -1, 8))
        torch.manual_seed(4)
        model = ContextEditor(Encoder(), 8)
        inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]]), "attention_mask": torch.ones(1, 4),
                      "token_type_ids": torch.tensor([[0, 1, 1, 1]]), "context_source_mask": torch.tensor([[0, 1, 1, 0]])}
        args = (inputs, torch.tensor([[0., 1., 0., 0.]]), torch.tensor([1]), torch.tensor([1]),
                torch.tensor([0]), torch.tensor([2]))
        output = model(*args)
        exposed, attention, allowed = model(*args, return_attention=True)
        torch.testing.assert_close(output, exposed, rtol=0, atol=0)
        self.assertEqual(allowed.tolist(), [[False, False, True, False]])
        self.assertEqual(attention.shape, allowed.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(set(heads(model)), set(HEADS))

    def test_coder_inputs_do_not_depend_on_training_evidence_or_labels(self):
        import re

        from dataset_generation.data.pronunciation_editor.context_scope import pair
        from frontend.editor.context_model import Coder
        class Encoded(dict):
            def sequence_ids(self):
                return [None, 0, None]+[1]*(len(self["input_ids"])-4)+[None]
        class Tokenizer:
            is_fast, pad_token_id = True, 0
            def __call__(self, lang, text, **kwargs):
                offsets = [(0, 0), (0, len(lang)), (0, 0)]+[m.span() for m in re.finditer(r"\S+", text)]+[(0, 0)]
                return Encoded(input_ids=list(range(len(offsets))), attention_mask=[1]*len(offsets),
                               token_type_ids=[0]*3+[1]*(len(offsets)-3), offset_mapping=offsets)
        coder = Coder(Tokenizer())
        row = pair(531, "en", "context", "train", 0)["original"]
        prepared = coder.prepare(row)
        poisoned = dict(row, target_operation="COPY", target_fact=None, target_span=[0, 0],
                        evidence_span=[0, len(row["text"])], context_template="different", kind="money")
        self.assertEqual(prepared, coder.prepare(poisoned))


if __name__ == "__main__":
    unittest.main()
