import copy
import json
import unittest

from frontend.editor.source_program import build

from .prefix_features import prepare as prefix_prepare
from .source_features import canonical_part, prepare

try:
    import torch
except ImportError:
    torch = None


class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(m["content"] for m in messages) + "\nAssistant: "

    def __call__(self, text, **kwargs):
        result = {"input_ids": list(map(ord, text))}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return result


class SourceOffsetTests(unittest.TestCase):
    def test_top_level_source_not_identical_menu_snippets_in_three_languages(self):
        for lang, text in (("en", "0804"), ("hi", "इसका कोड ००८०४ है।"),
                           ("ta", "குறியீடு ௦௦௮௦௪ ஆகும்.")):
            row = {"id": "r", "text": text, "lang": lang}
            prepared = prepare(CharacterTokenizer(), row, max_tokens=10000)
            selected = "".join(chr(prepared["input_ids"][i]) for i in prepared["source_token_indices"])
            self.assertEqual(selected, text)
            self.assertEqual(canonical_part(prepared), prefix_prepare(CharacterTokenizer(), row, max_tokens=10000))

    def test_escaped_source_and_poisoned_metadata_do_not_change_neural_inputs(self):
        row = {"id": "r", "text": 'The "source" code is 00804.\nKeep \\ intact.', "lang": "en"}
        prepared = prepare(CharacterTokenizer(), row, max_tokens=10000)
        selected = "".join(chr(prepared["input_ids"][i]) for i in prepared["source_token_indices"])
        self.assertEqual(selected, json.dumps(row["text"], ensure_ascii=False)[1:-1])
        poisoned = prepare(CharacterTokenizer(), dict(row, id="poison", target_fact=None,
            target_span=[0, 0], target_operation="COPY", context_template="poison", parent_id="poison"),
            max_tokens=10000)
        self.assertEqual({k: v for k, v in prepared.items() if k not in ("id", "request_sha256")},
                         {k: v for k, v in poisoned.items() if k not in ("id", "request_sha256")})

    def test_missing_offsets_changed_ids_and_truncation_are_rejected(self):
        class Missing(CharacterTokenizer):
            def __call__(self, text, **kwargs):
                result = super().__call__(text, **kwargs)
                if kwargs.get("return_offsets_mapping"):
                    result["offset_mapping"] = [(0, 0)] * len(text)
                return result

        class Changed(CharacterTokenizer):
            def __call__(self, text, **kwargs):
                result = super().__call__(text, **kwargs)
                if kwargs.get("return_offsets_mapping"):
                    result["input_ids"][0] += 1
                return result

        row = {"id": "r", "text": "Pay ₹2.5 cr.", "lang": "en"}
        for tokenizer in (Missing(), Changed()):
            with self.assertRaises(ValueError):
                prepare(tokenizer, row, max_tokens=10000)
        with self.assertRaises(ValueError):
            prepare(CharacterTokenizer(), row, max_tokens=10)

    def test_offset_hole_inside_source_is_rejected(self):
        class Hole(CharacterTokenizer):
            def __call__(self, text, **kwargs):
                result = super().__call__(text, **kwargs)
                if kwargs.get("return_offsets_mapping"):
                    at = text.rindex("00804")
                    result["offset_mapping"][at] = (0, 0)
                return result
        with self.assertRaises(ValueError):
            prepare(Hole(), {"id": "r", "text": "Code 00804.", "lang": "en"}, max_tokens=10000)


@unittest.skipIf(torch is None, "allocated torch required")
class SourceTensorTests(unittest.TestCase):
    def inputs(self):
        return (torch.arange(48, dtype=torch.float32).reshape(2, 3, 8) / 48,
                torch.tensor([[True, True, False], [True, True, True]]),
                torch.arange(8, dtype=torch.float32).reshape(2, 4) / 8,
                torch.eye(11)[:4].repeat(2, 1, 1))

    def test_zero_initialization_and_parameter_matched_control(self):
        from frontend.editor.group_program import build as wide
        model = build(8, width=4, device="cpu")
        args = self.inputs()
        self.assertTrue(torch.equal(model(*args), args[2]))
        self.assertEqual(sum(p.numel() for p in build(5120, device="cpu").parameters()), 1312267)
        self.assertEqual(sum(p.numel() for p in wide(5120, rank=256, device="cpu").parameters()), 1313547)

    def test_nonzero_readout_ignores_padding_and_reorders_with_candidates(self):
        model = build(8, width=4, device="cpu")
        tokens, mask, base, candidates = self.inputs()
        with torch.no_grad():
            model.output.weight.fill_(.25)
            model.bias.copy_(torch.arange(11) / 11)
        reference = model(tokens, mask, base, candidates)
        changed = tokens.clone()
        changed[~mask] = float("nan")
        self.assertTrue(torch.equal(reference, model(changed, mask, base, candidates)))
        padded = torch.cat((changed, torch.full((2, 2, 8), float("nan"))), dim=1)
        extended = torch.cat((mask, torch.zeros((2, 2), dtype=torch.bool)), dim=1)
        torch.testing.assert_close(reference, model(padded, extended, base, candidates), rtol=1e-6, atol=1e-6)
        order = [3, 0, 2, 1]
        torch.testing.assert_close(reference[:, order], model(tokens, mask, base[:, order], candidates[:, order]))
        with self.assertRaises(ValueError):
            model(tokens, torch.zeros_like(mask), base, candidates)

    def test_gradients_learn_context_without_using_padded_candidates(self):
        from frontend.editor.model import text_loss
        model = build(8, width=4, device="cpu")
        tokens, mask, base, candidates = self.inputs()
        tokens.requires_grad_()
        base.requires_grad_()
        candidates.requires_grad_()
        initial = copy.deepcopy(model.state_dict())
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens, mask, base, candidates)
            loss = text_loss([v[:3] for v in logits], [[1], [2]])
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            optimizer.step()
        self.assertTrue(torch.equal(tokens.grad[~mask], torch.zeros_like(tokens.grad[~mask])))
        self.assertTrue(torch.equal(base.grad[:, -1], torch.zeros(2)))
        self.assertTrue(torch.equal(candidates.grad[:, -1], torch.zeros(2, 11)))
        for name in ("key.weight", "query.weight", "value.weight", "output.weight"):
            self.assertFalse(torch.equal(initial[name], model.state_dict()[name]))
