import copy
import importlib.util
import unittest

from frontend.editor.facts import fact, plans, projection_ids, realize

from .execution_targets import loss_view, positive_statistics, supervision


def example(value="2.5", total=250000, ident="original"):
    text = f"Pay {value} लाख रुपये."
    return {"id": ident, "text": text, "lang": "hi", "target_fact": fact("money", total, currency="INR"),
                "target_operation": "MONEY", "target_span": [4, len(text) - 1]}


class ExecutionTargets(unittest.TestCase):
    def test_positive_alternative_is_loss_only_and_candidate_order_equivariant(self):
        row = example(); choices = plans(row["text"], row["lang"]); before = copy.deepcopy(choices)
        target = supervision(row, choices)
        self.assertGreater(len(target["execution"]), len(target["canonical"]))
        self.assertEqual(choices, before)
        self.assertTrue(all(set(p) == {"fact", "operation", "group"} for p in target["loss_plans"]))
        flipped = supervision(row, choices[::-1])
        self.assertEqual({len(choices) - 1 - i for i in target["execution"]}, set(flipped["execution"]))
        self.assertEqual(target["loss_plans"][::-1], flipped["loss_plans"])
        for i in target["execution"]:
            self.assertEqual(target["loss_plans"][i], target["loss_plans"][target["canonical"][0]])

    def test_valid_different_programs_no_longer_conflict_but_actual_edits_stay_distinct(self):
        a, b = example(), example("7.5", 750000, "mutation")
        pa, pb = plans(a["text"], "hi"), plans(b["text"], "hi")
        ta, tb = supervision(a, pa), supervision(b, pb)
        relation = {"kind": "value", "ratio": "3", "after_digits": "75"}
        i, j = ta["canonical"][0], next(j for j in tb["execution"] if j not in tb["canonical"])
        self.assertNotEqual(pa[i]["operation"], pb[j]["operation"])
        for ops in (False, True):
            x, y, _ = projection_ids(pa, pb, relation, operations=ops)
            self.assertNotEqual(x[i], y[j])
            x, y, _ = projection_ids(ta["loss_plans"], tb["loss_plans"], relation, operations=ops)
            self.assertEqual(x[i], y[j])
        self.assertEqual(realize(b["text"], "hi", pb[j]), realize(b["text"], "hi", pb[tb["canonical"][0]]))

    def test_malformed_targets_candidates_and_alignment_rejected(self):
        r = example(); choices = plans(r["text"], "hi"); target = supervision(r, choices)
        with self.assertRaises(ValueError): supervision(dict(r, target_fact=fact("quantity", 250001)), choices)
        with self.assertRaises(ValueError): supervision(r, choices[:-1])
        with self.assertRaises(ValueError): loss_view({"id": "wrong", "plans": choices}, target)

    def test_negative_output_equality_does_not_add_unverified_abbreviations(self):
        row = example(); row.update(text="Pay ₹2.5 cr.", target_span=[4, 11],
                                  target_fact=fact("money", 25000000, currency="INR"))
        target = supervision(row, plans(row["text"], "hi"))
        self.assertEqual(target["canonical"], target["execution"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "tensor checks run in the allocated environment")
class ExecutionTargetTensors(unittest.TestCase):
    def test_marginal_ce_probability_and_gradients(self):
        import torch

        from frontend.editor.model import text_loss
        x = torch.tensor([0., 0., 0.], requires_grad=True)
        loss = text_loss([x], [[0, 2]])
        self.assertAlmostEqual(float(loss), -__import__("math").log(2 / 3), places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertLess(float(x.grad[0]), 0); self.assertLess(float(x.grad[2]), 0)
        self.assertGreater(float(x.grad[1]), 0)

    def test_quotient_js_accepts_different_positive_edits_with_finite_gradients(self):
        import torch

        from frontend.editor.model import consistency_loss
        a, b = example(), example("7.5", 750000, "mutation")
        rows = [a, b]; prepared = [{"id": r["id"], "plans": plans(r["text"], "hi")} for r in rows]
        targets = [supervision(r, p["plans"]) for r, p in zip(rows, prepared)]
        indices = [targets[0]["canonical"][0], next(i for i in targets[1]["execution"] if i not in targets[1]["canonical"])]
        logits = []
        for p, i in zip(prepared, indices):
            x = torch.full((len(p["plans"]),), -30.); x[i] = 30.; logits.append(x.requires_grad_())
        pair = {"original": a, "mutation": b, "relation": {"kind": "value", "ratio": "3", "after_digits": "75"}}
        legacy = consistency_loss(logits, prepared, [pair])
        quotient = consistency_loss(logits, [loss_view(p, t) for p, t in zip(prepared, targets)], [pair])
        self.assertTrue(all(float(x) > .69 for x in legacy))
        self.assertTrue(all(abs(float(x)) < 1e-7 for x in quotient))
        sum(quotient).backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in logits))

    def test_saved_score_statistics_equal_tensor_marginal_ce(self):
        import torch

        from frontend.editor.model import text_loss
        a, b = example(), example("7.5", 750000, "mutation")
        targets, preds, logits = {}, [], []
        for r in (a, b):
            choices = plans(r["text"], "hi"); t = supervision(r, choices); targets[r["id"]] = t
            x = torch.arange(len(choices), dtype=torch.float64) - 1000.; logits.append(x)
            preds.append({"id": r["id"], "logits": x.tolist(), "pick": int(x.argmax())})
        value = positive_statistics([{"original": a, "mutation": b}], preds, targets)
        expected = text_loss(logits, [targets[r["id"]]["execution"] for r in (a, b)])
        self.assertAlmostEqual(value["mean_positive_set_nll"], float(expected), places=10)


if __name__ == "__main__":
    unittest.main()
