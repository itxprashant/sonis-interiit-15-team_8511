import tempfile
import unittest
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

from frontend.editor.group_program import FEATURES, build

from .capacity_audit import row_basis, witness_inventory
from .compact_basis import TOLERANCE, certificate, compress, verify_descriptors

try:
    import torch
except ImportError:
    torch = None


def capacity():
    inventory, _ = witness_inventory()
    matrix = [list(v) for v in sorted(inventory)]
    copy = [1] + [0] * 10
    return {"feature_names": list(FEATURES), "unique_descriptors": matrix,
                "relative_to_copy_basis": row_basis([[a - b for a, b in zip(row, copy)] for row in matrix])}


class CompactBasisTests(unittest.TestCase):
    def test_projection_preserves_every_pairwise_score_despite_nonzero_common_shift(self):
        proof = certificate(capacity())
        weights = [(j + 1) ** 2 for j in range(11)]
        basis = [[Fraction(x) for x in row] for row in proof["basis"]]
        projected = [sum(x * w for x, w in zip(row, weights)) for row in basis]
        recovered = [sum(x * w for x, w in zip(row, projected)) for row in proof["injection"]]
        original = [sum(x * w for x, w in zip(d, weights)) for d in proof["inventory"]]
        compact = [sum(x * w for x, w in zip(d, recovered)) for d in proof["inventory"]]
        shifts = {a - b for a, b in zip(original, compact)}
        self.assertEqual(len(shifts), 1)
        self.assertNotEqual(shifts, {0})
        for i in range(len(original)):
            for j in range(len(original)):
                self.assertEqual(original[i] - original[j], compact[i] - compact[j])

    def test_new_descriptor_changed_basis_or_changed_inventory_cannot_use_certificate(self):
        spec = capacity(); proof = certificate(spec)
        changed = deepcopy(proof); changed["basis"][0][0] = "2"
        with self.assertRaises(ValueError): verify_descriptors(proof["inventory"], changed)
        new = proof["inventory"][0][:]; new[5] = 1
        with self.assertRaises(ValueError): verify_descriptors([new], proof)
        spec["unique_descriptors"].pop()
        with self.assertRaises(ValueError): certificate(spec)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "allocated CUDA required")
class CompactTensorTests(unittest.TestCase):
    def test_nonzero_wide_checkpoint_compresses_reloads_and_preserves_relative_scores(self):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        proof = certificate(capacity())
        wide = build(5120, rank=256).eval()
        with torch.no_grad():
            wide.down.weight.copy_(torch.sin(torch.arange(256 * 5120, device="cuda").float()).reshape(256, 5120) / 256)
            wide.up.weight.copy_(torch.cos(torch.arange(11 * 256, device="cuda").float()).reshape(11, 256) / 16)
            wide.bias.copy_(torch.linspace(-.2, .3, 11, device="cuda"))
        original_state = {k: v.detach().clone() for k, v in wide.state_dict().items()}
        hidden = torch.cos(torch.arange(128 * 5120, device="cuda").float() / 123).reshape(128, 5120)
        vectors = torch.tensor(proof["inventory"], dtype=torch.float32, device="cuda").expand(128, -1, -1)
        logits = torch.sin(torch.arange(128 * 9, device="cuda").float()).reshape(128, 9)
        compressed = compress(wide.state_dict(), proof)
        self.assertTrue(all(torch.equal(wide.state_dict()[k], v) for k, v in original_state.items()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "head.pt"
            torch.save({k: v.cpu() for k, v in compressed.items()}, path)
            restored = torch.load(path, map_location="cuda", weights_only=True)
            compact = build(5120, rank=7).eval()
            compact.load_state_dict(restored)
        with torch.inference_mode():
            before, after = wide(hidden, logits, vectors), compact(hidden, logits, vectors)
        copy = proof["inventory"].index(proof["copy_descriptor"])
        difference = (before - before[:, copy:copy + 1]) - (after - after[:, copy:copy + 1])
        self.assertLess(float(difference.abs().max()), TOLERANCE)
        self.assertTrue(torch.equal(before.argmax(-1), after.argmax(-1)))
        self.assertGreater(float((before - after).abs().max()), 1e-4)
        self.assertTrue(torch.equal(restored["bias"], original_state["bias"]))
        self.assertEqual(sum(p.numel() for p in compact.parameters()), 35928)

    def test_partial_nonfinite_or_wrong_precision_checkpoint_is_rejected(self):
        proof = certificate(capacity())
        state = build(5120, rank=256).state_dict()
        partial = dict(state); partial.pop("bias")
        with self.assertRaises(ValueError): compress(partial, proof)
        with self.assertRaises(ValueError): compress({k: v.double() for k, v in state.items()}, proof)
        state["bias"][0] = float("nan")
        with self.assertRaises(ValueError): compress(state, proof)


if __name__ == "__main__":
    unittest.main()
