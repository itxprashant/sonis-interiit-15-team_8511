import unittest
from fractions import Fraction

from .capacity_audit import row_basis, witness_inventory


class CapacityAuditTests(unittest.TestCase):
    def test_exact_rank_retains_small_independent_directions_and_rejects_ragged_input(self):
        matrix = [[1, 1], [1, 1 + Fraction(1, 10**20)], [2, 2]]
        result = row_basis(matrix)
        self.assertEqual(result["rank"], 2)
        self.assertEqual(result["independent_rows"], [0, 1])
        self.assertEqual(result["rref"], [["1", "0"], ["0", "1"]])
        with self.assertRaises(ValueError): row_basis([[1, 2], [1]])
        self.assertEqual(row_basis([[0, 0], [0, 0]])["rank"], 0)

    def test_copy_subtraction_preserves_all_pairwise_descriptor_differences(self):
        observed, witnesses = witness_inventory()
        matrix = sorted(observed); copy = [1] + [0] * (len(matrix[0]) - 1)
        relative = [[a - b for a, b in zip(row, copy)] for row in matrix]
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                self.assertEqual([a - b for a, b in zip(matrix[i], matrix[j])],
                                 [a - b for a, b in zip(relative[i], relative[j])])
        self.assertEqual({w["lang"] for w in witnesses}, {"en", "hi", "ta"})
        basis = row_basis(relative)
        subset = [relative[i] for i in basis["independent_rows"]]
        self.assertEqual(row_basis(subset)["rank"], basis["rank"])
        self.assertTrue(all(row_basis(subset + [v])["rank"] == basis["rank"] for v in relative))


if __name__ == "__main__":
    unittest.main()
