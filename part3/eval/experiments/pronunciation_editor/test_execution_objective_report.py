import unittest
from copy import deepcopy

from frontend.editor.facts import fact
from frontend.experiments.pronunciation_editor.execution_targets import (
    ARMS,
    supervision,
)
from frontend.experiments.pronunciation_editor.program_choice import request

from .execution_objective_report import cohort
from .execution_target_audit import audit_pairs
from .report import prediction


class ExecutionObjectiveReportTests(unittest.TestCase):
    def example(self):
        rows, full, partial = [], [], []
        for value, total in (("2.5", 250000), ("7.5", 750000)):
            text = f"Pay {value} लाख रुपये."
            row = {"id": value, "text": text, "lang": "hi", "kind": "money", "format": "native_currency_after",
                "family_id": "pair", "target_operation": "MONEY", "target_span": [4, len(text) - 1],
                "target_fact": fact("money", total, currency="INR")}
            choices = request(row)["legal_plans"]; target = supervision(row, choices)
            for output, pick in ((full, target["canonical"][0]),
                    (partial, next(i for i in target["execution"] if i not in target["canonical"]))):
                logits = [-2.] * len(choices); logits[pick] = 2.
                output.append(dict(prediction(row, choices[pick]), pick=pick, logits=logits))
            rows.append(row)
        pairs = [{"id": "pair", "original": rows[0], "mutation": rows[1],
                      "relation": {"kind": "value", "ratio": "3", "after_digits": "75"}}]
        values = {name: deepcopy(full) for name in ARMS}
        values["execution_augmentation"] = partial
        return pairs, values

    def test_accepted_different_operations_do_not_become_canonical_program_successes(self):
        pairs, values = self.example()
        result, actual, evidence, errors = cohort("numeric", pairs, values)
        name = "execution_augmentation"
        self.assertEqual(result["reports"][name]["slices"]["all"]["complete_edit"], 0)
        self.assertEqual(result["execution_equivalence"][name]["verified_execution_union"], 2)
        self.assertEqual(result["positive_score_statistics"][name]["verified_execution_union"], 2)
        delta = result["execution_union_contrasts"][name + "_minus_canonical_augmentation"]
        self.assertTrue(all(x["delta"] == 0 for x in delta.values()))
        self.assertEqual(actual[name], values[name]); self.assertEqual(len(errors), 2)
        self.assertEqual(len([e for e in evidence if e["policy"] == name]), 2)

    def test_missing_arms_missing_rows_and_misaligned_logits_rejected(self):
        pairs, values = self.example(); values.pop("execution_consistency_legacy")
        with self.assertRaises(ValueError): cohort("numeric", pairs, values)
        pairs, values = self.example(); values["canonical_original"].pop()
        with self.assertRaises(ValueError): cohort("numeric", pairs, values)
        pairs, values = self.example(); values["canonical_original"][0]["pick"] = -1
        with self.assertRaises(ValueError): cohort("numeric", pairs, values)

    def test_conflict_audit_retains_unverified_consistent_solutions(self):
        pairs, _ = self.example()
        counts, details, targets = audit_pairs(pairs)
        self.assertGreater(counts["legacy_positive_any_conflicts"], 0)
        self.assertEqual(counts["quotient_positive_any_conflicts"], 0)
        self.assertGreater(counts["outside_positive_both_zero_combinations"], 0)
        self.assertEqual(counts["outside_positive_both_zero_combinations"],
                         counts["quotient_outside_positive_both_zero_combinations"])
        self.assertEqual(len(details), 1); self.assertEqual(len(targets), 2)


if __name__ == "__main__":
    unittest.main()
