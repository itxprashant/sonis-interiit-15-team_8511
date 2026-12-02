import unittest
from copy import deepcopy

from frontend.editor.facts import fact, plans
from frontend.experiments.pronunciation_editor.program_source_transfer import (
    development_gate,
)

from .report import prediction
from .source_report import NAMES, exposed_cohort


class SourceReportTests(unittest.TestCase):
    def example(self):
        rows, full, partial = [], [], []
        for n in (2, 3):
            text = f"Count {n}.5 हजार."
            row = {"id": str(n), "text": text, "lang": "hi", "kind": "quantity", "format": "native_scale",
                "family_id": "f", "format_block": "hi:native_scale", "target_operation": "QUANTITY",
                "target_span": [text.index(str(n)), text.index("हजार") + len("हजार")],
                "target_fact": fact("quantity", (n * 10 + 5) * 100)}
            choices = plans(text, "hi")
            rows.append(row)
            full.append(prediction(row, next(p for p in choices if p["operation"] == "QUANTITY" and p["scale"] == 1000)))
            partial.append(prediction(row, next(p for p in choices if p["operation"] == "QUANTITY" and p["scale"] == 1)))
        pairs = [{"original": rows[0], "mutation": rows[1], "relation": {"kind": "value", "ratio": "7/5"}}]
        values = {name: deepcopy(full) for name in (*NAMES, "group_augmentation", "frozen_prefix")}
        values["source_augmentation"] = partial
        return pairs, values

    def test_execution_equivalence_is_positive_evidence_without_rewriting_program_accuracy(self):
        pairs, values = self.example()
        result, complete, evidence, errors = exposed_cohort("exposed_numeric", pairs, values)
        self.assertEqual(result["reports"]["source_augmentation"]["slices"]["all"]["complete_edit"], 0)
        self.assertEqual(result["execution_equivalence"]["source_augmentation"]["verified_execution_union"], 2)
        name = "source_augmentation_minus_wide_augmentation"
        self.assertEqual(result["contrasts"][name]["delta"], -1.)
        self.assertEqual(result["execution_union_contrasts"][name]["families"]["delta"], 0.)
        self.assertEqual(len(evidence), 4)  # raw and identical shared-fix policies
        self.assertEqual(len(errors), 2)  # retained as incomplete programs
        self.assertEqual(complete["source_augmentation"], values["source_augmentation"])

    def test_missing_rows_and_forged_program_flags_are_rejected(self):
        pairs, values = self.example()
        values["wide_augmentation"] = values["wide_augmentation"][:1]
        with self.assertRaises(ValueError):
            exposed_cohort("exposed_numeric", pairs, values)
        pairs, values = self.example()
        values["source_augmentation"][0]["complete_edit"] = True
        with self.assertRaises(ValueError):
            exposed_cohort("exposed_numeric", pairs, values)

    def test_family_gain_cannot_override_a_failed_structural_or_numerical_gate(self):
        contrasts = ("source_augmentation_minus_wide_augmentation", "source_augmentation_minus_group_augmentation",
                     "source_consistency_minus_source_augmentation")
        result = {"exposed_context": {"contrasts": {n: {"ci95": [.01, .1]} for n in contrasts},
            "source_block_contrasts": {n: {k: {"ci95": [.01, .1]} for k in ("language_blocks", "structural_blocks")}
                                    for n in contrasts}}, "exposed_numeric": {"execution_equivalence": {
            n + suffix: {"verified_execution_union": 720} for n in ("source_augmentation", "wide_augmentation", "group_augmentation")
            for suffix in ("", "_fixes")}}}
        self.assertTrue(development_gate(result)["pass_for_separately_frozen_fresh_test"])
        broken = deepcopy(result)
        broken["exposed_context"]["source_block_contrasts"][contrasts[0]]["structural_blocks"]["ci95"][0] = -.01
        self.assertFalse(development_gate(broken)["pass_for_separately_frozen_fresh_test"])
        result["exposed_numeric"]["execution_equivalence"]["source_augmentation_fixes"]["verified_execution_union"] = 719
        self.assertFalse(development_gate(result)["pass_for_separately_frozen_fresh_test"])
