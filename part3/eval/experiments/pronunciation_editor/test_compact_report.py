import unittest
from copy import deepcopy
from unittest.mock import patch

from frontend.editor.facts import fact
from frontend.experiments.pronunciation_editor.compact_basis import ARMS, COUNTS
from frontend.experiments.pronunciation_editor.program_choice import request

from .compact_report import compare_row, reference_gate, summarize, totals
from .report import prediction


def example(identity="example"):
    row = {"id": identity, "text": "Count 2 units.", "lang": "en", "kind": "quantity", "format": "plain",
               "target_operation": "QUANTITY", "target_span": [6, 7], "target_fact": fact("quantity", 2)}
    choices = request(row)["legal_plans"]
    pick = next(i for i, p in enumerate(choices) if p["operation"] == "QUANTITY")
    logits = [4. if i == pick else float(i) / 4 for i in range(len(choices))]
    original = dict(prediction(row, choices[pick]), pick=pick, logits=logits)
    compact = dict(original, logits=[x + 16 for x in logits])
    return row, {"id": identity, "original": original, "compact": compact,
                     "copy_index": next(i for i, p in enumerate(choices) if p["operation"] == "COPY")}


class CompactReportTests(unittest.TestCase):
    def test_common_shift_is_accepted_and_actual_program_is_reexecuted(self):
        row, item = example()
        result = compare_row(row, item)
        self.assertEqual(result["max_absolute_logit_difference"], 16.)
        self.assertEqual(result["max_relative_logit_difference"], 0.)
        self.assertEqual(result["max_probability_difference"], 0.)
        self.assertTrue(totals([result])["admitted"])
        self.assertEqual(result["spoken_changed"], 0)
        bad = deepcopy(item); bad["compact"]["spoken"] = "invented text"
        with self.assertRaises(ValueError): compare_row(row, bad)

    def test_small_unchanged_argmax_drift_can_still_fail_and_nonfinite_scores_are_invalid(self):
        row, item = example()
        item["compact"]["logits"][item["copy_index"]] += .002
        result = compare_row(row, item)
        self.assertEqual(result["choices_changed"], 0)
        self.assertFalse(totals([result])["admitted"])
        for value in (float("nan"), float("inf")):
            bad = deepcopy(item); bad["compact"]["logits"][0] = value
            with self.assertRaises(ValueError): compare_row(row, bad)
        bad = deepcopy(item); bad["copy_index"] = 100
        with self.assertRaises(ValueError): compare_row(row, bad)

    def test_missing_arm_cohort_or_row_cannot_admit_a_favorable_subset(self):
        cohorts, comparisons, originals, refs = {}, {a: {} for a in ARMS}, {a: {} for a in ARMS}, {a: {} for a in ARMS}
        for name in COUNTS:
            row, item = example(name)
            cohorts[name] = [row]
            for arm in ARMS:
                comparisons[arm][name] = [deepcopy(item)]
                originals[arm][name] = [deepcopy(item["original"])]
                if not name.endswith("_train"):
                    refs[arm][name] = [deepcopy(item["original"])]
        with patch("eval.experiments.pronunciation_editor.compact_report.COUNTS", {k: 1 for k in COUNTS}):
            result, failures = summarize(cohorts, comparisons)
            self.assertTrue(result["admission"]); self.assertEqual(failures, [])
            self.assertTrue(reference_gate(refs, originals)["all_checks_pass"])
            bad = deepcopy(comparisons); bad.pop(ARMS[-1])
            with self.assertRaises(ValueError): summarize(cohorts, bad)
            bad = deepcopy(comparisons); bad[ARMS[0]].pop("exposed_context")
            with self.assertRaises(ValueError): summarize(cohorts, bad)
            bad = deepcopy(comparisons); bad[ARMS[0]]["old_numeric_train"] = []
            with self.assertRaises(ValueError): summarize(cohorts, bad)
            bad = deepcopy(originals); bad[ARMS[0]]["exposed_context"][0]["logits"][0] += 1e-7
            with self.assertRaises(ValueError): reference_gate(refs, bad)
        self.assertEqual(sum(COUNTS.values()) * len(ARMS), 35280)

    def test_actual_changed_edit_is_reported_instead_of_using_the_old_choice(self):
        row, item = example()
        copy = item["copy_index"]
        choices = request(row)["legal_plans"]
        logits = [20. if i == copy else 0. for i in range(len(choices))]
        item["compact"] = dict(prediction(row, choices[copy]), pick=copy, logits=logits)
        result = compare_row(row, item)
        self.assertEqual(result["choices_changed"], 1)
        self.assertEqual(result["facts_changed"], 1)
        self.assertEqual(result["spoken_changed"], 1)
        self.assertEqual(result["original_complete_edit"], 1)
        self.assertEqual(result["compact_complete_edit"], 0)
        self.assertFalse(totals([result])["admitted"])


if __name__ == "__main__":
    unittest.main()
