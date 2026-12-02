import unittest
from copy import deepcopy

from .execution_training_audit import check_history


class ExecutionTrainingAuditTests(unittest.TestCase):
    def example(self):
        def record(step, canonical, positive):
            reports = {t: {"slices": {"all": {"n": 2, "complete_edit": canonical, "accuracy": canonical / 2}}}
                       for t in ("numeric", "context")}
            accepted = {t: {"n": 2, "verified_execution_union": positive, "accuracy": positive / 2,
                               "mean_positive_set_nll": .2} for t in reports}
            return {"step": step, "macro_accuracy": positive / 2, "canonical_macro_accuracy": canonical / 2,
                        "validation": reports, "positive_validation": accepted}
        history = [record(0, 1, 1), record(10, 0, 2), record(20, 1, 2),
            {"step": 30, "mean_losses": [1., 1., 0., 0.], "loss_names": ["total", "edit_CE", "fact_JS", "operation_JS"]},
            record(30, 1, 2)]
        selected = history[1]
        best = {"step": 10, "macro_accuracy": 1., "canonical_macro_accuracy": 0.,
                    "reports": selected["validation"], "positive_reports": selected["positive_validation"]}
        cfg = {"steps": 30, "eval_every": 10, "consistency_weight": 0.}
        return history, best, cfg, history[0]["validation"], selected["validation"], selected["positive_validation"]

    def test_positive_union_selects_earliest_valid_alternative_even_with_lower_program_score(self):
        check_history(*self.example())
        args = list(self.example()); args[1] = dict(args[1], step=20)
        with self.assertRaises(ValueError): check_history(*args)

    def test_canonical_only_selection_or_missing_checkpoint_rejected(self):
        args = list(self.example()); args[0] = deepcopy(args[0]); args[0][1]["macro_accuracy"] = 0.
        with self.assertRaises(ValueError): check_history(*args)
        args = list(self.example()); args[0].pop(2)
        with self.assertRaises(ValueError): check_history(*args)

    def test_missing_or_inconsistent_loss_component_rejected(self):
        args = list(self.example()); args[0][3]["mean_losses"] = [1., .5, 0., 0.]
        with self.assertRaises(ValueError): check_history(*args)


if __name__ == "__main__":
    unittest.main()
