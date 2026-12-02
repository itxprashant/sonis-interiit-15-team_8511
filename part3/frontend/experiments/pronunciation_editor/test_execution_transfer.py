import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from eval.experiments.pronunciation_editor.execution_transfer_report import (
    COHORTS,
    EXPOSED_SHA,
    POLICY,
    REFERENCES,
    check_inventory,
    check_mode,
    open_exposed,
    verify_gate,
)
from frontend.editor.facts import OPERATIONS, fact
from frontend.editor.group_program import build

from .execution_targets import ARMS
from .program_choice import request
from .program_execution_transfer import predict

try:
    import torch
except ImportError:
    torch = None


class ExecutionTransferContractTests(unittest.TestCase):
    def gate(self):
        return {"policy": POLICY, "training_bundle_sha256": "frozen", "all_checks_pass": True,
            "exposed_data_read": False, "descriptors_identical": True,
            "tensors": {"rows": 2160, "feature_maximum_differences": {"hidden": 0., "logits": 0.}},
            "heads": {name: {task: {"rows": n, "picks_identical": True, "maximum_logit_difference": 0., "tolerance": 0.}
                for task, n in (("numeric", 720), ("context", 1440))} for name in ("frozen_prefix", *ARMS)}}

    def test_missing_arms_partial_cohorts_or_small_replay_drift_cannot_admit_transfer(self):
        verify_gate(self.gate(), "frozen")
        for change in (lambda g: g["heads"].pop("execution_consistency_legacy"),
                       lambda g: g["heads"]["canonical_original"]["context"].update(rows=720),
                       lambda g: g["tensors"]["feature_maximum_differences"].update(hidden=1e-7),
                       lambda g: g["heads"]["execution_original"]["numeric"].update(maximum_logit_difference=1e-7)):
            gate = self.gate(); change(gate)
            with self.assertRaises(ValueError): verify_gate(gate, "frozen")
        with self.assertRaises(ValueError): verify_gate(self.gate(), "different_freeze")

    def test_invalid_gate_or_manifest_is_rejected_before_exposed_source_access(self):
        gate = self.gate(); gate["descriptors_identical"] = False
        with patch("eval.experiments.pronunciation_editor.execution_transfer_report.sha") as digest:
            with self.assertRaises(ValueError): open_exposed(Path("unused"), EXPOSED_SHA, gate, "frozen")
            digest.assert_not_called()
        with patch("eval.experiments.pronunciation_editor.execution_transfer_report.load_prepared") as load:
            with self.assertRaises(ValueError): open_exposed(Path("unused"), "wrong_manifest", self.gate(), "frozen")
            load.assert_not_called()

    def test_validation_only_cannot_accept_exposed_or_fresh_data_arguments(self):
        check_mode(True, None, None)
        check_mode(False, Path("exposed"), EXPOSED_SHA)
        for args in ((True, Path("exposed"), EXPOSED_SHA), (True, None, EXPOSED_SHA),
                     (False, None, EXPOSED_SHA), (False, Path("fresh"), "different_manifest")):
            with self.assertRaises(ValueError): check_mode(*args)

    def test_report_inventory_cannot_drop_an_arm_fixed_policy_or_whole_task(self):
        result = {"prediction_files": {f"comparison_predictions/{task}/{name}{suffix}.jsonl": "hash"
            for task in COHORTS for name in set(REFERENCES).union(ARMS) for suffix in ("", "_fixes")},
            "feature_manifests": {"validation": "v", "exposed": "e"}, "metrics": {"validation": {}, "exposed": {}},
            "tasks": {t: {} for t in COHORTS}}
        check_inventory(result)
        for key in ("prediction_files", "feature_manifests", "metrics", "tasks"):
            changed = deepcopy(result); changed[key].pop(next(iter(changed[key])))
            with self.assertRaises(ValueError): check_inventory(changed)


@unittest.skipUnless(torch is not None and torch.cuda.is_available(), "allocated CUDA required")
class ExecutionTransferTensorTests(unittest.TestCase):
    def test_every_arm_loads_its_own_frozen_head_and_executes_its_actual_choice(self):
        torch.manual_seed(4); torch.cuda.manual_seed_all(4)
        rows = []
        for n in (2, 3):
            text = f"Count {n} units."
            rows.append({"id": str(n), "text": text, "lang": "en", "kind": "quantity", "format": "plain",
                "target_operation": "QUANTITY", "target_span": [6, 7], "target_fact": fact("quantity", n)})
        tasks = {"numeric": {"validation": [{"id": "pair", "original": rows[0], "mutation": rows[1],
            "relation": {"kind": "value", "ratio": "3/2", "after_digits": "3"}}]}}
        prepared = [{"id": r["id"], "plans": request(r)["legal_plans"], "encoding_sha256": "bound"} for r in rows]
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); configs = {}
            for i, name in enumerate(ARMS):
                (run / name).mkdir()
                head = build(5120, rank=4)
                with torch.no_grad(): head.bias[OPERATIONS.index("QUANTITY" if i % 2 == 0 else "DIGITS")] = 5.
                torch.save(head.state_dict(), run / name / "head.pt")
                configs[name] = {"hidden_size": 5120, "rank": 4}
                del head
            features = {"hidden": torch.zeros(2, 5120, device="cuda"), "logits": torch.zeros(2, 10, device="cuda")}
            result, encoded, seconds = predict(run, configs, tasks, rows, prepared, features, run / "predictions")
            self.assertEqual(set(result), {"frozen_prefix", *ARMS}); self.assertGreater(seconds, 0.)
            self.assertEqual(len(encoded), 2)
            for i, name in enumerate(ARMS):
                expected = "QUANTITY" if i % 2 == 0 else "DIGITS"
                self.assertTrue(all(p["plan"]["operation"] == expected for p in result[name]["numeric"]))


if __name__ == "__main__":
    unittest.main()
