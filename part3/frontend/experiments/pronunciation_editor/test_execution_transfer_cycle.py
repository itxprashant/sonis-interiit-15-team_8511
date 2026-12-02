import unittest

from .execution_targets import ARMS
from .execution_transfer_cycle import action, transfer_argv, transfer_seconds


class ExecutionTransferCycleTests(unittest.TestCase):
    def test_waits_for_complete_training_collection_without_an_accuracy_gate(self):
        active = {"terminal": False, "status": "waiting_Q"}
        done = {"terminal": True, "status": "full_complete_needs_review"}
        self.assertEqual(action(None, None, active), "wait")
        training = {"state": "F", "job_id": "1", "exit_status": 0}
        self.assertEqual(action(training, None, active), "wait")
        self.assertEqual(action(training, None, done), "audit_and_submit")
        self.assertEqual(action(training, {"state": "Q", "job_id": "2"}, done), "wait")
        self.assertEqual(action(training, {"state": "F", "job_id": "2", "exit_status": 0}, done), "finish")

    def test_failure_and_ambiguous_submission_never_admit_a_replacement(self):
        done = {"terminal": True, "status": "full_complete_needs_review"}
        training = {"state": "F", "job_id": "1", "exit_status": 0}
        with self.assertRaises(ValueError): action(training, {"state": "submitting"}, done)
        with self.assertRaises(ValueError): action(None, {"state": "Q", "job_id": "2"}, done)
        self.assertEqual(action(dict(training, exit_status=1), None, done), "failed_training")
        self.assertEqual(action(training, None, {"terminal": True, "error": "audit failed"}), "failed_training_audit")
        self.assertEqual(action(training, {"state": "F", "job_id": "2", "exit_status": 1}, done), "failed_transfer")

    def test_measured_request_retains_all_arms_and_exact_transfer_only_recipe(self):
        result = {"pilot_only": False, "performance": {n: {"seconds": 1.} for n in ARMS}}
        self.assertEqual(transfer_seconds(546, 67, result), 760)
        with self.assertRaises(ValueError): transfer_seconds(546, 7, result)
        with self.assertRaises(ValueError): transfer_seconds(546, 67, dict(result, pilot_only=True))
        argv = transfer_argv("/owned", "backbone_full_v1")
        self.assertEqual(argv[:2], ["{python}", "-c"])
        self.assertIn("test_execution_transfer", argv[2])
        self.assertIn("program_execution_transfer", argv[2])
        self.assertNotIn("--compat", argv[2]); self.assertNotIn("--confirmation-dir", argv[2])


if __name__ == "__main__":
    unittest.main()
