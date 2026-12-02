import unittest

from .execution_cycle import action, full_argv, full_seconds
from .execution_targets import ARMS


class ExecutionCycleTests(unittest.TestCase):
    def test_runtime_success_advances_without_accuracy_selection(self):
        pilot = {"state": "R", "job_id": "1"}
        self.assertEqual(action(pilot, None), "wait")
        pilot.update(state="F", exit_status=0)
        self.assertEqual(action(pilot, None), "audit_and_submit")
        self.assertEqual(action(pilot, {"state": "Q", "job_id": "2"}), "wait")
        self.assertEqual(action(pilot, {"state": "F", "job_id": "2", "exit_status": 0}), "finish")
        pilot["exit_status"] = 1
        self.assertEqual(action(pilot, None), "failed_pilot")

    def test_ambiguous_submission_and_failed_prerequisite_cannot_advance(self):
        with self.assertRaises(ValueError): action({"state": "submitting"}, None)
        with self.assertRaises(ValueError):
            action({"state": "F", "job_id": "1", "exit_status": 1}, {"state": "Q", "job_id": "2"})
        self.assertEqual(action({"state": "F", "job_id": "1", "exit_status": 0, "poll_error": "transport"}, None), "wait")

    def test_measured_request_and_full_recipe(self):
        result = {"pilot_only": True, "performance": {n: {"seconds": 1.} for n in ARMS}}
        self.assertEqual(full_seconds(60, result), 610)
        with self.assertRaises(ValueError): full_seconds(6, result)
        argv = full_argv("/owned")
        self.assertNotIn("--compat", argv)
        self.assertNotIn("--confirmation-dir", argv)
        self.assertEqual(argv[-1], "{out}")


if __name__ == "__main__":
    unittest.main()
