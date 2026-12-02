import copy
import unittest

from .source_cycle import (
    action,
    check_job,
    training_argv,
    transfer_argv,
    transfer_seconds,
)


class SourceCycleTests(unittest.TestCase):
    def test_failed_pending_or_ambiguous_training_cannot_launch_transfer(self):
        queued = {"state": "Q", "job_id": "1.cluster"}
        done = {"state": "F", "job_id": "1.cluster", "exit_status": 0}
        self.assertEqual(action(queued, None), "wait")
        self.assertEqual(action(dict(done, poll_error="temporary"), None), "wait")
        self.assertEqual(action(dict(done, exit_status=1), None), "failed_training")
        self.assertEqual(action(done, None), "audit_and_submit")
        self.assertEqual(action(done, dict(queued, job_id="2.cluster")), "wait")
        self.assertEqual(action(done, dict(done, job_id="2.cluster")), "finish")
        with self.assertRaises(ValueError):
            action(done, {"state": "submitting"})
        with self.assertRaises(ValueError):
            action(queued, dict(done, job_id="2.cluster"))

    def test_timing_needs_the_complete_measured_workload_and_never_uses_scores(self):
        result = {"pilot_only": False, "feature_metrics": {"rows": 10320, "seconds": 900.,
            "forward_checks": [{"rows": 8}] * 6}, "performance": {str(i): {"seconds": 20.} for i in range(6)}}
        seconds = transfer_seconds(1200., result)
        altered = copy.deepcopy(result)
        altered["tasks"] = {"context": {"accuracy": 0.}}
        self.assertEqual(seconds, transfer_seconds(1200., altered))
        self.assertEqual(seconds % 10, 0)
        for bad in (dict(result, pilot_only=True), dict(result, performance={}),
                    dict(result, feature_metrics=dict(result["feature_metrics"], rows=270))):
            with self.assertRaises(ValueError):
                transfer_seconds(1200., bad)
        with self.assertRaises(ValueError):
            transfer_seconds(1., result)

    def test_jobs_and_test_wrapped_transfer_are_bound_to_exact_inputs(self):
        argv = training_argv("/owned")
        job = {"command": argv, "phase": "source_token_and_wide_head_full", "queue": "standard", "ngpus": 1, "ncpus": 16}
        check_job(job, argv, job["phase"])
        bad = copy.deepcopy(job)
        bad["command"][-1] = "/other/output"
        with self.assertRaises(ValueError):
            check_job(bad, argv, job["phase"])
        transfer = transfer_argv("/owned", "backbone_full_v1", "a" * 64)
        self.assertIn("test_source_transfer", transfer[-1])
        self.assertIn("a" * 64, transfer[-1])
        self.assertNotEqual(transfer, transfer_argv("/owned", "backbone_full_v1", "b" * 64))
