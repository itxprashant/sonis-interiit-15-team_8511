import unittest
from copy import deepcopy

from .compact_collect import ARCHIVE, RUN, SNAPSHOT, action


class CompactCollectionTests(unittest.TestCase):
    def test_only_one_exact_allocation_can_be_collected(self):
        job = {"run_id": RUN, "git_sha": SNAPSHOT, "code_archive_sha256": ARCHIVE,
                   "phase": "frozen_wide_head_rank7_compression_replay", "queue": "standard", "ngpus": 1,
                   "requested_seconds": 170, "state": "Q", "job_id": "allocated"}
        self.assertEqual(action(job), "wait")
        for field, value in (("run_id", "another"), ("git_sha", "different"), ("code_archive_sha256", "changed"),
                             ("state", "submitting"), ("job_id", None), ("requested_seconds", 180)):
            bad = deepcopy(job); bad[field] = value
            with self.assertRaises(ValueError): action(bad)
        job.update(state="F", exit_status=0)
        self.assertEqual(action(job), "collect")
        job["exit_status"] = 1
        self.assertEqual(action(job), "failed")
        job["poll_error"] = "connection interrupted"
        self.assertEqual(action(job), "wait")


if __name__ == "__main__":
    unittest.main()
