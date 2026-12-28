"""Verify opt-in timing without starting a distributed runtime."""

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation import switch_profile as profile
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSwitchProfile(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.scheduler = SimpleNamespace(
            disaggregation_mode=SimpleNamespace(value="decode")
        )
        self.request = SimpleNamespace(prepare_only=False, new_role="prefill")
        env = patch.dict(os.environ, SGLANG_PD_SWITCH_PROFILE_DIR=folder.name)
        env.start()
        self.addCleanup(env.stop)

    def test_exclusive_times_and_regions(self):
        @profile.profile_switch(lambda: 2)
        def handle(scheduler, recv_req):
            with profile.timed("outer"):
                for _ in range(2):
                    with profile.timed("inner"):
                        pass
            old = [(987654321, 8), (4000, 4)]
            profile.record_regions("deregister", old)
            profile.record_regions("deregister", [(5000, 2)], -1)
            profile.record_regions("register", [(987654321, 8), (4000, 2), (5000, 2)])
            return SimpleNamespace(success=True)

        with patch.object(
            profile.time, "perf_counter_ns", side_effect=[0, 5, 8, 11, 12, 17, 23, 30]
        ):
            self.assertTrue(handle(self.scheduler, self.request).success)
        (file,) = self.directory.iterdir()
        self.assertEqual(file.suffix, ".json")
        self.assertNotIn("987654321", file.read_text())
        result = json.loads(file.read_text())
        self.assertEqual(result["rank"], 2)
        self.assertTrue(result["success"])
        self.assertFalse(result["prepare"])
        self.assertEqual(
            (result["old_role"], result["new_role"]), ("decode", "prefill")
        )
        functions = result["functions"]
        self.assertEqual(functions["inner"], {"calls": 2, "self_ns": 8, "total_ns": 8})
        self.assertEqual(functions["outer"]["self_ns"], 10)
        self.assertEqual(functions["handle_pd_role_switch"]["self_ns"], 12)
        self.assertEqual(
            sum(s["self_ns"] for s in functions.values()),
            result["end_ns"] - result["start_ns"],
        )
        counts = result["counters"]
        self.assertEqual(counts["register_regions"], 3)
        self.assertEqual(counts["register_bytes"], 12)
        self.assertEqual(counts["deregister_bytes"], 14)
        self.assertEqual(counts["reregister_regions"], 1)
        self.assertEqual(counts["reregister_bytes"], 8)
        self.assertEqual(counts["deregister_failures"], 1)

    def test_prepare_exception_and_cleanup(self):
        @profile.profile_switch(lambda: 0)
        def handle(scheduler, recv_req):
            t = threading.Thread(target=profile.count, args=("other_thread",))
            t.start()
            t.join()
            with profile.timed("fails"):
                raise ValueError("private error")

        self.request.prepare_only = True
        with self.assertRaisesRegex(ValueError, "private error"):
            handle(self.scheduler, self.request)
        (file,) = self.directory.iterdir()
        self.assertNotIn("private error", file.read_text())
        result = json.loads(file.read_text())
        self.assertFalse(result["success"])
        self.assertTrue(result["prepare"])
        self.assertNotIn("other_thread", result["counters"])
        self.assertEqual(result["functions"]["fails"]["calls"], 1)
        self.assertIsNone(profile._current())

    def test_disabled_and_unwritable(self):
        calls = []

        @profile.profile_switch(lambda: 1)
        def handle(scheduler, recv_req):
            with profile.timed("call"):
                calls.append(1)
            return SimpleNamespace(success=True)

        with patch.dict(os.environ, SGLANG_PD_SWITCH_PROFILE_DIR=""):
            self.assertTrue(handle(self.scheduler, self.request).success)
        with patch.object(profile._Profile, "publish", side_effect=OSError()):
            self.assertTrue(handle(self.scheduler, self.request).success)
        self.assertEqual(len(calls), 2)
        self.assertFalse(list(self.directory.iterdir()))


if __name__ == "__main__":
    unittest.main()
