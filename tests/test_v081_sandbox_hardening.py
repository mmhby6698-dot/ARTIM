"""v0.8.1: fork/kill blocked, rlimits, output cap enforced while reading."""

import os
import sys
import unittest
from unittest import mock

from security.guard import _BLOCKED_PREFIXES
from security.sandbox import SecuritySandbox
from security.worker import apply_resource_limits

POSIX = os.name == "posix"


class GuardTests(unittest.TestCase):
    def test_fork_and_kill_events_are_on_the_blocklist(self):
        for event in ("os.fork", "os.forkpty", "os.kill", "os.killpg", "os.posix_spawn", "os.system"):
            self.assertTrue(
                any(event.startswith(prefix) for prefix in _BLOCKED_PREFIXES), event
            )

    @unittest.skipUnless(hasattr(os, "fork"), "os.fork is POSIX-only")
    def test_fork_is_blocked_in_the_worker(self):
        result = SecuritySandbox(timeout=5.0).probe("fork")
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked, result.error)
        self.assertIn("os.fork", result.error)

    def test_kill_is_blocked_in_the_worker(self):
        result = SecuritySandbox(timeout=5.0).probe("kill")
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked, result.error)
        self.assertIn("os.kill", result.error)

    def test_subprocess_probe_is_blocked_on_every_platform(self):
        result = SecuritySandbox(timeout=5.0).probe("subprocess")
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked, result.error)


class OutputCapTests(unittest.TestCase):
    def test_flood_is_cut_off_and_reported(self):
        sandbox = SecuritySandbox(timeout=10.0, max_output=50_000)
        result = sandbox.run_job({"command": "flood", "megabytes": 200})
        self.assertFalse(result.ok)
        self.assertFalse(result.timed_out)
        self.assertIn("output exceeded", result.error or "")
        # The 200 MB of output was never buffered or waited for.
        self.assertLess(result.duration_ms, 8000.0)

    def test_normal_output_is_unaffected(self):
        result = SecuritySandbox(timeout=5.0, max_output=50_000).run_job({"command": "alloc", "megabytes": 1})
        self.assertTrue(result.ok, result.error)


class ResourceLimitTests(unittest.TestCase):
    def test_apply_resource_limits_requests_the_expected_rlimits(self):
        # Never apply real limits to the test runner itself: patch setrlimit.
        if not POSIX:
            self.assertEqual(apply_resource_limits({"memory_mb": 64}), {})
            return
        import resource

        with mock.patch.object(resource, "setrlimit") as setrlimit:
            applied = apply_resource_limits({"memory_mb": 64, "cpu_seconds": 3})
        self.assertEqual(applied.get("RLIMIT_CORE"), 0)
        self.assertEqual(applied.get("RLIMIT_FSIZE"), 0)
        self.assertEqual(applied.get("RLIMIT_CPU"), 3)
        self.assertEqual(applied.get("RLIMIT_AS"), 64 * 1024 * 1024)
        self.assertTrue(setrlimit.called)

    def test_missing_resource_module_is_tolerated(self):
        with mock.patch.dict(sys.modules, {"resource": None}):
            self.assertEqual(apply_resource_limits({"memory_mb": 64}), {})

    @unittest.skipUnless(POSIX and sys.platform.startswith("linux"), "RLIMIT_AS is enforced on Linux")
    def test_memory_limit_stops_a_huge_allocation(self):
        sandbox = SecuritySandbox(timeout=10.0, memory_mb=256)
        result = sandbox.run_job({"command": "alloc", "megabytes": 2048})
        self.assertFalse(result.ok)
        self.assertIn("MemoryError", result.error or "")

    @unittest.skipUnless(POSIX and sys.platform.startswith("linux"), "RLIMIT_AS is enforced on Linux")
    def test_small_allocation_still_works_under_the_limit(self):
        result = SecuritySandbox(timeout=10.0, memory_mb=256).run_job({"command": "alloc", "megabytes": 16})
        self.assertTrue(result.ok, result.error)

    def test_normal_decisions_still_work_with_limits(self):
        from cognition.registry import create_architecture

        result = SecuritySandbox(timeout=5.0).decide(
            create_architecture("graph").to_dict(), {"nearest_resource_dist": 2.0, "energy": 100.0}
        )
        self.assertTrue(result.ok, result.error)


if __name__ == "__main__":
    unittest.main()
