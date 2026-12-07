import os
import unittest

from cognition.registry import create_architecture
from security.sandbox import SecuritySandbox


class SecuritySandboxTests(unittest.TestCase):
    def setUp(self):
        self.sandbox = SecuritySandbox(timeout=3.0)

    def test_isolated_decision_returns_an_action(self):
        architecture = create_architecture("graph").to_dict()
        result = self.sandbox.decide(architecture, {"nearest_resource_dist": 2.0, "energy": 100.0})
        self.assertTrue(result.ok, result.error)
        self.assertEqual(result.data["arch_type"], "graph")
        self.assertEqual(len(result.data["action"]), 2)

    def test_filesystem_is_blocked(self):
        result = self.sandbox.probe("open")
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)
        self.assertIn("SecurityViolation", result.error or "")

    def test_process_creation_is_blocked(self):
        for kind in ("os", "subprocess"):
            result = self.sandbox.probe(kind)
            self.assertFalse(result.ok, kind)
            self.assertTrue(result.blocked, kind)

    def test_network_is_blocked(self):
        result = self.sandbox.probe("socket")
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)

    def test_native_libraries_are_blocked(self):
        result = self.sandbox.probe("ctypes")
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)

    def test_dynamic_imports_are_blocked(self):
        result = self.sandbox.probe("import")
        self.assertFalse(result.ok)
        self.assertTrue(result.blocked)

    def test_working_directory_is_temporary(self):
        result = self.sandbox.probe("cwd")
        self.assertTrue(result.ok, result.error)
        cwd = result.data["cwd"]
        self.assertNotEqual(os.path.abspath(cwd), os.path.abspath(result.data["root"]))
        self.assertFalse(os.path.exists(cwd))

    def test_hang_is_stopped_by_timeout(self):
        sandbox = SecuritySandbox(timeout=0.4)
        result = sandbox.run_job({"command": "sleep", "seconds": 3})
        self.assertTrue(result.timed_out)
        self.assertFalse(result.ok)
        self.assertLess(result.duration_ms, 2500.0)

    def test_crash_is_contained(self):
        result = self.sandbox.run_job({"command": "crash"})
        self.assertFalse(result.ok)
        self.assertFalse(result.timed_out)
        self.assertIn("RuntimeError", result.error or "")
        follow_up = self.sandbox.decide(create_architecture("reflex").to_dict(), {"nearest_resource_dist": 1.0})
        self.assertTrue(follow_up.ok)

    def test_unknown_command_is_reported(self):
        result = self.sandbox.run_job({"command": "nope"})
        self.assertFalse(result.ok)
        self.assertIn("unknown worker command", result.error or "")


if __name__ == "__main__":
    unittest.main()
