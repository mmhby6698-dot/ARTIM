import unittest

from evaluation.benchmark import run_rule_discovery, run_social_task, run_task
from cognition.registry import create_architecture


class RuleDiscoveryTests(unittest.TestCase):
    def test_adaptive_learns_hidden_rule(self):
        result = run_rule_discovery("adaptive", seed=7)
        self.assertTrue(result["success"], result)
        self.assertGreaterEqual(result["late_accuracy"], 0.8)

    def test_graph_does_not_discover_rule(self):
        result = run_rule_discovery("graph", seed=7)
        self.assertLess(result["late_accuracy"], 0.8)

    def test_run_task_dispatch(self):
        result = run_task("adaptive", "rule_discovery", seed=3)
        self.assertEqual(result["task"], "rule_discovery")
        self.assertIn("late_accuracy", result)

    def test_serialization_roundtrip(self):
        architecture = create_architecture("adaptive")
        architecture.observe({"cue": 1.0})
        architecture.decide()
        architecture.learn({"reward": 1.0})
        restored = type(architecture).from_dict(architecture.to_dict())
        self.assertEqual(restored.table, architecture.table)


class SocialTaskTests(unittest.TestCase):
    def test_reflex_both_survive(self):
        result = run_social_task("reflex", seed=11)
        self.assertTrue(result["both_alive"], result)
        self.assertGreaterEqual(result["eaten"], 4)

    def test_run_task_dispatch(self):
        result = run_task("reflex", "social", seed=11)
        self.assertEqual(result["task"], "social")
        self.assertIn("both_alive", result)

    def test_every_task_produces_measured_run(self):
        from evaluation.benchmark import TASK_SPECS
        for task in TASK_SPECS:
            with self.subTest(task=task):
                result = run_task("reflex", task, seed=1)
                self.assertGreater(result["memory_bytes"], 0)
                self.assertGreater(result["survival_ticks"], 0)


if __name__ == "__main__":
    unittest.main()
