import unittest

from cognition.lab import compare_architectures, run_arch_type, run_architecture
from cognition.registry import create_architecture


class LabTests(unittest.TestCase):
    def test_runs_are_deterministic_per_seed(self):
        first = run_arch_type("rule_table", ticks=40, seed=3)
        second = run_arch_type("rule_table", ticks=40, seed=3)
        self.assertEqual(first["energy_delta"], second["energy_delta"])
        self.assertEqual(first["survival_ticks"], second["survival_ticks"])
        self.assertEqual(first["consumed_resources"], second["consumed_resources"])

    def test_report_contains_outcome_and_cost(self):
        result = run_arch_type("reflex", ticks=20, seed=0)
        for key in (
            "arch_type",
            "survival_ticks",
            "energy_delta",
            "consumed_resources",
            "components",
            "connections",
            "serialized_bytes",
            "work_units",
            "wall_ms",
        ):
            self.assertIn(key, result)
        self.assertEqual(result["arch_type"], "reflex")

    def test_every_builtin_architecture_runs(self):
        for arch_type in ("graph", "rule_table", "state_machine", "reflex"):
            result = run_arch_type(arch_type, ticks=15, seed=0)
            self.assertEqual(result["arch_type"], arch_type)
            self.assertGreaterEqual(result["survival_ticks"], 1)

    def test_custom_architecture_can_be_compared(self):
        def factory():
            return create_architecture("test_constant")

        result = run_architecture(factory, ticks=10, seed=0)
        self.assertEqual(result["arch_type"], "test_constant")
        self.assertGreater(result["distance"], 0.0)

    def test_compare_averages_over_seeds(self):
        results = compare_architectures(["graph", "reflex"], ticks=25, seeds=(0, 1))
        self.assertEqual([entry["arch_type"] for entry in results], ["graph", "reflex"])
        for entry in results:
            self.assertEqual(entry["runs"], 2)
            self.assertEqual(len(entry["per_seed"]), 2)
            self.assertIn("avg_serialized_bytes", entry)


if __name__ == "__main__":
    unittest.main()
