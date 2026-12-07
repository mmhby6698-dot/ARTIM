import unittest

from evaluation.benchmark import (
    TASK_SPECS,
    compare_architectures,
    evaluate_architecture,
    run_task,
)


class EvaluationTests(unittest.TestCase):
    def test_every_task_produces_measured_run(self):
        for task in TASK_SPECS:
            report = run_task("graph", task=task, seed=2)
            self.assertEqual(report["task"], task)
            self.assertIsInstance(report["success"], bool)
            self.assertGreaterEqual(report["cpu_ms"], 0.0)
            self.assertGreater(report["memory_bytes"], 0)
            self.assertGreater(report["architecture_bytes"], 0)
            self.assertGreater(report["survival_ticks"], 0)

    def test_same_seed_is_reproducible_in_outcome(self):
        first = run_task("reflex", task="perception", seed=5)
        second = run_task("reflex", task="perception", seed=5)
        # A foraging architecture exposes the world layout, so this would fail if
        # the environment drew its resources from the global ``random`` module.
        for key in ("eaten", "final_energy", "success", "survival_ticks", "alive"):
            self.assertEqual(first[key], second[key], key)

    def test_same_seed_is_reproducible_across_tasks(self):
        for task in ("multi_step", "shifting", "memory_return", "generalization"):
            first = run_task("reflex", task=task, seed=3)
            second = run_task("reflex", task=task, seed=3)
            self.assertEqual(first["eaten"], second["eaten"], task)
            self.assertEqual(first["success"], second["success"], task)
        first = run_task("graph", task="perception", seed=5)
        second = run_task("graph", task="perception", seed=5)
        self.assertEqual(first["eaten"], second["eaten"])
        self.assertEqual(first["final_energy"], second["final_energy"])

    def test_different_seeds_produce_different_worlds(self):
        # The reflex architecture actually forages, so its outcomes expose seed variation.
        first = run_task("reflex", task="perception", seed=1)
        second = run_task("reflex", task="perception", seed=2)
        self.assertNotEqual((first["eaten"], first["final_energy"]), (second["eaten"], second["final_energy"]))

    def test_evaluate_reports_costs_and_generalization(self):
        report = evaluate_architecture(
            "graph", tasks=["perception", "generalization"], seeds=(0, 1)
        )
        self.assertEqual(report["arch_type"], "graph")
        self.assertIn("perception", report["tasks"])
        self.assertIn("generalization", report["tasks"])
        self.assertGreaterEqual(report["overall_success_rate"], 0.0)
        self.assertLessEqual(report["overall_success_rate"], 1.0)
        self.assertIn("avg_memory_bytes", report)
        self.assertIn("stability", report)

    def test_compare_architectures(self):
        reports = compare_architectures(["graph", "reflex"], tasks=["perception"], seeds=(0,))
        self.assertEqual([report["arch_type"] for report in reports], ["graph", "reflex"])
        for report in reports:
            self.assertIn("perception", report["tasks"])

    def test_unknown_task_raises(self):
        with self.assertRaises(ValueError):
            run_task("graph", task="does-not-exist", seed=0)


if __name__ == "__main__":
    unittest.main()
