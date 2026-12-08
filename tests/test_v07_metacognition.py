import copy
import unittest

from cognition.metacognition import MetacognitiveController
from cognition.registry import create_architecture
from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from tests.helpers import ConstantArchitecture


class BindFailureArchitecture(ConstantArchitecture):
    arch_type = "bind_failure"

    def bind_limits(self, limits):
        raise RuntimeError("bind failed on purpose")


class MetacognitionTests(unittest.TestCase):
    def setUp(self):
        self.engine = SimulationEngine(archive=ArchiveStore(enabled=False),
                                       config_overrides={"evolution_mode": "single_learner", "world_width": 40, "world_height": 40})
        self.engine.organisms.clear()
        self.organism = self.engine.spawn_organism(10, 10, arch_type="graph")
        self.before = copy.deepcopy(self.organism.cognition.to_dict())
        self.tick = self.engine.tick_count
        self.population = len(self.engine.organisms)

    def tearDown(self):
        self.engine.archive.flush()

    def test_candidate_is_experimented_in_a_clone_not_the_real_world(self):
        seen = []

        def evaluator(clone, organism_id, architecture, ticks):
            seen.append(clone is not self.engine)
            clone.step()
            return {"alive": True, "score": 20.0 if architecture else 10.0}

        controller = MetacognitiveController(self.engine, experiment_ticks=3)
        result = controller.propose(
            self.organism.id,
            create_architecture("reflex"),
            reason="test",
            evaluator=evaluator,
        )
        self.assertTrue(result["accepted"], result)
        self.assertEqual(seen, [True, True])
        self.assertEqual(self.engine.tick_count, self.tick)
        self.assertEqual(len(self.engine.organisms), self.population)
        self.assertEqual(self.organism.arch_type, "reflex")

    def test_worse_candidate_is_rejected_without_mutation(self):
        controller = MetacognitiveController(self.engine)
        result = controller.propose(
            self.organism.id,
            create_architecture("reflex"),
            evaluator=lambda clone, oid, arch, ticks: {
                "alive": True,
                "score": 5.0 if arch else 10.0,
            },
        )
        self.assertFalse(result["accepted"])
        self.assertFalse(result["rolled_back"])
        self.assertEqual(self.organism.cognition.to_dict(), self.before)
        self.assertEqual(self.organism.arch_type, "graph")

    def test_equal_candidate_is_rejected(self):
        controller = MetacognitiveController(self.engine)
        result = controller.propose(
            self.organism.id,
            create_architecture("reflex"),
            evaluator=lambda clone, oid, arch, ticks: {"alive": True, "score": 10.0},
        )
        self.assertFalse(result["accepted"])
        self.assertEqual(self.organism.cognition.to_dict(), self.before)

    def test_failed_experiment_rejects_and_keeps_original(self):
        def evaluator(clone, organism_id, architecture, ticks):
            raise RuntimeError("experiment exploded")

        controller = MetacognitiveController(self.engine)
        result = controller.propose(self.organism.id, create_architecture("reflex"), evaluator=evaluator)
        self.assertFalse(result["accepted"])
        self.assertIn("experiment failed", result["error"])
        self.assertEqual(self.organism.cognition.to_dict(), self.before)
        self.assertEqual(controller.history()[-1]["accepted"], False)

    def test_apply_failure_rolls_back_exactly(self):
        controller = MetacognitiveController(self.engine)
        result = controller.propose(
            self.organism.id,
            BindFailureArchitecture(),
            evaluator=lambda clone, oid, arch, ticks: {
                "alive": True,
                "score": 50.0 if arch else 10.0,
            },
        )
        self.assertFalse(result["accepted"])
        self.assertTrue(result["rolled_back"])
        self.assertIn("apply failed", result["error"])
        self.assertEqual(self.organism.cognition.to_dict(), self.before)

    def test_full_rollback_returns_the_original_base_mechanism(self):
        controller = MetacognitiveController(self.engine)
        accepted = controller.propose(
            self.organism.id,
            create_architecture("reflex"),
            evaluator=lambda clone, oid, arch, ticks: {
                "alive": True,
                "score": 30.0 if arch else 10.0,
            },
        )
        self.assertTrue(accepted["accepted"])
        self.assertEqual(self.organism.arch_type, "reflex")
        result = controller.rollback(self.organism.id)
        self.assertTrue(result["rolled_back"])
        self.assertEqual(self.organism.arch_type, "graph")
        self.assertEqual(self.organism.cognition.to_dict(), self.before)

    def test_rollback_without_change_is_reported(self):
        controller = MetacognitiveController(self.engine)
        result = controller.rollback(self.organism.id)
        self.assertFalse(result["rolled_back"])
        self.assertIn("no accepted", result["error"])
        self.assertEqual(self.organism.cognition.to_dict(), self.before)

    def test_base_mechanism_replacement_and_real_experiment(self):
        controller = MetacognitiveController(self.engine, experiment_ticks=2)
        result = controller.propose_replacement(self.organism.id, "reflex", ticks=2)
        self.assertEqual(result["candidate_type"], "reflex")
        self.assertEqual(self.engine.tick_count, self.tick)
        self.assertIn("experiment", result)
        if result["accepted"]:
            self.assertEqual(self.organism.arch_type, "reflex")

    def test_history_is_bounded(self):
        controller = MetacognitiveController(self.engine, history_limit=3)
        for _ in range(5):
            controller.propose(
                self.organism.id,
                create_architecture("reflex"),
                evaluator=lambda clone, oid, arch, ticks: {"alive": True, "score": 1.0 if arch else 9.0},
            )
        self.assertEqual(len(controller.history(10)), 3)


if __name__ == "__main__":
    unittest.main()
