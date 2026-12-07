import unittest

from cognition.memory import MemorySystem
from entity.organism import Organism
from world.environment import Environment


def episode(delta, result="moved", distance=10.0):
    return {
        "nearest_resource_dist": distance,
        "energy": 100.0,
        "resource_here": 0.0,
    }, result, delta


class MemorySystemTests(unittest.TestCase):
    def test_working_and_episodic_capacity(self):
        memory = MemorySystem(working_capacity=3, episodic_capacity=4, archive_capacity=10)
        for index in range(6):
            sensors, result, delta = episode(float(index + 1))
            memory.remember(sensors, None, result, delta)
        self.assertEqual(len(memory.working), 3)
        self.assertEqual(len(memory.episodes), 4)
        self.assertEqual(memory.stats()["episodic"], 4)

    def test_forgetting_keeps_high_salience(self):
        memory = MemorySystem(episodic_capacity=2, archive_capacity=5)
        sensors, result, _ = episode(0.0)
        memory.remember(sensors, None, result, 1.0)  # low salience
        memory.remember(sensors, None, "ate", 25.0)  # high salience
        memory.remember(sensors, None, "moved", 0.5)  # low salience
        deltas = sorted(item["energy_delta"] for item in memory.episodes)
        self.assertEqual(deltas, [1.0, 25.0])
        self.assertEqual(len(memory.archive), 1)
        self.assertEqual(memory.archive[0]["energy_delta"], 0.5)

    def test_prediction_uses_similar_episodes(self):
        memory = MemorySystem()
        for _ in range(4):
            sensors, result, _ = episode(0.0, distance=5.0)
            memory.remember(sensors, None, "ate", 8.0)
        sensors, _, _ = episode(0.0, distance=5.2)
        prediction = memory.predict(sensors)
        self.assertGreater(prediction["confidence"], 0.0)
        self.assertAlmostEqual(prediction["expected_energy_delta"], 8.0, places=2)
        self.assertEqual(prediction["expected_result"], "ate")

    def test_empty_memory_predicts_zero(self):
        prediction = MemorySystem().predict({"nearest_resource_dist": 4.0})
        self.assertEqual(prediction["expected_energy_delta"], 0.0)
        self.assertEqual(prediction["confidence"], 0.0)

    def test_visits_are_bounded(self):
        memory = MemorySystem(max_visits=5)
        for x in range(10):
            memory.record_visit(x, 0)
        self.assertEqual(len(memory.visits), 5)

    def test_structural_summary(self):
        memory = MemorySystem()
        sensors, _, _ = episode(0.0)
        memory.remember(sensors, None, "ate", 4.0)
        memory.remember(sensors, None, "ate", 6.0)
        summary = memory.structural_summary()
        self.assertEqual(summary["ate"]["count"], 2.0)
        self.assertAlmostEqual(summary["ate"]["mean_energy_delta"], 5.0, places=3)

    def test_serialization_roundtrip(self):
        memory = MemorySystem(episodic_capacity=4)
        sensors, _, _ = episode(0.0)
        memory.remember(sensors, None, "ate", 3.0)
        memory.record_visit(2, 3)
        restored = MemorySystem.from_dict(memory.to_dict())
        self.assertEqual(len(restored.episodes), 1)
        self.assertEqual(restored.visit_count(2, 3), 1)
        self.assertEqual(restored.stats()["results"], ["ate"])

    def test_organism_memory_sensors_and_growth(self):
        environment = Environment(width=10, height=10)
        environment.add_resource((1, 0), 30)
        organism = Organism(x=0, y=0, energy=100)
        organism.perceive_and_act(environment)
        self.assertEqual(len(organism.memory.episodes), 1)
        recorded = organism.memory.episodes[-1]["sensors"]
        self.assertIn("nearest_resource_dist", recorded)
        self.assertEqual(organism.memory.stats()["episodic"], 1)
        self.assertEqual(organism.memory.visit_count(0, 0), 1)

    def test_organism_memory_survives_serialization(self):
        environment = Environment(width=10, height=10)
        environment.add_resource((1, 0), 30)
        organism = Organism(x=0, y=0, energy=100)
        organism.perceive_and_act(environment)
        restored = Organism.from_dict(organism.to_dict())
        self.assertEqual(len(restored.memory.episodes), len(organism.memory.episodes))
        self.assertEqual(restored.energy, organism.energy)


if __name__ == "__main__":
    unittest.main()
