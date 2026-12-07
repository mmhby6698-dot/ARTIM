import copy
import unittest

from cognition.registry import architecture_from_dict
from core.engine import SimulationEngine
from entity.cognition import CognitiveArchitecture as LegacyCognition
from entity.organism import Organism
from tests.helpers import LEGACY_COGNITION, LEGACY_ORGANISM, LEGACY_STATE
from world.environment import Environment


class LegacyCompatibilityTests(unittest.TestCase):
    def test_legacy_module_builds_the_old_default_graph(self):
        architecture = LegacyCognition()
        self.assertEqual(architecture.component_count(), 6)
        motors = architecture.process({"nearest_resource_dist": 100.0, "energy": 1.0, "age": 1.0})
        self.assertIn("motor_move_x", motors)
        self.assertAlmostEqual(motors["motor_move_x"], 1.0)

    def test_legacy_organism_dict_loads_and_acts(self):
        organism = Organism.from_dict(copy.deepcopy(LEGACY_ORGANISM))
        self.assertEqual(organism.id, "legacy01")
        self.assertEqual(organism.generation, 2)
        self.assertEqual(organism.arch_type, "graph")
        environment = Environment(width=10, height=10)
        environment.add_resource((1, 1), 20)
        result = organism.perceive_and_act(environment)
        self.assertIn(result, {"moved", "ate", "died", "rested"})

    def test_legacy_world_state_loads_into_engine(self):
        engine = SimulationEngine(seed=2)
        engine.from_dict(copy.deepcopy(LEGACY_STATE))
        self.assertEqual(engine.tick_count, 7)
        self.assertEqual(len(engine.organisms), 1)
        self.assertEqual(engine.organisms[0].arch_type, "graph")
        engine.step()

    def test_cognition_data_without_arch_type_is_a_graph(self):
        architecture = architecture_from_dict(copy.deepcopy(LEGACY_COGNITION))
        self.assertEqual(architecture.arch_type, "graph")
        self.assertEqual(architecture.component_count(), 6)

    def test_legacy_history_format_is_tolerated(self):
        organism = Organism.from_dict(copy.deepcopy(LEGACY_ORGANISM))
        environment = Environment(width=10, height=10)
        organism.perceive_and_act(environment)
        self.assertGreaterEqual(len(organism.history), 3)


if __name__ == "__main__":
    unittest.main()
