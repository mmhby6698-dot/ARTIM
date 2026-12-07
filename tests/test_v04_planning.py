import unittest

from core.engine import SimulationEngine as Engine
from entity.organism import Organism
from world.environment import Environment
from cognition.planning import WorldModel, PlanningArchitecture
from cognition.registry import create_architecture


class WorldModelTests(unittest.TestCase):
    def test_plan_length_matches_distance(self):
        model = WorldModel()
        model.goal = (5, 0)
        model.position = (0, 0)
        path = model.plan((0, 0), (5, 0))
        self.assertEqual(len(path), 5)
        self.assertEqual(path[-1], (5, 0))

    def test_blocked_tile_is_avoided(self):
        model = WorldModel()
        model.blocked.add((1, 0))
        path = model.plan((0, 0), (2, 0))
        self.assertNotIn((1, 0), path)
        self.assertEqual(path[-1], (2, 0))

    def test_serialization_roundtrip(self):
        model = WorldModel()
        model.goal = (3, 2)
        model.path = [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2)]
        model.blocked.add((9, 9))
        restored = WorldModel.from_dict(model.to_dict())
        self.assertEqual(restored.goal, model.goal)
        self.assertEqual(restored.path, model.path)
        self.assertEqual(restored.blocked, model.blocked)


class PlanningArchitectureTests(unittest.TestCase):
    def test_planner_reaches_resource(self):
        env = Environment(10, 10)
        env.add_resource((5, 0), 10)
        organism = Organism(x=0, y=0, energy=100, architecture=create_architecture("planner"))
        result = "moved"
        for _ in range(10):
            result = organism.perceive_and_act(env)
            if result == "ate":
                break
        self.assertEqual(result, "ate")

    def test_planner_replans_around_wall(self):
        env = Environment(10, 10)
        env.add_object((1, 0), "wall")
        env.add_resource((2, 0), 10)
        organism = Organism(x=0, y=0, energy=100, architecture=create_architecture("planner"))
        ate = False
        for _ in range(20):
            result = organism.perceive_and_act(env)
            if result == "ate":
                ate = True
                break
        self.assertTrue(ate)

    def test_serialization_roundtrip(self):
        architecture = create_architecture("planner")
        architecture.observe({"x": 0.0, "y": 0.0, "nearest_resource_dist": 5.0, "nearest_dx": 1.0, "nearest_dy": 0.0, "nearby_resources": 1.0, "resource_here": 0.0})
        restored = type(architecture).from_dict(architecture.to_dict())
        self.assertEqual(restored.arch_type, "planner")
        self.assertEqual(restored.model.goal, architecture.model.goal)

    def test_engine_spawns_planner(self):
        engine = Engine(config_overrides={"max_organisms": 1, "initial_resources": 0, "initial_organisms": 0})
        engine.spawn_organism(0, 0, arch_type="planner")
        engine.step()
        self.assertEqual(engine.organisms[0].arch_type, "planner")


if __name__ == "__main__":
    unittest.main()
