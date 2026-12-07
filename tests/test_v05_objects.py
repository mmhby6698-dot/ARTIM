import unittest

from core.engine import SimulationEngine as Engine
from entity.organism import Organism
from world.environment import Environment
from cognition.registry import create_architecture


class ObjectTests(unittest.TestCase):
    def test_wall_blocks_movement(self):
        env = Environment(5, 5)
        env.add_object((1, 0), "wall")
        organism = Organism(x=0, y=0, energy=100, architecture=create_architecture("planner"))
        organism.perceive_and_act(env)
        self.assertEqual((organism.x, organism.y), (0, 0))

    def test_switch_opens_gate(self):
        env = Environment(5, 5)
        env.add_object((1, 0), "switch")
        env.add_object((2, 0), "gate")
        self.assertTrue(env.is_blocked((2, 0)))
        env.activate_switch((1, 0), tick=1)
        self.assertFalse(env.is_blocked((2, 0)))
        self.assertGreaterEqual(len(env.causal_events), 1)

    def test_gate_closes_after_law(self):
        env = Environment(5, 5)
        env.add_object((1, 0), "switch")
        env.add_object((2, 0), "gate")
        env.activate_switch((1, 0), tick=1)
        env.tick_objects(tick=3, gate_ticks=2)
        self.assertTrue(env.is_blocked((2, 0)))

    def test_switch_activation_on_step(self):
        env = Environment(5, 5)
        env.add_object((1, 0), "switch")
        env.add_object((2, 0), "gate")
        organism = Organism(x=0, y=0, energy=100, architecture=create_architecture("planner"))
        organism.cognition.observe({"x": 0.0, "y": 0.0, "nearest_resource_dist": 1.0, "nearest_dx": 1.0, "nearest_dy": 0.0, "nearby_resources": 1.0, "resource_here": 0.0})
        # Move east onto switch.
        organism.perceive_and_act(env)
        self.assertIn((1, 0), env.activated_switches)
        self.assertFalse(env.is_blocked((2, 0)))

    def test_persistence_roundtrip(self):
        env = Environment(5, 5)
        env.add_object((1, 1), "wall")
        env.add_object((2, 2), "switch")
        env.add_object((3, 3), "gate")
        env.activate_switch((2, 2), tick=4)
        restored = Environment(env.width, env.height)
        restored.from_dict(env.to_dict())
        self.assertEqual(restored.objects, env.objects)
        self.assertEqual(restored.open_gates, env.open_gates)
        self.assertEqual(restored.activated_switches, env.activated_switches)
        self.assertEqual(restored.causal_events, env.causal_events)

    def test_engine_add_object_and_law(self):
        engine = Engine(config_overrides={"max_organisms": 1, "initial_resources": 0, "initial_organisms": 0})
        engine.add_object(2, 2, "wall")
        self.assertEqual(engine.env.object_at((2, 2)), "wall")
        engine.laws.set_law("object_gate_ticks", 2)
        self.assertEqual(engine.laws.get_law("object_gate_ticks"), 2)


if __name__ == "__main__":
    unittest.main()
