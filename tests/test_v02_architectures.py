import random
import unittest

from cognition.contract import Limits
from cognition.graph import GraphArchitecture
from cognition.registry import architecture_from_dict
from cognition.declarative import (
    ReflexArchitecture,
    RuleTableArchitecture,
    StateMachineArchitecture,
)


class GraphArchitectureTests(unittest.TestCase):
    def test_default_topology_matches_v01(self):
        architecture = GraphArchitecture.starter()
        self.assertEqual(architecture.component_count(), 6)
        self.assertEqual(architecture.connection_count(), 5)
        self.assertIn(("p1", "motor_move_y", 0.5), architecture.edges)

    def test_default_behaviour_is_unchanged(self):
        architecture = GraphArchitecture.starter()
        motors = architecture.process(
            {"nearest_resource_dist": 100.0, "energy": 50.0, "age": 1.0}
        )
        self.assertAlmostEqual(motors["motor_move_x"], 1.0)
        self.assertAlmostEqual(motors["motor_move_y"], 0.5)
        self.assertEqual(architecture.last_action.move, (1, 0))

    def test_near_resource_does_not_move(self):
        architecture = GraphArchitecture.starter()
        architecture.observe({"nearest_resource_dist": 10.0, "energy": 50.0, "age": 1.0})
        self.assertEqual(architecture.decide().move, (0, 0))

    def test_blank_architecture_is_legal_and_idle(self):
        architecture = GraphArchitecture.create_blank()
        self.assertEqual(architecture.component_count(), 0)
        architecture.observe({"energy": 1.0})
        self.assertEqual(architecture.decide().move, (0, 0))

    def test_add_remove_connect_disconnect(self):
        architecture = GraphArchitecture.create_blank()
        architecture.add_component("s", "sensor", {"target": "energy"})
        architecture.add_component("m", "motor")
        self.assertTrue(architecture.connect("s", "m", 1.0))
        self.assertEqual(architecture.connection_count(), 1)
        # duplicate connection updates the weight instead of duplicating
        architecture.connect("s", "m", -2.0)
        self.assertEqual(architecture.connection_count(), 1)
        self.assertEqual(architecture.edges[0][2], -2.0)
        self.assertTrue(architecture.disconnect("s", "m"))
        self.assertEqual(architecture.connection_count(), 0)
        self.assertTrue(architecture.remove_component("m"))
        self.assertEqual(architecture.component_count(), 1)

    def test_self_loops_are_rejected(self):
        architecture = GraphArchitecture.create_blank()
        architecture.add_component("p", "processor")
        self.assertFalse(architecture.connect("p", "p"))

    def test_expression_processor(self):
        architecture = GraphArchitecture.create_blank()
        architecture.add_component("s", "sensor", {"target": "energy"})
        architecture.add_processor("p", "expression", expression="x * 2 + bias", bias=1.0)
        architecture.add_component("m", "motor", {"channel": "move_x"})
        architecture.connect("s", "p")
        architecture.connect("p", "m")
        architecture.observe({"energy": 3.0})
        self.assertEqual(architecture.decide().move, (1, 0))

    def test_invalid_expression_is_refused(self):
        architecture = GraphArchitecture.create_blank()
        with self.assertRaises(Exception):
            architecture.add_processor("p", "expression", expression="__import__('os')")

    def test_memory_structure_can_be_changed(self):
        architecture = GraphArchitecture.starter()
        architecture.set_memory_structure("ring", capacity=2)
        memory = architecture.nodes["m1"]
        self.assertEqual(memory.config["structure"], "ring")
        self.assertEqual(memory.config["capacity"], 2)
        memory.compute([1.0])
        memory.compute([3.0])
        self.assertAlmostEqual(memory.compute([5.0]), 4.0)

    def test_decision_and_learning_methods_are_configurable(self):
        architecture = GraphArchitecture.starter()
        architecture.set_decision_method("sign", 0.2)
        architecture.set_learning_method("reward", 0.3)
        self.assertEqual(architecture.decision["method"], "sign")
        self.assertEqual(architecture.learning["method"], "reward")
        with self.assertRaises(Exception):
            architecture.set_decision_method("telepathy")
        with self.assertRaises(Exception):
            architecture.set_learning_method("magic")

    def test_mutation_changes_and_serialises(self):
        architecture = GraphArchitecture.starter()
        report = architecture.mutate(0.9, random.Random(4))
        self.assertEqual(report["arch_type"], "graph")
        self.assertIn("events", report)
        data = architecture.to_dict()
        self.assertEqual(data["arch_type"], "graph")
        self.assertIsInstance(data["edges"], list)

    def test_roundtrip_preserves_structure(self):
        architecture = GraphArchitecture.starter()
        architecture.set_memory_structure("sliding", retention=0.4)
        data = architecture.to_dict()
        restored = architecture_from_dict(data)
        self.assertEqual(restored.arch_type, "graph")
        self.assertEqual(restored.component_count(), architecture.component_count())
        self.assertEqual(restored.connection_count(), architecture.connection_count())
        self.assertEqual(restored.memory_structure["kind"], "sliding")

    def test_cyclic_graph_is_evaluated_without_hanging(self):
        architecture = GraphArchitecture.create_blank()
        architecture.add_component("a", "processor", {"operation": "identity"})
        architecture.add_component("b", "processor", {"operation": "identity"})
        architecture.add_component("m", "motor")
        architecture.connect("a", "b")
        architecture.connect("b", "a")
        architecture.connect("b", "m")
        architecture.decide()  # must terminate


class RuleTableTests(unittest.TestCase):
    def test_first_matching_rule_wins(self):
        architecture = RuleTableArchitecture(limits=Limits())
        architecture.add_rule("energy < 50", {"move_x": -1})
        architecture.add_rule("energy < 100", {"move_x": 1})
        architecture.observe({"energy": 10.0})
        self.assertEqual(architecture.decide().move, (-1, 0))
        architecture.observe({"energy": 90.0})
        self.assertEqual(architecture.decide().move, (1, 0))
        architecture.observe({"energy": 150.0})
        self.assertEqual(architecture.decide().move, (0, 0))

    def test_vote_mode_combines_matching_rules(self):
        architecture = RuleTableArchitecture(
            limits=Limits(), default_action={"move_x": 0}, combine="vote"
        )
        architecture.add_rule("energy > 0", {"move_x": 1}, weight=1.0)
        architecture.add_rule("energy > 50", {"move_x": 1}, weight=1.0)
        architecture.observe({"energy": 60.0})
        self.assertEqual(architecture.decide().move, (1, 0))

    def test_invalid_condition_is_refused(self):
        architecture = RuleTableArchitecture(limits=Limits())
        with self.assertRaises(Exception):
            architecture.add_rule("import os", {})

    def test_learning_adjusts_the_matched_rule(self):
        architecture = RuleTableArchitecture(limits=Limits())
        architecture.add_rule("energy > 0", {"move_x": 1})
        architecture.observe({"energy": 100.0})
        architecture.decide()
        before = architecture.rules[0]["weight"]
        architecture.learn({"energy_delta": 45.0})
        self.assertGreater(architecture.rules[0]["weight"], before)

    def test_rule_budget_is_enforced(self):
        architecture = RuleTableArchitecture(limits=Limits(max_components=1))
        architecture.add_rule("energy > 0", {})
        with self.assertRaises(Exception):
            architecture.add_rule("energy > 1", {})

    def test_roundtrip(self):
        architecture = RuleTableArchitecture.starter()
        restored = architecture_from_dict(architecture.to_dict())
        self.assertEqual(restored.arch_type, "rule_table")
        self.assertEqual(len(restored.rules), len(architecture.rules))
        self.assertEqual(restored.rules[0]["when"], architecture.rules[0]["when"])


class StateMachineTests(unittest.TestCase):
    def test_transition_changes_state_and_action(self):
        architecture = StateMachineArchitecture(
            limits=Limits(),
            states={"s0": {"action": {"move_x": 1}}, "s1": {"action": {"move_y": -1}}},
            transitions=[{"from": "s0", "when": "energy < 20", "to": "s1"}],
            initial="s0",
        )
        architecture.observe({"energy": 10.0})
        self.assertEqual(architecture.decide().move, (0, -1))
        self.assertEqual(architecture.current, "s1")
        architecture.observe({"energy": 100.0})
        self.assertEqual(architecture.decide().move, (0, -1))

    def test_add_and_remove_states(self):
        architecture = StateMachineArchitecture.starter()
        count = architecture.component_count()
        architecture.add_state("sx", {"move_x": -1})
        self.assertEqual(architecture.component_count(), count + 1)
        self.assertTrue(architecture.remove_state("sx"))
        self.assertEqual(architecture.component_count(), count)

    def test_initial_state_fallback(self):
        architecture = StateMachineArchitecture(
            limits=Limits(),
            states={"a": {"action": {}}},
            initial="missing",
        )
        self.assertEqual(architecture.current, "a")

    def test_roundtrip(self):
        architecture = StateMachineArchitecture.starter()
        restored = architecture_from_dict(architecture.to_dict())
        self.assertEqual(restored.arch_type, "state_machine")
        self.assertEqual(set(restored.states), set(architecture.states))
        self.assertEqual(len(restored.transitions), len(architecture.transitions))


class ReflexTests(unittest.TestCase):
    def test_weighted_sensor_mapping(self):
        architecture = ReflexArchitecture(
            limits=Limits(),
            weights={"move_x": {"nearest_dx": 4.0}},
        )
        architecture.observe({"nearest_dx": 1.0})
        self.assertEqual(architecture.decide().move, (1, 0))
        architecture.observe({"nearest_dx": -1.0})
        self.assertEqual(architecture.decide().move, (-1, 0))

    def test_learning_moves_weights(self):
        architecture = ReflexArchitecture(
            limits=Limits(), weights={"move_x": {"nearest_dx": 1.0}}
        )
        architecture.observe({"nearest_dx": 1.0})
        architecture.decide()
        before = architecture.weights["move_x"]["nearest_dx"]
        architecture.learn({"energy_delta": 30.0})
        self.assertNotEqual(architecture.weights["move_x"]["nearest_dx"], before)

    def test_roundtrip(self):
        architecture = ReflexArchitecture.starter()
        restored = architecture_from_dict(architecture.to_dict())
        self.assertEqual(restored.arch_type, "reflex")
        self.assertEqual(restored.connection_count(), architecture.connection_count())


class HeterogeneityTests(unittest.TestCase):
    def test_types_are_structurally_different(self):
        graph = GraphArchitecture.starter()
        rules = RuleTableArchitecture.starter()
        machine = StateMachineArchitecture.starter()
        reflex = ReflexArchitecture.starter()
        self.assertTrue(hasattr(graph, "nodes"))
        self.assertFalse(hasattr(rules, "nodes"))
        self.assertFalse(hasattr(machine, "edges"))
        self.assertFalse(hasattr(reflex, "rules"))
        descriptions = {
            architecture.describe()["arch_type"]
            for architecture in (graph, rules, machine, reflex)
        }
        self.assertEqual(descriptions, {"graph", "rule_table", "state_machine", "reflex"})

    def test_every_type_produces_an_action(self):
        sensors = {"nearest_resource_dist": 3.0, "nearest_dx": 1.0, "nearest_dy": -1.0, "energy": 90.0}
        for architecture in (
            GraphArchitecture.starter(),
            RuleTableArchitecture.starter(),
            StateMachineArchitecture.starter(),
            ReflexArchitecture.starter(),
        ):
            architecture.observe(sensors)
            action = architecture.decide()
            self.assertLessEqual(abs(action.move[0]), 1)
            self.assertLessEqual(abs(action.move[1]), 1)


if __name__ == "__main__":
    unittest.main()
