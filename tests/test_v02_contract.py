import unittest

from cognition.contract import (
    Action,
    BudgetExceeded,
    Limits,
    channels_to_action,
    step_from_value,
)
from cognition.graph import GraphArchitecture
from cognition.registry import (
    UnknownArchitecture,
    architecture_from_dict,
    architecture_types,
    create_architecture,
    create_default,
    register_architecture,
)
from tests.helpers import ConstantArchitecture


class ActionTests(unittest.TestCase):
    def test_move_is_clamped_to_unit_steps(self):
        action = Action((7, -9))
        self.assertEqual(action.move, (1, -1))

    def test_junk_move_is_neutralised(self):
        self.assertEqual(Action(("x", None)).move, (0, 0))

    def test_channel_values_are_copied(self):
        channels = {"move_x": 1.0}
        action = Action((1, 0), channel_values=channels)
        channels["move_x"] = 99.0
        self.assertEqual(action.channel_values["move_x"], 1.0)

    def test_roundtrip(self):
        action = Action((0, -1), rest=True, channel_values={"move_y": -2.0})
        restored = Action.from_dict(action.to_dict())
        self.assertEqual(restored.move, (0, -1))
        self.assertTrue(restored.rest)
        self.assertEqual(restored.channel_values["move_y"], -2.0)


class ThresholdTests(unittest.TestCase):
    def test_threshold_method_preserves_v01_strict_comparison(self):
        self.assertEqual(step_from_value(0.5), 0)
        self.assertEqual(step_from_value(-0.5), 0)
        self.assertEqual(step_from_value(0.51), 1)
        self.assertEqual(step_from_value(-0.51), -1)

    def test_sign_method_is_inclusive(self):
        self.assertEqual(step_from_value(0.5, 0.5, "sign"), 1)
        self.assertEqual(step_from_value(-0.5, 0.5, "sign"), -1)

    def test_channel_mapping_and_rest(self):
        action = channels_to_action({"move_x": 1.0, "move_y": -0.2, "rest": 1.0})
        self.assertEqual(action.move, (1, 0))
        self.assertTrue(action.rest)


class LimitsTests(unittest.TestCase):
    def test_config_values_are_used(self):
        limits = Limits.from_config(
            {"max_components": 7, "max_connections": 11, "max_steps_per_tick": 13}
        )
        self.assertEqual(limits.max_components, 7)
        self.assertEqual(limits.max_connections, 11)
        self.assertEqual(limits.max_steps, 13)

    def test_bad_values_fall_back_to_defaults(self):
        limits = Limits.from_config({"max_components": "not-a-number"})
        self.assertEqual(limits.max_components, Limits().max_components)

    def test_component_budget_is_enforced(self):
        architecture = GraphArchitecture(limits=Limits(max_components=2))
        architecture.add_component("a", "sensor")
        architecture.add_component("b", "motor")
        with self.assertRaises(BudgetExceeded):
            architecture.add_component("c", "processor")

    def test_connection_budget_is_enforced(self):
        architecture = GraphArchitecture(limits=Limits(max_connections=1))
        for node_id in ("a", "b", "c"):
            architecture.add_component(node_id, "processor")
        architecture.connect("a", "b")
        with self.assertRaises(BudgetExceeded):
            architecture.connect("b", "c")


class RegistryTests(unittest.TestCase):
    def test_builtin_types_are_registered(self):
        for name in ("graph", "rule_table", "state_machine", "reflex"):
            self.assertIn(name, architecture_types())

    def test_unknown_type_is_rejected(self):
        with self.assertRaises(UnknownArchitecture):
            create_architecture("does_not_exist")

    def test_unknown_type_in_data_is_rejected(self):
        with self.assertRaises(UnknownArchitecture):
            architecture_from_dict({"arch_type": "does_not_exist"})

    def test_third_party_architecture_can_register(self):
        register_architecture(ConstantArchitecture)
        architecture = create_architecture("test_constant")
        self.assertEqual(architecture.arch_type, "test_constant")
        self.assertEqual(architecture.decide().move, (1, 0))

    def test_empty_data_yields_the_inherited_default(self):
        architecture = create_default()
        self.assertEqual(architecture.arch_type, "graph")
        self.assertEqual(architecture.component_count(), 6)
        self.assertIsInstance(architecture_from_dict({}), GraphArchitecture)


if __name__ == "__main__":
    unittest.main()
