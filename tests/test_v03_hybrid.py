import random
import unittest

from cognition.compatibility import CompatibilityReport, IncompatibleArchitectures
from cognition.contract import Action, BudgetExceeded, Limits
from cognition.declarative import ReflexArchitecture, RuleTableArchitecture, StateMachineArchitecture
from cognition.graph import GraphArchitecture
from cognition.hybrid import (
    AcceptancePolicy,
    CompositeArchitecture,
    RecombinationResult,
    evaluate_recombination,
    recombine,
)
from cognition.registry import architecture_from_dict, create_architecture
from tests.helpers import ConstantArchitecture, SilentArchitecture


class GraphCrossoverTests(unittest.TestCase):
    def _blank_parent(self):
        architecture = GraphArchitecture.create_blank()
        architecture.add_component("s", "sensor", {"target": "energy"})
        architecture.add_component("m", "motor", {"channel": "move_x"})
        architecture.connect("s", "m", 1.0)
        return architecture

    def test_donor_component_is_spliced_in(self):
        first = self._blank_parent()
        second = self._blank_parent()
        second.add_processor("p", "negate")
        second.connect("s", "p", 1.0)
        second.connect("p", "m", 1.0)

        child = first.crossover_with(second, random.Random(2))
        self.assertIsInstance(child, GraphArchitecture)
        self.assertGreaterEqual(child.component_count(), 3)
        # the inherited sensor->motor edge plus both donor edges
        self.assertEqual(child.connection_count(), 3)
        # every edge must reference an existing component
        for source, target, _weight in child.edges:
            self.assertIn(source, child.nodes)
            self.assertIn(target, child.nodes)

    def test_cross_type_crossover_is_refused(self):
        self.assertIsNone(GraphArchitecture.starter().crossover_with(ReflexArchitecture.starter()))

    def test_rule_table_crossover_merges_rules(self):
        first = RuleTableArchitecture(limits=Limits())
        first.add_rule("energy < 10", {"move_x": -1})
        second = RuleTableArchitecture(limits=Limits())
        second.add_rule("energy > 90", {"move_x": 1})
        child = first.crossover_with(second, random.Random(1))
        conditions = {rule["when"] for rule in child.rules}
        self.assertEqual(conditions, {"energy < 10", "energy > 90"})

    def test_state_machine_crossover_keeps_states(self):
        first = StateMachineArchitecture.starter()
        second = StateMachineArchitecture.starter()
        second.add_state("extra", {"move_x": -1})
        child = first.crossover_with(second, random.Random(3))
        self.assertGreaterEqual(len(child.states), len(first.states))

    def test_reflex_crossover_averages_shared_weight(self):
        first = ReflexArchitecture(limits=Limits(), weights={"move_x": {"nearest_dx": 1.0}})
        second = ReflexArchitecture(limits=Limits(), weights={"move_x": {"nearest_dx": 3.0}})
        child = first.crossover_with(second, random.Random(0))
        self.assertAlmostEqual(child.weights["move_x"]["nearest_dx"], 2.0)


class CompositeTests(unittest.TestCase):
    def test_weighted_composite_combines_actions(self):
        first = ConstantArchitecture(step=(1, 0))
        second = ConstantArchitecture(step=(0, 1))
        composite = CompositeArchitecture(
            subs=[{"architecture": first, "label": "east"}, {"architecture": second, "label": "north"}]
        )
        composite.observe({"energy": 10.0})
        self.assertEqual(composite.decide().move, (1, 1))

    def test_priority_arbiter_takes_first_moving_action(self):
        idle = ConstantArchitecture(step=(0, 0))
        moving = ConstantArchitecture(step=(-1, 0))
        composite = CompositeArchitecture(
            subs=[{"architecture": idle, "label": "idle"}, {"architecture": moving, "label": "west"}],
            arbiter="priority",
        )
        composite.observe({})
        self.assertEqual(composite.decide().move, (-1, 0))

    def test_majority_arbiter_breaks_ties_by_weight(self):
        east = ConstantArchitecture(step=(1, 0))
        west = ConstantArchitecture(step=(-1, 0))
        composite = CompositeArchitecture(
            subs=[
                {"architecture": east, "weight": 2.0, "label": "east"},
                {"architecture": west, "weight": 1.0, "label": "west"},
            ],
            arbiter="majority",
        )
        composite.observe({})
        self.assertEqual(composite.decide().move, (1, 0))

    def test_learning_rewards_the_aligned_sub(self):
        composite = CompositeArchitecture(
            subs=[
                {"architecture": ConstantArchitecture(step=(1, 0)), "label": "east"},
                {"architecture": ConstantArchitecture(step=(0, 1)), "label": "north"},
            ],
            arbiter="priority",
        )
        composite.observe({})
        composite.decide()
        before = composite.subs[0]["weight"]
        composite.learn({"energy_delta": 45.0})
        self.assertGreater(composite.subs[0]["weight"], before)

    def test_composite_roundtrip(self):
        composite = recombine(
            GraphArchitecture.starter(), ReflexArchitecture.starter(), random.Random(1)
        ).architecture
        data = composite.to_dict()
        restored = architecture_from_dict(data)
        self.assertEqual(restored.arch_type, "composite")
        self.assertEqual(len(restored.subs), len(composite.subs))
        restored.observe({"nearest_resource_dist": 3.0, "nearest_dx": 1.0, "energy": 50.0})
        self.assertIsInstance(restored.decide(), Action)

    def test_composite_mutation_keeps_it_valid(self):
        composite = CompositeArchitecture.starter()
        report = composite.mutate(0.9, random.Random(5))
        self.assertEqual(report["arch_type"], "composite")
        self.assertGreaterEqual(len(composite.subs), 1)
        self.assertTrue(composite.to_dict()["subs"])

    def test_composite_respects_budget(self):
        with self.assertRaises(BudgetExceeded):
            CompositeArchitecture(
                limits=Limits(max_components=3),
                subs=[
                    {"architecture": GraphArchitecture.starter()},
                    {"architecture": ReflexArchitecture.starter()},
                ],
            )

    def test_broken_sub_does_not_stop_the_composite(self):
        from tests.helpers import BrokenArchitecture

        composite = CompositeArchitecture(
            subs=[
                {"architecture": BrokenArchitecture(), "label": "broken"},
                {"architecture": ConstantArchitecture(step=(1, 0)), "label": "east"},
            ],
            arbiter="priority",
        )
        composite.observe({})
        self.assertEqual(composite.decide().move, (1, 0))
        self.assertTrue(composite.errors)


class RecombinationTests(unittest.TestCase):
    def test_incompatible_pair_is_refused(self):
        with self.assertRaises(IncompatibleArchitectures):
            recombine(SilentArchitecture(), GraphArchitecture.starter(), random.Random(0))

    def test_same_type_uses_crossover(self):
        result = recombine(
            GraphArchitecture.starter(), GraphArchitecture.starter(), random.Random(0)
        )
        self.assertEqual(result.method, "crossover")
        self.assertEqual(result.architecture.arch_type, "graph")

    def test_different_types_use_composite(self):
        result = recombine(
            GraphArchitecture.starter(), ReflexArchitecture.starter(), random.Random(0)
        )
        self.assertEqual(result.method, "composite")
        self.assertEqual(result.architecture.arch_type, "composite")

    def test_acceptance_evaluation_structure(self):
        parents = [GraphArchitecture.starter(), ReflexArchitecture.starter()]
        result = recombine(parents[0], parents[1], random.Random(0))
        evaluation = evaluate_recombination(
            result, parents, AcceptancePolicy(ticks=12, seed=0, width=16, height=16, resources=18)
        )
        for key in ("accepted", "reason", "hybrid", "parents", "compatibility", "policy"):
            self.assertIn(key, evaluation)
        self.assertIsInstance(evaluation["accepted"], bool)

    def test_candidate_can_be_rejected(self):
        result = RecombinationResult(
            architecture=ConstantArchitecture(step=(0, 0)),
            report=CompatibilityReport(True, "compositional"),
            method="composite",
        )
        evaluation = evaluate_recombination(
            result,
            [ReflexArchitecture.starter()],
            AcceptancePolicy(ticks=60, seed=0, min_survival_ratio=1.0, width=16, height=16, resources=18),
        )
        self.assertFalse(evaluation["accepted"])
        self.assertIn("survival", evaluation["reason"])

    def test_custom_architecture_is_spawnable(self):
        self.assertEqual(create_architecture("test_constant").arch_type, "test_constant")


if __name__ == "__main__":
    unittest.main()
