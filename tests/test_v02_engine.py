import os
import unittest

from core.engine import SimulationEngine


class EngineTests(unittest.TestCase):
    def make_engine(self):
        # These tests exercise reproduction mechanics on hand-built populations;
        # v0.9's mixed founders would leave extra extinct species for the
        # species floor to restore, so they pin the legacy all-graph founders.
        return SimulationEngine(seed=7, config_overrides={"initial_arch_mix": []})


    def test_same_seed_reproduces_the_world(self):
        # Regression: the resource layout used to draw from the global ``random``
        # module, so two engines with the same seed got different worlds and the
        # evolution stream was shifted by how many resources had been spawned.
        def layout(seed, ticks):
            engine = SimulationEngine(seed=seed)
            for _ in range(ticks):
                engine.step()
            return (
                tuple(sorted(str(key) for key in engine.env.resources)),
                tuple(sorted(organism.arch_type for organism in engine.organisms)),
                len(engine.organisms),
            )

        for seed in (0, 1, 2, 7):
            self.assertEqual(layout(seed, 1), layout(seed, 1), "initial layout")
            self.assertEqual(layout(seed, 12), layout(seed, 12), "after 12 ticks")
            self.assertNotEqual(layout(seed, 1), layout(seed + 100, 1), "different seeds must differ")

    def test_different_seeds_give_different_layouts(self):
        # Complements the reproducibility regression above: the seed must really
        # drive the world, not just be accepted and ignored.
        layouts = set()
        for seed in range(6):
            engine = SimulationEngine(seed=seed)
            layouts.add(tuple(sorted(str(key) for key in engine.env.resources)))
        self.assertGreaterEqual(len(layouts), 5)

    def test_ticks_do_not_raise(self):
        engine = self.make_engine()
        for _ in range(20):
            engine.step()
        self.assertEqual(engine.tick_count, 20)
        self.assertEqual(engine.error_log, [])






    def test_snapshot_roundtrip_preserves_architectures(self):
        engine = self.make_engine()
        engine.organisms = []
        engine.spawn_organism(1, 1, arch_type="rule_table")
        engine.spawn_organism(2, 2, arch_type="reflex")
        engine.step()
        state = engine.to_dict()

        restored = SimulationEngine(seed=1)
        restored.from_dict(state)
        self.assertEqual(restored.tick_count, engine.tick_count)
        self.assertEqual(
            sorted(organism.arch_type for organism in restored.organisms),
            sorted(organism.arch_type for organism in engine.organisms),
        )
        restored.step()

    def test_engine_has_no_concrete_architecture_dependency(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "core", "engine.py"), encoding="utf-8") as handle:
            source = handle.read()
        for forbidden in (
            "cognition.graph",
            "cognition.declarative",
            "GraphArchitecture",
            "RuleTableArchitecture",
            "StateMachineArchitecture",
            "ReflexArchitecture",
        ):
            self.assertNotIn(forbidden, source)

    def test_organism_body_has_no_concrete_architecture_dependency(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, "entity", "organism.py"), encoding="utf-8") as handle:
            source = handle.read()
        for forbidden in ("cognition.graph", "cognition.declarative", "GraphArchitecture"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
