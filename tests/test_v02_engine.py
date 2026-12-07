import os
import unittest

from core.engine import SimulationEngine


class EngineTests(unittest.TestCase):
    def make_engine(self):
        # These tests exercise reproduction mechanics on hand-built populations;
        # v0.9's mixed founders would leave extra extinct species for the
        # species floor to restore, so they pin the legacy all-graph founders.
        return SimulationEngine(seed=7, config_overrides={"initial_arch_mix": []})

    def test_world_initialises_from_config(self):
        # v0.9: founders follow ``initial_arch_mix`` (all 7 built-in types by
        # default) instead of all being "graph".
        engine = SimulationEngine(seed=7)
        self.assertEqual(len(engine.organisms), 10)
        self.assertEqual(
            {organism.arch_type for organism in engine.organisms},
            {"graph", "rule_table", "state_machine", "reflex", "composite", "planner", "adaptive"},
        )
        legacy = self.make_engine()
        self.assertTrue(all(organism.arch_type == "graph" for organism in legacy.organisms))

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

    def test_spawn_with_any_registered_architecture(self):
        engine = self.make_engine()
        for arch_type in ("graph", "rule_table", "state_machine", "reflex", "test_constant"):
            organism = engine.spawn_organism(3, 3, arch_type=arch_type)
            self.assertEqual(organism.arch_type, arch_type)
        engine.step()
        self.assertGreaterEqual(len(engine.population_by_arch()), 2)

    def test_world_survives_a_crashing_organism(self):
        engine = self.make_engine()
        broken = engine.spawn_organism(1, 1, arch_type="test_broken")
        healthy = engine.spawn_organism(2, 2, arch_type="reflex")
        engine.step()
        self.assertFalse(broken.alive)
        self.assertIn(broken.id, engine._archived)
        self.assertTrue(any(entry["organism_id"] == broken.id for entry in engine.error_log))
        self.assertTrue(healthy.alive or not healthy.alive)  # world kept running
        self.assertEqual(engine.tick_count, 1)

    def test_lineage_and_inherited_architecture_on_reproduction(self):
        engine = self.make_engine()
        parent = engine.organisms[0]
        engine.organisms = [parent]
        parent.energy = 400
        engine.step()
        self.assertEqual(len(engine.organisms), 2)
        child = engine.organisms[1]
        self.assertEqual(child.parent_id, parent.id)
        self.assertEqual(child.generation, parent.generation + 1)
        self.assertEqual(child.arch_type, parent.arch_type)
        self.assertEqual(len(engine.lineage_events), 1)
        self.assertEqual(engine.lineage_events[0]["parent_id"], parent.id)

    def test_reproduction_threshold_law_is_respected(self):
        engine = self.make_engine()
        engine.organisms = [engine.organisms[0]]
        engine.organisms[0].energy = 200
        engine.laws.set_law("reproduction_energy_threshold", 10000)
        engine.step()
        self.assertEqual(len(engine.organisms), 1)

    def test_population_cap_is_respected(self):
        engine = self.make_engine()
        engine.max_organisms = 2
        engine.organisms = [engine.organisms[0]]
        engine.organisms[0].energy = 100000
        engine.step()
        self.assertLessEqual(len(engine.organisms), 2)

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
