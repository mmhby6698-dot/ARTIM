"""ARTIM is single-organism only: no multi-organism path may be reachable."""

import importlib
import os
import sys
import unittest

from core.engine import DEFAULT_MODE, MODES, SimulationEngine

REMOVED_MODULES = (
    "core.open_evolution", "core.champions", "cognition.open_net", "cognition.species",
    "cognition.hybrid", "cognition.compatibility", "entity.evolution", "entity.selection",
    "storage.champions", "storage.colors", "storage.genealogy", "god_mode.controller",
    "multiverse", "storage.architecture_store",
)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SingleOrganismTests(unittest.TestCase):
    def test_only_two_modes_and_v2_is_the_default(self):
        self.assertEqual(set(MODES), {"v2", "single_learner"})
        self.assertEqual(DEFAULT_MODE, "v2")
        self.assertEqual(SimulationEngine(seed=1).evolution_mode, "v2")

    def test_legacy_mode_names_fall_back_to_v2(self):
        for name in ("classic", "open", "population", "evolution", "nonsense"):
            eng = SimulationEngine(seed=1, config_overrides={"evolution_mode": name})
            self.assertEqual(eng.evolution_mode, "v2", name)

    def test_removed_modules_cannot_be_imported(self):
        for name in REMOVED_MODULES:
            with self.assertRaises(ImportError, msg=name):
                importlib.import_module(name)

    def test_engine_holds_at_most_one_organism(self):
        eng = SimulationEngine(seed=3, config_overrides={"evolution_mode": "single_learner"})
        self.assertEqual(eng.max_organisms, 1)
        for _ in range(400):
            eng.step()
            self.assertLessEqual(len(eng.organisms), 1)

    def test_extra_spawns_are_refused(self):
        eng = SimulationEngine(seed=3, config_overrides={"evolution_mode": "single_learner"})
        eng.step()
        before = len(eng.organisms)
        eng.spawn_organism(5, 5)
        self.assertLessEqual(len(eng.organisms), max(1, before))

    def test_config_has_no_population_keys(self):
        import json

        with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        for key in ("max_organisms", "open_mode", "fission", "species", "population"):
            self.assertFalse([k for k in cfg if key in k.lower()], key)
        self.assertEqual(cfg["evolution_mode"], "v2")

    def test_version_is_alpha4(self):
        from core.version import __version__

        self.assertEqual(__version__, "2.0.0-alpha.4")

    def test_snapshot_round_trip_of_the_learner(self):
        import tempfile

        eng = SimulationEngine(seed=5, config_overrides={"evolution_mode": "single_learner"})
        for _ in range(60):
            eng.step()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            eng.save_snapshot(path)
            eng2 = SimulationEngine(seed=6, config_overrides={"evolution_mode": "single_learner"})
            eng2.load_snapshot(path)
            self.assertEqual(eng2.tick_count, eng.tick_count)
            self.assertLessEqual(len(eng2.organisms), 1)

    def test_v2_runs_and_survives_many_ticks(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy missing")
        eng = SimulationEngine(seed=2)
        for _ in range(1500):
            eng.step()
        self.assertLessEqual(len(eng.organisms), 1)

    def test_learner_mode_does_not_import_numpy_brain_stack_for_v2(self):
        eng = SimulationEngine(seed=1, config_overrides={"evolution_mode": "single_learner"})
        self.assertFalse(eng.v2_mode)


if __name__ == "__main__":
    unittest.main()
