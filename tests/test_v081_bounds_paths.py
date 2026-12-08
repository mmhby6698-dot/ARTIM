"""v0.8.1 regressions: bounded memory, project-relative paths, atomic saves, defaults."""

import json
import os
import tempfile
import unittest
from unittest import mock

from core.config import DEFAULT_CONFIG, load_config
from core.engine import SimulationEngine
from core.paths import PROJECT_ROOT, resolve_path
from core.version import __version__
from storage.archive import ArchiveStore
from storage.history import BoundedIdSet, HistoryManager
from storage.persistence import Persistence


class BoundedStructureTests(unittest.TestCase):
    def test_dead_archive_is_bounded(self):
        history = HistoryManager(dead_limit=10)
        for index in range(100):
            history.archive_organism({"id": index})
        self.assertEqual(len(history.dead_archive), 10)
        self.assertEqual(history.dead_archive[-1]["id"], 99)
        self.assertEqual(history.dead_archive[0]["id"], 90)

    def test_bounded_id_set_drops_the_oldest(self):
        ids = BoundedIdSet(limit=3)
        for item in "abcde":
            ids.add(item)
        self.assertEqual(len(ids), 3)
        self.assertNotIn("a", ids)
        self.assertIn("e", ids)
        ids.add("c")  # refreshing keeps it newest
        ids.add("f")
        self.assertIn("c", ids)
        self.assertNotIn("d", ids)

    def test_engine_uses_configured_caps(self):
        engine = SimulationEngine(
            seed=1,
            archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
            config_overrides={"dead_archive_limit": 7, "archived_id_limit": 9},
        )
        self.assertEqual(engine.history.dead_archive.maxlen, 7)
        self.assertEqual(engine._archived.limit, 9)

    def test_long_run_keeps_memory_structures_bounded(self):
        # Small caps make the pruning visible within a fast run: with a tiny world and
        # no diversity floor the population dies and is re-seeded from the floor, so
        # many organisms are archived in a few hundred ticks.
        engine = SimulationEngine(
            seed=3,
            archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
            config_overrides={
                "dead_archive_limit": 25,
                "archived_id_limit": 40,
                "genealogy_memory_limit": 60,
                "species_floor": 10,
                "initial_organisms": 30,
                "max_organisms": 60,
            },
        )
        for _ in range(400):
            engine.step()
        self.assertLessEqual(len(engine.history.dead_archive), 25)
        self.assertLessEqual(len(engine._archived), 40)
        self.assertLessEqual(len(engine.genealogy.nodes), 60)
        self.assertLessEqual(len(engine.dead_organisms), 500)
        self.assertLessEqual(len(engine.error_log), 200)
        self.assertGreater(engine.tick_count, 0)


class DefaultsTests(unittest.TestCase):
    def test_species_floor_default_is_nonzero_everywhere(self):
        self.assertEqual(DEFAULT_CONFIG["species_floor"], 10)
        with open(os.path.join(PROJECT_ROOT, "config.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["species_floor"], 10)

    def test_default_population_survives_a_long_run(self):
        engine = SimulationEngine(
            seed=1,
            archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        )
        for _ in range(300):
            engine.step()
        self.assertGreater(len(engine.organisms), 0)

    def test_version_is_declared_once(self):
        # bumped intentionally (0.15.1)
        self.assertEqual(__version__, "2.0.0-alpha.2")


class PathTests(unittest.TestCase):
    def test_relative_paths_resolve_to_the_project_root(self):
        self.assertEqual(resolve_path("archive"), os.path.join(PROJECT_ROOT, "archive"))
        self.assertTrue(os.path.isabs(resolve_path("config.json")))

    def test_absolute_paths_are_untouched(self):
        absolute = os.path.abspath(os.path.join(tempfile.gettempdir(), "x.json"))
        self.assertEqual(resolve_path(absolute), absolute)

    def test_config_loads_regardless_of_working_directory(self):
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as elsewhere:
            os.chdir(elsewhere)
            try:
                config = load_config("config.json")
                engine = SimulationEngine(
                    seed=1, config_overrides={"archive_enabled": False}
                )
                self.assertEqual(os.path.dirname(engine.archive.directory), PROJECT_ROOT)
                self.assertEqual(os.listdir(elsewhere), [])
            finally:
                os.chdir(previous)
        self.assertEqual(config["world_width"], 50)


class AtomicSaveTests(unittest.TestCase):
    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state.json")
            self.assertTrue(Persistence.save_state(path, {"a": [1, 2, "سلام"]}))
            self.assertEqual(Persistence.load_state(path), {"a": [1, 2, "سلام"]})
            self.assertEqual(os.listdir(directory), ["state.json"])

    def test_failed_save_keeps_the_previous_file_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state.json")
            Persistence.save_state(path, {"v": 1})
            with mock.patch("storage.persistence.json.dump", side_effect=OSError("disk full")):
                self.assertFalse(Persistence.save_state(path, {"v": 2}))
            self.assertEqual(Persistence.load_state(path), {"v": 1})
            self.assertEqual(os.listdir(directory), ["state.json"])

    def test_unserialisable_state_does_not_corrupt_the_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "state.json")
            Persistence.save_state(path, {"v": 1})
            self.assertFalse(Persistence.save_state(path, {"v": object()}))
            self.assertEqual(Persistence.load_state(path), {"v": 1})

    def test_snapshot_round_trip_through_the_engine(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = SimulationEngine(seed=2, archive=ArchiveStore(directory=directory, enabled=False))
            for _ in range(5):
                engine.step()
            path = os.path.join(directory, "snap.json")
            self.assertTrue(engine.save_snapshot(path))
            other = SimulationEngine(seed=9, archive=ArchiveStore(directory=directory, enabled=False))
            self.assertTrue(other.load_snapshot(path))
            self.assertEqual(other.tick_count, 5)


if __name__ == "__main__":
    unittest.main()
