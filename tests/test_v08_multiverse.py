import os
import tempfile
import unittest

from cognition.contract import Limits
from multiverse.manager import MultiverseManager


class MultiverseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.manager = MultiverseManager(directory=self.temp.name, seed=7)

    def tearDown(self):
        self.manager.shutdown()
        self.temp.cleanup()

    def test_default_world_and_independent_ticks(self):
        first = self.manager.active
        second = self.manager.create_world(name="دوم", seed=8)
        self.assertNotEqual(first.id, second.id)
        self.manager.step_world(first.id, 3)
        self.assertEqual(first.engine.tick_count, 3)
        self.assertEqual(second.engine.tick_count, 0)
        self.manager.step_world(second.id, 2)
        self.assertEqual(first.engine.tick_count, 3)
        self.assertEqual(second.engine.tick_count, 2)

    def test_pause_blocks_progress(self):
        world = self.manager.active
        self.manager.pause_world(world.id)
        self.assertEqual(self.manager.step_world(world.id, 5), 0)
        self.assertEqual(world.engine.tick_count, 0)
        self.manager.resume_world(world.id)
        self.assertEqual(self.manager.step_world(world.id, 1), 1)

    def test_fractional_speed_accumulates(self):
        world = self.manager.active
        self.manager.set_speed(world.id, 0.5)
        self.assertEqual(self.manager.advance_world(world.id), 0)
        self.assertEqual(self.manager.advance_world(world.id), 1)
        self.assertEqual(world.engine.tick_count, 1)
        self.manager.set_speed(world.id, 2.0)
        self.assertEqual(self.manager.advance_world(world.id), 2)
        self.assertEqual(world.engine.tick_count, 3)

    def test_branch_is_independent_after_fork(self):
        source = self.manager.active
        self.manager.step_world(source.id, 4)
        branch = self.manager.branch_world(source.id, name="شاخه")
        self.assertEqual(branch.parent_id, source.id)
        self.assertEqual(branch.branch_tick, source.engine.tick_count)
        self.assertEqual(branch.engine.tick_count, source.engine.tick_count)
        branch_before = branch.engine.tick_count
        self.manager.step_world(branch.id, 3)
        self.assertEqual(branch.engine.tick_count, branch_before + 3)
        self.assertEqual(source.engine.tick_count, branch_before)

    def test_save_and_load_world(self):
        world = self.manager.active
        self.manager.step_world(world.id, 2)
        path = self.manager.save_world(world.id)
        self.assertTrue(path and os.path.exists(path))
        loaded = self.manager.load_world_file(path)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.engine.tick_count, world.engine.tick_count)
        self.assertNotEqual(loaded.id, world.id)
        self.assertTrue(os.path.exists(os.path.join(self.temp.name, "index.json")))

    def test_compare_worlds(self):
        first = self.manager.active
        second = self.manager.create_world(name="مقایسه", seed=9)
        self.manager.step_world(second.id, 3)
        report = self.manager.compare_worlds(first.id, second.id)
        self.assertEqual(report["a"]["id"], first.id)
        self.assertEqual(report["b"]["id"], second.id)
        self.assertIn("population", report["differences"])
        self.assertIn("diversity", report["differences"])

    def test_transfer_accepts_compatible_organism(self):
        source = self.manager.active
        target = self.manager.create_world(name="مقصد", seed=12)
        organism = source.engine.organisms[0]
        before_source = len(source.engine.organisms)
        before_target = len(target.engine.organisms)
        report = self.manager.transfer_organism(source.id, target.id, organism.id)
        self.assertTrue(report["accepted"], report.get("reasons"))
        self.assertEqual(len(source.engine.organisms), before_source - 1)
        self.assertEqual(len(target.engine.organisms), before_target + 1)
        self.assertIsNone(source.engine.get_organism(organism.id))
        self.assertIsNotNone(target.engine.get_organism(organism.id))
        self.assertIn("transfer", target.engine.get_organism(organism.id).arch_origin)
        self.assertEqual(len(self.manager.transfer_history()), 1)

    def test_transfer_rejects_law_mismatch(self):
        source = self.manager.active
        target = self.manager.create_world(name="قوانین متفاوت", seed=13)
        target.engine.laws.set_law("energy_per_resource", 99)
        organism = source.engine.organisms[0]
        report = self.manager.transfer_organism(source.id, target.id, organism.id)
        self.assertFalse(report["accepted"])
        self.assertTrue(any("energy_per_resource" in reason for reason in report["reasons"]))
        self.assertIsNotNone(source.engine.get_organism(organism.id))

    def test_transfer_rejects_tiny_execution_budget(self):
        source = self.manager.active
        target = self.manager.create_world(name="بودجه کوچک", seed=14)
        target.engine.limits = Limits(max_components=1, max_connections=1)
        report = self.manager.transfer_organism(source.id, target.id, source.engine.organisms[0].id)
        self.assertFalse(report["accepted"])
        self.assertTrue(any("components" in reason for reason in report["reasons"]))

    def test_transfer_rejects_empty_target(self):
        source = self.manager.active
        target = self.manager.create_world(name="بی‌منبع", seed=15)
        target.engine.env.resources.clear()
        report = self.manager.transfer_organism(source.id, target.id, source.engine.organisms[0].id)
        self.assertFalse(report["accepted"])
        self.assertTrue(any("no resources" in reason for reason in report["reasons"]))

    def test_list_worlds_reports_metrics(self):
        listing = self.manager.list_worlds()
        self.assertEqual(len(listing), 1)
        self.assertIn("metrics", listing[0])
        self.assertTrue(listing[0]["active"])


if __name__ == "__main__":
    unittest.main()
