"""v0.15.1: per-era counter reset on reseed, gentler world knobs, canvas edges."""

import tempfile
import unittest

from cognition.contract import Action
from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from world.physics import Physics


def make_open(seed=3, **overrides):
    tmp = tempfile.mkdtemp(prefix="v0151_")
    cfg = {
        "evolution_mode": "single_learner",
        "archive_enabled": False,
        "champions_dir": tmp,
        "champion_autosave_on_extinction": False,
    }
    cfg.update(overrides)
    return SimulationEngine(seed=seed, archive=ArchiveStore(directory=tmp, enabled=False), config_overrides=cfg)


class GentleWorldTests(unittest.TestCase):
    def test_gentle_defaults(self):
        eng = make_open(seed=7)
        self.assertLessEqual(eng.env.hazard_drain, 0.5)
        self.assertLessEqual(eng.env.night_metabolism_bonus, 0.25)
        self.assertLessEqual(float(eng.config.get("rich_brain_cost", 1)), 0.02)
        self.assertGreaterEqual(int(eng.config.get("resource_spawn_rate", 0)), 7)
        toxic = eng.env.resource_table["toxic"]["weight"]
        self.assertLessEqual(toxic, 0.06)

    def test_reseed_energy_knob(self):
        eng = make_open(seed=8, open_reseed_energy=130)
        for org in eng.organisms:
            org.energy = 0
            org.alive = False
        eng.step()
        alive = [o for o in eng.organisms if o.alive]
        self.assertTrue(alive)
        self.assertTrue(all(o.energy >= 129 for o in alive))


class EdgePhysicsTests(unittest.TestCase):
    def test_clamp_keeps_positions_inside_on_all_edges_and_corners(self):
        eng = make_open(seed=9, rich_world=False)
        W, H = eng.env.width, eng.env.height
        org = eng.organisms[0]
        cases = [
            ((0, 0), (-1, 0)), ((0, 0), (0, -1)), ((0, 0), (-1, -1)),
            ((W - 1, 0), (1, 0)), ((W - 1, 0), (0, -1)), ((W - 1, 0), (1, -1)),
            ((0, H - 1), (-1, 0)), ((0, H - 1), (0, 1)), ((0, H - 1), (-1, 1)),
            ((W - 1, H - 1), (1, 0)), ((W - 1, H - 1), (0, 1)), ((W - 1, H - 1), (1, 1)),
        ]
        for start, move in cases:
            org.x, org.y = start
            org.energy = 100
            org.alive = True
            org.apply_action(Action(move), eng.env)
            self.assertTrue(0 <= org.x < W and 0 <= org.y < H, (start, move, org.x, org.y))
            self.assertIn(org, eng.organisms)
            self.assertTrue(org.alive)


    def test_clamp_helper(self):
        self.assertEqual(Physics.clamp_position((-3, 80), 50, 50), (0, 49))


if __name__ == "__main__":
    unittest.main()
