"""v0.16: torus topology, persistent resource ecology, open-mode integrity,
observation-only metrics."""

import inspect
import math
import random
import tempfile
import unittest

from cognition.contract import Action
from core.config import DEFAULT_CONFIG, load_config
from core.engine import SimulationEngine
from core.observation import ObservationRecorder
from storage.archive import ArchiveStore
from world.ecology import ResourceEcology
from world.environment import Environment
from world.signals import SignalField
from world.topology import Topology, normalize_topology
from world.traces import TraceField


def make(seed=11, mode="open", **overrides):
    tmp = tempfile.mkdtemp(prefix="v016_")
    cfg = {"evolution_mode": mode, "archive_enabled": False, "champions_dir": tmp,
           "champion_autosave_on_extinction": False}
    cfg.update(overrides)
    return SimulationEngine(seed=seed, archive=ArchiveStore(directory=tmp, enabled=False), config_overrides=cfg)


class TopologyTests(unittest.TestCase):
    def test_torus_wraps_and_uses_minimum_image(self):
        t = Topology(10, 8, "torus")
        self.assertEqual(t.step(9, 0, 1, -1)[:2], (0, 7))
        self.assertEqual(t.step(0, 7, -1, 1)[:2], (9, 0))
        self.assertFalse(t.step(9, 0, 1, 0)[2])
        self.assertEqual(t.delta(0, 0, 9, 7), (-1, -1))
        self.assertAlmostEqual(t.distance((0, 0), (9, 0)), 1.0)
        self.assertAlmostEqual(t.distance((1, 1), (8, 6)), math.hypot(3, 3))
        self.assertEqual(t.direction(0, 3, 9, 3), (-1.0, 0.0))
        self.assertEqual(t.normalize(-1, 9), (9, 1))

    def test_bounded_clamps_and_reports_edge(self):
        t = Topology(10, 8, "bounded")
        self.assertEqual(t.step(9, 0, 1, -1), (9, 0, True))
        self.assertEqual(t.step(3, 3, 1, 0), (4, 3, False))
        self.assertAlmostEqual(t.distance((0, 0), (9, 0)), 9.0)
        self.assertEqual(t.normalize(-4, 99), (0, 7))

    def test_reflective_bounces(self):
        t = Topology(10, 8, "reflective")
        self.assertEqual(t.step(0, 4, -1, 0), (1, 4, True))
        self.assertEqual(t.step(9, 7, 1, 1), (8, 6, True))

    def test_aliases_and_default(self):
        self.assertEqual(normalize_topology("wrap"), "torus")
        self.assertEqual(normalize_topology("clamp"), "bounded")
        self.assertEqual(normalize_topology("nonsense"), "torus")
        self.assertEqual(DEFAULT_CONFIG["world_topology"], "torus")
        self.assertEqual(load_config("config.json")["world_topology"], "torus")

    def test_cells_within_distinct_and_bounded_skips_outside(self):
        torus = Topology(5, 5, "torus")
        cells = [c for c, _d in torus.cells_within(0, 0, 4)]
        self.assertEqual(len(cells), len(set(cells)))
        self.assertTrue(all(0 <= x < 5 and 0 <= y < 5 for x, y in cells))
        bounded = Topology(20, 20, "bounded")
        cells = [c for c, _d in bounded.cells_within(0, 0, 2)]
        self.assertTrue(all(x >= 0 and y >= 0 for x, y in cells))
        self.assertIn((2, 0), cells)

    def test_edge_distance(self):
        t = Topology(10, 10, "torus")
        self.assertEqual(t.edge_distance(0, 5), 0)
        self.assertEqual(t.edge_distance(5, 5), 4)


class WrapAwareWorldTests(unittest.TestCase):
    def setUp(self):
        self.eng = make(seed=21, rich_world=False, open_overrides={}, world_width=30, world_height=20,
                        resource_ecology=False, open_initial_organisms=4)
        self.env = self.eng.env
        self.env.resources.clear()
        self.env.resource_kinds.clear()
        self.a, self.b = self.eng.organisms[0], self.eng.organisms[1]
        for org in self.eng.organisms[2:]:
            org.alive = False
        self.eng.organisms = [self.a, self.b]










class EcologyTests(unittest.TestCase):
    def _env(self, **params):
        env = Environment(width=60, height=60, rng=random.Random(5), rich_world=True, topology="torus")
        env.resources.clear()
        env.resource_kinds.clear()
        eco = ResourceEcology(params)
        env.ecology = eco
        eco.generate(env)
        return env, eco

    def test_regrowth_is_local_and_capped(self):
        env, eco = self._env(ecology_background_spawn=0, ecology_season_amplitude=0.0, ecology_drift_interval=0,
                             ecology_decay_interval=0)
        for tick in range(1, 2001):
            eco.tick(env, tick)
        self.assertTrue(env.resources)
        for pos, amount in env.resources.items():
            self.assertLessEqual(amount, eco.cell_cap + 1e-9)
            near = min(env.topology.distance(pos, (p["x"], p["y"])) for p in eco.patches)
            self.assertLessEqual(near, max(p["radius"] for p in eco.patches) + 1.0)

    def test_depleted_patch_recovers_slowly(self):
        env, eco = self._env(ecology_background_spawn=0, ecology_season_amplitude=0.0, ecology_drift_interval=0,
                             ecology_patch_count=1)
        for tick in range(1, 501):
            eco.tick(env, tick)
        full = sum(env.resources.values())
        env.resources.clear()
        env.resource_kinds.clear()
        eco.tick(env, 505)
        self.assertLess(sum(env.resources.values()), full * 0.2)
        for tick in range(506, 1006):
            eco.tick(env, tick)
        self.assertGreater(sum(env.resources.values()), 0)

    def test_patches_drift_slowly_and_seasons_vary(self):
        env, eco = self._env(ecology_drift_fraction=1.0, ecology_drift_interval=40, ecology_turn_chance=0.0)
        start = [(p["x"], p["y"]) for p in eco.patches]
        for tick in range(1, 401):
            eco.tick(env, tick)
        for (sx, sy), patch in zip(start, eco.patches):
            moved = env.topology.distance((sx, sy), (patch["x"], patch["y"]))
            self.assertGreater(moved, 0)
            self.assertLessEqual(moved, 10 * math.sqrt(2) + 1e-6)  # one cell per 40 ticks
        patch = eco.patches[0]
        factors = [eco.season_factor(patch, t) for t in range(0, eco.season_length, 100)]
        self.assertGreater(max(factors) - min(factors), 0.5)

    def test_food_spoils_slowly(self):
        env, eco = self._env(ecology_patch_count=0, ecology_background_spawn=0)
        env.add_resource((3, 3), 5, kind="food")
        for tick in range(1, 81):
            eco.tick(env, tick)
        self.assertEqual(env.resources.get((3, 3)), 1)
        for tick in range(81, 101):
            eco.tick(env, tick)
        self.assertNotIn((3, 3), env.resources)

    def test_round_trip(self):
        env, eco = self._env()
        data = eco.to_dict()
        again = ResourceEcology.from_dict(data)
        self.assertEqual(again.patches, eco.patches)
        self.assertEqual(again.params(), eco.params())



class OpenDefaultsAndIntegrityTests(unittest.TestCase):

    def test_explicit_overrides_beat_open_defaults(self):
        eng = make(seed=42, world_width=40)
        self.assertEqual(eng.env.width, 40)




    def test_observation_does_not_change_the_run(self):
        a = make(seed=45, open_overrides={}, world_topology="torus", resource_ecology=True, world_width=40,
                 world_height=40, open_initial_organisms=12)
        b = make(seed=45, open_overrides={}, world_topology="torus", resource_ecology=True, world_width=40,
                 world_height=40, open_initial_organisms=12)
        b.observation = None  # recorder removed entirely
        for _ in range(150):
            a.step()
            b.step()
        # (organism ids are uuids, so compare the physical state only)
        self.assertEqual([(o.x, o.y, round(o.energy, 6), o.age) for o in a.organisms],
                         [(o.x, o.y, round(o.energy, 6), o.age) for o in b.organisms])
        self.assertEqual(sorted(a.env.resources.items()), sorted(b.env.resources.items()))


class PersistenceAndGuiTests(unittest.TestCase):
    def test_engine_save_load_keeps_topology_ecology_observation(self):
        eng = make(seed=61, open_overrides={}, world_width=30, world_height=30, resource_ecology=True,
                   open_initial_organisms=6)
        for _ in range(20):
            eng.step()
        data = eng.to_dict()
        other = make(seed=62, open_overrides={}, world_topology="bounded", resource_ecology=False)
        other.from_dict(data)
        self.assertEqual(other.env.topology_mode, "torus")
        self.assertIsNotNone(other.env.ecology)
        self.assertEqual(other.env.ecology.patches, eng.env.ecology.patches)
        self.assertEqual(other.observation.totals["organism_ticks"], eng.observation.totals["organism_ticks"])



if __name__ == "__main__":
    unittest.main()
