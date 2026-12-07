"""v0.13: richer world physics (terrain, resources, cycle, contact) — no fitness."""

import ast
import inspect
import random
import tempfile
import unittest

from cognition import open_net
from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from world import rich as rich_mod
from world.environment import Environment
from world.rich import (
    TERRAIN_HAZARD,
    contact_transfer,
    day_phase,
    generate_terrain,
    night_factor,
    pick_resource_kind,
)


def make(seed=5, **overrides):
    cfg = {
        "evolution_mode": "open",
        "archive_enabled": False,
        "champions_dir": tempfile.mkdtemp(prefix="rich_"),
        "rich_world": True,
        "storm_interval": 40,
        "contact_energy_enabled": True,
    }
    cfg.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=cfg,
    )


class RichPhysicsUnitTests(unittest.TestCase):
    def test_terrain_generation_has_variety(self):
        grid = generate_terrain(30, 30, random.Random(1), blob_count=10)
        codes = {cell for row in grid for cell in row}
        self.assertIn(0, codes)
        self.assertGreaterEqual(len(codes), 2)

    def test_resource_kind_weights_and_energy(self):
        rng = random.Random(2)
        picks = {pick_resource_kind(rng) for _ in range(200)}
        self.assertTrue({"food", "rich", "toxic"} <= picks)
        env = Environment(10, 10, random.Random(3), rich_world=True)
        env.add_resource((1, 1), 10, kind="toxic")
        self.assertLess(env.energy_for_resource((1, 1), 2), 0)
        env.add_resource((2, 2), 10, kind="rich")
        self.assertGreater(env.energy_for_resource((2, 2), 2), env.energy_for_resource((2, 2), 2, fallback_per_unit=3) - 1)

    def test_day_night_and_storm(self):
        self.assertAlmostEqual(day_phase(50, 100), 0.5)
        self.assertGreater(night_factor(0.5), 0.9)
        env = Environment(8, 8, random.Random(4), rich_world=True)
        env.storm_interval = 10
        env.storm_drain = 3
        # force a storm window
        env.storm_until = 20
        env.current_tick = 15
        self.assertTrue(env.storm_active())
        self.assertGreaterEqual(env.local_drain((0, 0)), 3)

    def test_contact_transfer_symmetric_rule(self):
        da, db = contact_transfer(200, 50, ratio=1.25, steal=10, fraction=0.2)
        self.assertGreater(da, 0)
        self.assertEqual(da, -db)
        da, db = contact_transfer(100, 90)
        self.assertEqual((da, db), (0.0, 0.0))


class RichWorldEngineTests(unittest.TestCase):
    def test_open_world_has_terrain_and_kinds(self):
        engine = make()
        self.assertTrue(engine.env.rich_world)
        self.assertTrue(engine.env.terrain)
        engine.env.spawn_resources(40)
        self.assertTrue(set(engine.env.resource_kinds.values()) & {"food", "rich", "toxic"})

    def test_sensors_expose_rich_channels(self):
        engine = make()
        organism = engine.organisms[0]
        # park on a hazard cell if any
        for y, row in enumerate(engine.env.terrain):
            for x, code in enumerate(row):
                if code == TERRAIN_HAZARD:
                    organism.x, organism.y = x, y
                    break
        engine._publish_social_state()
        sensors = organism._sense(engine.env)
        for key in (
            "terrain_fertile", "terrain_barren", "terrain_hazard", "hazard_here",
            "day_phase", "night", "storm", "food_near_food", "neighbor_energy_delta",
        ):
            self.assertIn(key, sensors)
        self.assertIn("hazard", open_net.OPEN_INPUTS)
        self.assertIn("terrain_hazard", open_net.OPEN_INPUTS)

    def test_toxic_food_costs_energy(self):
        engine = make()
        organism = engine.organisms[0]
        engine.env.resources.clear()
        engine.env.resource_kinds.clear()
        engine.env.add_resource((organism.x, organism.y), 20, kind="toxic")
        before = organism.energy
        # rest so we stay put; metabolism still runs
        from cognition.contract import Action
        organism.apply_action(Action((0, 0), rest=True), engine.env)
        self.assertLess(organism.energy, before)

    def test_hazard_drains_energy(self):
        engine = make(hazard_drain=5.0)
        organism = engine.organisms[0]
        # force a hazard cell under the organism (seeded maps may lack one)
        engine.env.terrain[organism.y][organism.x] = TERRAIN_HAZARD
        engine.env.resources.pop((organism.x, organism.y), None)
        before = organism.energy
        from cognition.contract import Action
        organism.apply_action(Action((0, 0), rest=True), engine.env)
        self.assertLessEqual(organism.energy, before - 5.0)

    def test_contact_can_transfer_energy(self):
        engine = make(contact_steal=20.0, contact_fraction=0.5, contact_ratio=1.1)
        a, b = engine.organisms[0], engine.organisms[1]
        a.x = b.x = 3
        a.y = b.y = 3
        a.energy, b.energy = 300.0, 40.0
        engine._resolve_contacts()
        self.assertGreater(a.energy, 300.0 - 1e-6)
        self.assertLess(b.energy, 40.0)

    def test_classic_with_rich_disabled(self):
        engine = SimulationEngine(
            seed=8,
            archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
            config_overrides={"archive_enabled": False, "species_floor": 0, "rich_world": False},
        )
        self.assertFalse(engine.env.rich_world)
        self.assertEqual(engine.env.terrain, [])
        engine.step()

    def test_save_load_keeps_terrain_and_kinds(self):
        engine = make(seed=11)
        engine.env.spawn_resources(5)
        state = engine.to_dict()
        other = make(seed=1)
        other.from_dict(state)
        self.assertEqual(other.env.terrain, engine.env.terrain)
        self.assertEqual(other.env.resource_kinds, engine.env.resource_kinds)
        self.assertTrue(other.env.rich_world)

    def test_no_fitness_in_rich_modules(self):
        names = set()
        for module in (rich_mod,):
            for node in ast.walk(ast.parse(inspect.getsource(module))):
                if isinstance(node, ast.Name):
                    names.add(node.id.lower())
                elif isinstance(node, ast.FunctionDef):
                    names.add(node.name.lower())
        blob = " ".join(sorted(names))
        for word in ("fitness", "reward", "score", "novelty", "tournament"):
            self.assertNotIn(word, blob)


if __name__ == "__main__":
    unittest.main()
