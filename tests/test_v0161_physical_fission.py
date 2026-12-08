"""v0.16.1: physical fission in open mode (energy-threshold split, no brain gate)."""

import random
import tempfile
import unittest

from core.config import DEFAULT_CONFIG, load_config
from core.engine import SimulationEngine
from core.version import __version__
from entity.evolution import EvolutionSystem
from storage.archive import ArchiveStore


def make_open(seed=11, **overrides):
    tmp = tempfile.mkdtemp(prefix="v0161_")
    cfg = {
        "evolution_mode": "open",
        "archive_enabled": False,
        "champions_dir": tmp,
        "champion_autosave_on_extinction": False,
        "open_overrides": {},
        "world_width": 40,
        "world_height": 40,
        "open_initial_organisms": 6,
        "resource_ecology": False,
        "max_organisms": 200,
        "open_fission_energy": 160,
    }
    cfg.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tmp, enabled=False),
        config_overrides=cfg,
    )


class PhysicalFissionDefaultsTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "2.0.0-alpha.3")

    def test_brain_gate_off_by_default_in_open_mode(self):
        self.assertFalse(DEFAULT_CONFIG["open_brain_reproduce"])
        self.assertFalse(load_config("config.json")["open_brain_reproduce"])
        eng = make_open(seed=1)
        self.assertFalse(eng.open_brain_reproduce)
        self.assertFalse(eng.open_reproduce_gate)
        self.assertEqual(eng.open_fission_energy, 160)

    def test_brain_gate_can_be_reenabled(self):
        eng = make_open(seed=2, open_brain_reproduce=True)
        self.assertTrue(eng.open_brain_reproduce)
        self.assertTrue(eng.open_reproduce_gate)


class FissionPhysicsTests(unittest.TestCase):
    def test_threshold_split_and_energy_conserved(self):
        eng = make_open(seed=3, open_fission_energy=200, open_fission_child_fraction=0.5)
        parent = eng.organisms[0]
        # Energy well above threshold so metabolism this tick cannot cancel fission
        for o in eng.organisms[1:]:
            o.energy = 10
            o.alive = True
        parent.energy = 400
        parent.alive = True
        parent_id = parent.id
        before_f = eng.open_fission_count
        eng.step()
        self.assertGreater(eng.open_fission_count, before_f)
        parent = eng.get_organism(parent_id) or parent
        children = [o for o in eng.organisms if o.alive and parent_id in (o.parents or [])]
        self.assertTrue(children)
        child = children[0]
        # Half of ~400 after act: parent and child both around 200 before further costs
        self.assertLess(parent.energy, 400)
        self.assertGreater(parent.energy, 50)
        self.assertGreater(child.energy, 50)
        # Conserved roughly (allow metabolism/brain/local drain on the tick)
        self.assertLess(abs((parent.energy + child.energy) - 400), 80)

    def test_mutation_at_birth(self):
        eng = make_open(seed=4, open_fission_energy=150)
        parent = eng.organisms[0]
        parent.energy = 300
        before = parent.cognition.to_dict()
        eng.step()
        kids = [o for o in eng.organisms if o.alive and o.generation == parent.generation + 1]
        self.assertTrue(kids)
        # At least one child genome differs OR mutation_log says changed (OpenNet always mutates)
        self.assertTrue(any(k.mutation_log and k.mutation_log[-1].get("changed") for k in kids)
                        or any(k.cognition.to_dict() != before for k in kids))

    def test_population_cap_blocks_fission(self):
        eng = make_open(seed=5, open_fission_energy=100, max_organisms=6, open_initial_organisms=6)
        self.assertEqual(len(eng.organisms), 6)
        for o in eng.organisms:
            o.energy = 500
            o.alive = True
        before = eng.open_fission_count
        eng.step()
        self.assertEqual(len(eng.organisms), 6)
        self.assertEqual(eng.open_fission_count, before)

    def test_torus_child_placement_wraps(self):
        eng = make_open(seed=6, world_topology="torus", open_fission_energy=150)
        parent = eng.organisms[0]
        parent.x, parent.y = 0, 0
        parent.energy = 400
        # Deterministic nearby placement via EvolutionSystem then normalize
        child = EvolutionSystem.reproduce(
            parent, mutation_rate=0.3, limits=eng.limits, rng=random.Random(0),
            threshold=150, energy_cost=100, child_energy=100, tick=1,
        )
        child.x, child.y = -1, -1
        child.x, child.y = eng.env.normalize_pos((child.x, child.y))
        self.assertEqual((child.x, child.y), (eng.env.width - 1, eng.env.height - 1))
        # Engine path also wraps
        for o in eng.organisms[1:]:
            o.energy = 1
        parent.energy = 400
        parent.x, parent.y = 0, 0
        eng.step()
        for o in eng.organisms:
            self.assertTrue(0 <= o.x < eng.env.width)
            self.assertTrue(0 <= o.y < eng.env.height)

    def test_half_half_fraction_knob(self):
        eng = make_open(seed=7, open_fission_energy=200, open_fission_child_fraction=0.25)
        parent = eng.organisms[0]
        pid = parent.id
        for o in eng.organisms[1:]:
            o.energy = 1
        parent.energy = 400
        eng.step()
        kids = [o for o in eng.organisms if o.alive and pid in (o.parents or [])]
        self.assertTrue(kids)
        parent = eng.get_organism(pid) or parent
        # Child fraction 0.25 of ~400 => ~100; parent keeps ~300 (minus tick costs)
        self.assertLess(kids[0].energy, 140)
        self.assertGreater(parent.energy, 200)

    def test_brain_gate_blocks_when_reenabled_and_brain_silent(self):
        eng = make_open(seed=8, open_brain_reproduce=True, open_fission_energy=100)
        # Founder brains have random reproduce bias; force silence via empty outputs path:
        # set energy high but stub wants_reproduce to False
        for o in eng.organisms:
            o.energy = 500
            o.cognition.wants_reproduce = lambda: False
        before = eng.open_fission_count
        pop = len(eng.organisms)
        eng.step()
        self.assertEqual(eng.open_fission_count, before)
        self.assertEqual(len(eng.organisms), pop)

    def test_observation_counts_fissions(self):
        eng = make_open(seed=9, open_fission_energy=120)
        for o in eng.organisms:
            o.energy = 250
        eng.step()
        obs = eng.open_observation_stats()
        self.assertGreaterEqual(obs["fission_count"], 1)
        self.assertIn("fission", eng.env.action_counts)

    def test_fissions_occur_in_short_run(self):
        eng = make_open(seed=10, open_fission_energy=150, open_initial_organisms=10,
                        resource_ecology=True, initial_resources=80)
        for _ in range(800):
            eng.step()
            if eng.open_fission_count > 0:
                break
        self.assertGreater(eng.open_fission_count, 0)
        gens = [o.generation for o in eng.organisms if o.alive]
        self.assertTrue(gens)
        # Either someone descended or we had births before extinction/reseed
        self.assertTrue(max(gens) >= 1 or eng.open_fission_count >= 1)


if __name__ == "__main__":
    unittest.main()
