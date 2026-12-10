"""alpha.12: three organisms, hearing, shared-food / group predator / together-eat, bio removed."""

import json
import os
import tempfile
import unittest

import numpy as np

from core import brain_io
from core.v2_runner import V2Runner
from world.v2_world import FOOD, SHARED, V2World, HEARING_DIM, N_SYMBOLS

USER_BRAIN = os.environ.get("ARTIM_USER_BRAIN", "/workspace/artim-experiments/user_brain_lvl4.npz")


class MultiOrgWorldTests(unittest.TestCase):
    def test_three_organisms_step(self):
        w = V2World({"v2_size": 24, "v2_n_orgs": 3}, seed=1)
        self.assertEqual(w.n_orgs, 3)
        self.assertEqual(len(w.orgs), 3)
        dim = w.obs_dim(7)
        self.assertEqual(dim, 4 * 7 + 27 + HEARING_DIM)
        self.assertEqual(len(w.observe(7, org_index=0)), dim)
        results = w.step([(0, 0, 0), (1, 0, 0), (2, 0, 0)])
        self.assertEqual(len(results), 3)
        self.assertTrue(all(isinstance(r, tuple) and len(r) == 2 for r in results))

    def test_hearing_inputs_appended(self):
        w = V2World({"v2_size": 20, "v2_n_orgs": 2, "v2_hear_radius": 10, "v2_hear_duration": 5}, seed=2)
        w.orgs[0].x, w.orgs[0].y = 5, 5
        w.orgs[1].x, w.orgs[1].y = 6, 5
        before = w.observe(7, org_index=1)[-HEARING_DIM:]
        self.assertEqual(before, [0.0] * HEARING_DIM)
        w.step([(0, 0, 4), (0, 0, 0)])  # org0 emits symbol 3
        heard = w.observe(7, org_index=1)[-HEARING_DIM:]
        self.assertGreater(heard[3], 0.0)
        self.assertNotEqual(heard[N_SYMBOLS], 0.0)  # dx toward emitter or near

    def test_shared_food_needs_neighbours(self):
        w = V2World({"v2_size": 20, "v2_n_orgs": 3, "v2_shared_min_orgs": 2, "v2_group_radius": 2}, seed=3)
        w.cells = [0] * (20 * 20)
        w.orgs[0].x, w.orgs[0].y = 4, 4
        w.orgs[1].x, w.orgs[1].y = 15, 15
        w.orgs[2].x, w.orgs[2].y = 16, 16
        w.cells[w.idx(4, 4)] = SHARED
        w.step([(0, 0, 0)] * 3)
        self.assertEqual(w.cells[w.idx(4, 4)], SHARED)
        self.assertGreaterEqual(w.counters.get("shared_locked", 0), 1)
        # bring a neighbour close
        w.orgs[1].x, w.orgs[1].y = 4, 5
        w.step([(0, 0, 0)] * 3)
        self.assertEqual(w.cells[w.idx(4, 4)], 0)
        self.assertGreaterEqual(w.counters.get("eat_shared", 0), 1)

    def test_predator_skips_grouped_organism(self):
        w = V2World({"v2_size": 20, "v2_n_orgs": 2, "v2_group_radius": 2,
                     "v2_predator_drain": 20.0, "v2_group_predator_protect": True}, seed=4)
        w.set_level(2)
        w.predators = [[5, 5]]
        w.orgs[0].x, w.orgs[0].y = 5, 5
        w.orgs[0].energy = 100
        w.orgs[1].x, w.orgs[1].y = 5, 6  # neighbour
        w.orgs[1].energy = 100
        e0 = w.orgs[0].energy
        # force contact path without movement drain noise: call _world_tick after placing
        for _ in range(6):
            w.tick += 1
            w._world_tick()
        self.assertGreaterEqual(w.counters.get("group_blocked_predator", 0), 1)
        # alone: move neighbour away
        w.counters.pop("predator_contact", None)
        w.orgs[1].x, w.orgs[1].y = 15, 15
        e1 = w.orgs[0].energy
        for _ in range(8):
            w.tick += 1
            w._world_tick()
        self.assertGreaterEqual(w.counters.get("predator_contact", 0), 1)
        self.assertLess(w.orgs[0].energy, e1)

    def test_together_eating_pleasure(self):
        w = V2World({"v2_size": 20, "v2_n_orgs": 2, "v2_group_radius": 2,
                     "v2_together_eat_bonus": 0.4, "v2_food_energy": 0.0, "v2_base_drain": 0.0,
                     "v2_move_cost": 0.0}, seed=5)
        w.cells = [0] * (20 * 20)
        w.orgs[0].x, w.orgs[0].y = 3, 3
        w.orgs[1].x, w.orgs[1].y = 3, 4
        w.cells[w.idx(3, 3)] = FOOD
        results = w.step([(0, 0, 0), (0, 0, 0)])
        self.assertGreaterEqual(w.counters.get("together_eat", 0), 1)
        self.assertGreaterEqual(results[0][0], 0.35)


class MultiOrgRunnerTests(unittest.TestCase):
    def test_runner_three_brains(self):
        r = V2Runner({"v2_size": 20, "v2_n_orgs": 3, "v2_auto_advance": False}, seed=6)
        self.assertEqual(r.n_orgs, 3)
        self.assertEqual(len(r.brains), 3)
        for _ in range(30):
            r.step()
        self.assertEqual(r.tick, 30)
        r.select(2)
        self.assertEqual(r.selected, 2)
        self.assertIs(r.brain, r.brains[2])

    def test_bio_removed(self):
        self.assertFalse(os.path.exists(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "cognition", "v2", "bio_brain.py")))
        r = V2Runner({"v2_size": 16, "v2_n_orgs": 1}, seed=1)
        with self.assertRaises(ValueError):
            r.start_fresh_brain("bio")
        # loading a bio header fails clearly
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bio.npz")
            header = {"format": "artim-brain", "format_version": 2, "kind": "bio",
                      "genome": {"hidden": 8, "wm_hidden": 4, "eye_rays": 7, "eye_fov": 1.6, "eye_range": 8},
                      "layout": {"obs_dim": 55, "hidden": 8, "wm_hidden": 4},
                      "hyper": {}, "curriculum": {"level": 0}, "stats": {}, "optional": {}, "growth": {}}
            np.savez_compressed(path, header=np.array(json.dumps(header)),
                                p__Wx=np.zeros((8, 55)))
            with self.assertRaises(brain_io.BrainFileError) as cm:
                r.load_brain(path)
            self.assertIn("شبیه مغز زنده", str(cm.exception))

    @unittest.skipUnless(os.path.isfile(USER_BRAIN), "user brain missing")
    def test_old_brain_zero_pad_same_logits(self):
        from cognition.v2.brain import V2Brain, HEADS
        header, arrays, _ = brain_io.read_brain_file(USER_BRAIN)
        old_dim = int(header["layout"]["obs_dim"])
        g = dict(header["genome"])
        g.setdefault("obs_norm", False)
        g.setdefault("adv_norm", False)
        old_b = V2Brain(old_dim, g, seed=1, learning=False)
        for name in old_b.p:
            src = arrays.get("p__" + name)
            if src is not None and src.shape == old_b.p[name].shape:
                old_b.p[name] = src.astype(float).copy()
        r = V2Runner({"v2_size": 48, "v2_n_orgs": 1, "v2_auto_advance": False, "v2_learning": False}, seed=1)
        r.load_brain(USER_BRAIN, restore_level=True)
        new_b = r.brain
        self.assertEqual(new_b.H, old_b.H)
        self.assertTrue(np.allclose(new_b.p["Wx"][:, old_dim:], 0.0))
        rng = np.random.RandomState(0)
        for _ in range(25):
            x_old = rng.randn(old_dim) * 0.5
            x_new = np.concatenate([x_old, np.zeros(new_b.obs_dim - old_dim)])
            old_b.h[:] = 0
            old_b.a_prev[:] = 0
            new_b.h[:] = 0
            new_b.a_prev[:] = 0
            h1 = old_b._core(x_old, old_b.h, old_b.a_prev)
            h2 = new_b._core(x_new, new_b.h, new_b.a_prev)
            self.assertTrue(np.allclose(h1, h2))
            for name, n in HEADS:
                self.assertTrue(np.allclose(
                    old_b.p["W_" + name].dot(h1) + old_b.p["b_" + name],
                    new_b.p["W_" + name].dot(h2) + new_b.p["b_" + name]))


if __name__ == "__main__":
    unittest.main()
