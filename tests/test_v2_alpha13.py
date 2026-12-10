"""alpha.13: stones/wood removed (obs layout kept), more predators, per-organism stats."""

import os
import unittest

from core.v2_runner import V2Runner
from world.v2_world import FOOD, SEED, STONE, WOOD, V2World

USER_BRAIN = os.environ.get("ARTIM_USER_BRAIN", "/workspace/artim-experiments/user_brain_lvl4.npz")


class Alpha13Tests(unittest.TestCase):
    def test_no_stones_or_wood_at_any_level(self):
        w = V2World({"v2_size": 40}, seed=1)
        for lvl in range(5):
            w.set_level(lvl)
            self.assertFalse(any(v in (STONE, WOOD) for v in w.cells), lvl)
        w.set_level(4)
        for _ in range(400):
            w.step([(0, 0, 0)] * w.n_orgs)
            w.set_level(w.level)
        self.assertFalse(any(v in (STONE, WOOD) for v in w.cells))

    def test_old_save_with_stones_is_cleaned_and_obs_slots_zero(self):
        w = V2World({"v2_size": 24}, seed=2)
        d = w.to_dict()
        for i in range(0, len(d["cells"]), 7):
            d["cells"][i] = STONE if i % 2 else WOOD
        d["orgs"][0][4] = WOOD
        w2 = V2World({"v2_size": 24}, seed=3)
        w2.load(d)
        self.assertFalse(any(v in (STONE, WOOD) for v in w2.cells))
        self.assertNotIn(w2.orgs[0].carry, (STONE, WOOD))
        obs = w2.observe(7)
        blocked_at = 4 * 7 + 3 + 3 + 1 + 1 + 3 + 8 + 1 + 1
        self.assertEqual(obs[blocked_at:blocked_at + 4], [0.0] * 4)
        self.assertEqual(w2.blocked_neighbours(w2.x, w2.y), [0.0] * 4)

    def test_predators_doubled_and_old_saves_upgraded(self):
        w = V2World({"v2_size": 72}, seed=4)
        w.set_level(2)
        self.assertEqual(len(w.predators), 4)
        d = w.to_dict()
        d["predators"] = d["predators"][:2]
        w2 = V2World({"v2_size": 72}, seed=5)
        w2.load(d)
        self.assertEqual(len(w2.predators), 4)
        w2.set_level(1)
        self.assertEqual(len(w2.predators), 0)

    def test_per_org_counters_and_table(self):
        r = V2Runner({"v2_size": 24, "v2_n_orgs": 3, "v2_auto_advance": False}, seed=6)
        w = r.world
        w.cells = [0] * (24 * 24)
        w.orgs[1].x, w.orgs[1].y = 3, 3
        w.cells[w.idx(3, 3)] = FOOD
        w.step([(0, 0, 0), (0, 0, 3), (0, 0, 0)])
        rows = r.org_stats_table()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["eat"], 1)
        self.assertEqual(rows[1]["emit"], 1)
        self.assertEqual(rows[0]["eat"], 0)
        for key in ("energy", "age", "life", "deaths", "neurons", "pred_err", "eat_shared",
                    "together_eat", "group_blocked_predator"):
            self.assertIn(key, rows[0])
        d = w.to_dict()
        w2 = V2World({"v2_size": 24}, seed=7)
        w2.load(d)
        self.assertEqual(w2.org_counters[1].get("eat"), 1)

    @unittest.skipUnless(os.path.exists(USER_BRAIN), "user brain not present")
    def test_user_brain_still_loads_and_runs(self):
        r = V2Runner({"v2_n_orgs": 3}, seed=8)
        r.load_brain(USER_BRAIN)
        for _ in range(500):
            r.step()
        self.assertEqual(r.world.size, 72)


if __name__ == "__main__":
    unittest.main()
