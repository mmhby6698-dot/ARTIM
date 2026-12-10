"""alpha.6 ecology: food never goes extinct, toxic is capped and decays."""

import unittest

from world.v2_world import FOOD, TOXIC, V2World


def counts(w):
    return sum(1 for v in w.cells if v == FOOD), sum(1 for v in w.cells if v == TOXIC)


class EcologyTests(unittest.TestCase):
    def run_world(self, level, ticks, seed=4, cfg=None):
        c = {"v2_level": level}
        c.update(cfg or {})
        w = V2World(c, seed=seed)
        lo = 10 ** 9
        for _ in range(ticks):
            w.energy = 100.0
            w.step((0, 0, 0))
            f, _x = counts(w)
            lo = min(lo, f)
        return w, lo

    def test_food_recovers_from_total_extinction(self):
        w = V2World({"v2_level": 1}, seed=2)
        for i, v in enumerate(w.cells):
            if v in (FOOD, TOXIC):
                w.cells[i] = 0
        for _ in range(3000):
            w.energy = 100.0
            w.step((0, 0, 0))
        f, _x = counts(w)
        target = 0.04 * w.size * w.size
        self.assertGreaterEqual(f, 0.5 * target)

    def test_toxic_share_is_capped_at_every_level(self):
        for level in (1, 2, 3, 4):
            w, lo = self.run_world(level, 6000)
            f, x = counts(w)
            self.assertGreater(lo, 0, level)
            share = x / float(max(1, f + x))
            self.assertLessEqual(share, 0.15 + 0.05, (level, f, x))

    def test_world_flooded_with_toxic_is_cleaned_down_to_the_cap(self):
        w = V2World({"v2_level": 1}, seed=7)
        for i in range(0, len(w.cells), 3):
            if w.cells[i] == 0:
                w.cells[i] = TOXIC
        for _ in range(200):
            w.energy = 100.0
            w.step((0, 0, 0))
        f, x = counts(w)
        self.assertLessEqual(x / float(max(1, f + x)), 0.2)

    def test_level_zero_has_no_toxic(self):
        w, lo = self.run_world(0, 3000)
        self.assertEqual(counts(w)[1], 0)
        self.assertGreater(lo, 0)

    def test_sensor_layout_is_unchanged(self):
        self.assertEqual(V2World({}, seed=1).obs_dim(7), 4 * 7 + 27 + 10)


class SeedTests(unittest.TestCase):
    def test_level_four_seeds_do_not_flood_the_world_or_erase_food(self):
        from world.v2_world import SEED

        w = V2World({"v2_level": 4}, seed=9)
        worst_food = 10 ** 9
        for t in range(60000):
            w.energy = 100.0
            w.step((0, 0, 0))
            if t > 5000:
                worst_food = min(worst_food, sum(1 for v in w.cells if v == FOOD))
        seeds = sum(1 for v in w.cells if v == SEED)
        self.assertLessEqual(seeds, 0.03 * w.size * w.size + 5)
        self.assertGreater(worst_food, 20)


if __name__ == "__main__":
    unittest.main()
