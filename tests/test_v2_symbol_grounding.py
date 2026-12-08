"""v2.0.0-alpha.3: symbol grounding (hidden presence, delayed food, symbol discrimination)."""

import random
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from core.v2_symbol_test import SymbolGroundingTest
from world.v2_world import FOOD, V2World

if np is not None:
    from cognition.v2.brain import V2Brain

PRES = 4 * 7 + 3 + 3 + 1 + 1  # offset of the presence block for 7 rays


class SymbolGroundingTests(unittest.TestCase):
    def test_presence_hidden_when_flag_off(self):
        for visible in (True, False):
            w = V2World({"v2_size": 20, "v2_presence_visible": visible}, seed=1)
            w.cells = [0] * 400
            w.x, w.y, w.facing = 5, 10, 1
            w.set_presence(8, 10)  # right in front of the eye
            o = w.observe(7, 1.6, 8)
            seen_by_eye = any(o[4 * k:4 * k + 3] == [0.9, 0.3, 0.9] for k in range(7))
            self.assertEqual(o[PRES + 2], 1.0 if visible else 0.0)
            self.assertEqual(seen_by_eye, visible)
        self.assertTrue(V2World({"v2_size": 8}).cfg["v2_presence_visible"])  # default: visible

    def test_delayed_food_protocol_wiring(self):
        w = V2World({"v2_size": 24, "v2_presence_visible": False, "v2_food_density": 0.0}, seed=2)
        test = SymbolGroundingTest(w, rewarded=3, decoy=5, period=50, delay=8)
        food_after = {}
        for t in range(400):
            test.before_step(t)
            if t % 50 == 0:
                spot = (w.x, w.y)
                sym = w.human_symbol
            if t % 50 == 8:
                food_after.setdefault(sym, []).append(w.cells[w.idx(*spot)] == FOOD)
            w.energy = 100.0
            w.step((0, 0, 0))  # stay still: always at the spot
        self.assertTrue(all(food_after[3]))
        self.assertFalse(any(food_after[5]))
        s = test.summary()
        self.assertEqual(s["3"]["n"], 4)
        self.assertEqual(s["3"]["rate"], 1.0)
        self.assertEqual(s["5"]["rate"], 1.0)  # measured the same way for the decoy
        swapped = SymbolGroundingTest(V2World({"v2_size": 12}, seed=3), rewarded=5, decoy=3)
        swapped.before_step(0)
        self.assertEqual(swapped.world.human_symbol, 5)
        self.assertEqual(len(swapped.world.food_events), 1)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_agent_learns_to_tell_two_symbols_apart(self):
        def run(learning, rewarded=3, decoy=5):
            b = V2Brain(8, {"hidden": 16, "window": 24, "lr": 0.01, "curiosity": 0.0, "entropy": 0.003},
                        seed=4, learning=learning)
            rng = random.Random(5)
            hits = []
            for _ in range(2500):
                sym = rng.choice((rewarded, decoy))
                for t in range(6):  # decaying one-hot symbol trace, then act
                    x = np.zeros(8)
                    x[sym] = 1.0 - t / 6.0
                    move = b.act(x)[0]
                    if t < 5:
                        b.observe(0.0, False)
                want = 0 if sym == rewarded else 1  # stay after one symbol, step after the other
                ok = move == want
                b.observe(1.0 if ok else 0.0, True)
                hits.append(ok)
            return sum(hits[-500:]) / 500.0
        self.assertGreater(run(True), 0.85)
        self.assertGreater(run(True, rewarded=5, decoy=3), 0.85)  # swapped meaning is learned too
        self.assertLess(run(False), 0.4)

    def test_easier_night_params(self):
        w = V2World({"v2_size": 12, "v2_level": 1}, seed=6)
        nights = 0
        for _ in range(600):
            nights += w.is_night()
            w.tick += 1
        self.assertAlmostEqual(nights / 600.0, w.cfg["v2_night_fraction"], delta=0.02)


if __name__ == "__main__":
    unittest.main()
