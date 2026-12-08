"""ARTIM v2 brain: gradients, TD, curiosity, memory (numpy required)."""

import random
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover - v2 needs numpy
    np = None

if np is not None:
    from cognition.v2.brain import N_ACT, V2Brain


@unittest.skipIf(np is None, "numpy not installed")
class V2BrainTests(unittest.TestCase):
    def test_gradient_check(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "window": 4}, seed=1)
        rs = np.random.RandomState(2)
        for k in b.p:
            b.p[k] = b.p[k] + rs.randn(*b.p[k].shape) * 0.3
        win, ap = [], np.zeros(N_ACT)
        for t in range(4):
            a = (rs.randint(4), rs.randint(3), rs.randint(2), rs.randint(8))
            av = b.action_vector(a)
            win.append({"x": rs.randn(6), "a_prev": ap, "a": a, "a_vec": av, "r": rs.randn(),
                        "done": False, "next_x": rs.randn(6)})
            ap = av
        h0, rets, adv = rs.randn(5) * 0.5, rs.randn(4), rs.randn(4)
        _loss, grads = b.loss_and_grads(win, h0, rets, adv)
        worst = 0.0
        for k, v in b.p.items():
            flat = v.reshape(-1)
            for i in range(0, flat.size, max(1, flat.size // 12)):
                old = flat[i]
                flat[i] = old + 1e-5
                lp, _ = b.loss_and_grads(win, h0, rets, adv)
                flat[i] = old - 1e-5
                lm, _ = b.loss_and_grads(win, h0, rets, adv)
                flat[i] = old
                num = (lp - lm) / 2e-5
                ana = grads[k].reshape(-1)[i]
                worst = max(worst, abs(num - ana) / max(1e-7, abs(num) + abs(ana)))
        self.assertLess(worst, 1e-4)

    def test_td_learns_chain_values(self):
        b = V2Brain(5, {"hidden": 16, "window": 8, "lr": 0.005, "curiosity": 0.0, "gamma": 0.9}, seed=3)
        eye = np.eye(5)
        for _ in range(1500):
            for s in range(5):
                b.act(eye[s])
                b.observe(1.0 if s == 4 else 0.0, s == 4)
        h = b._core(eye[0], np.zeros(b.H), np.zeros(N_ACT))
        v0 = float(b.p["wv"].dot(h) + b.p["bv"][0])
        self.assertAlmostEqual(v0, 0.9 ** 4, delta=0.15)

    def test_curiosity_decreases_on_predictable_stream(self):
        b = V2Brain(6, {"hidden": 16, "curiosity": 1.0, "lr": 0.005}, seed=4)
        eye = np.eye(6)
        errs = []
        for t in range(4000):
            b.act(eye[t % 4])
            b.observe(0.0, False)
            errs.append(b.last_curiosity)
        first, last = np.mean(errs[10:400]), np.mean(errs[-400:])
        self.assertLess(last, 0.5 * first)

    def test_rnn_memory_solves_delayed_cue(self):
        def run(learning):
            b = V2Brain(4, {"hidden": 16, "window": 8, "lr": 0.01, "curiosity": 0.0, "entropy": 0.003},
                        seed=5, learning=learning)
            rng = random.Random(6)
            hits = []
            for _ in range(3000):
                cue = rng.randrange(2)
                x0 = np.zeros(4)
                x0[cue] = 1.0
                b.act(x0)
                b.observe(0.0, False)
                for _ in range(3):  # delay: cue is gone
                    b.act(np.array([0.0, 0.0, 1.0, 0.0]))
                    b.observe(0.0, False)
                move = b.act(np.array([0.0, 0.0, 0.0, 1.0]))[0]
                ok = move == cue
                b.observe(1.0 if ok else 0.0, True)
                hits.append(ok)
            return sum(hits[-500:]) / 500.0
        self.assertGreater(run(True), 0.8)
        self.assertLess(run(False), 0.4)

    def test_weights_are_copied_without_noise(self):
        b = V2Brain(8, seed=7)
        for _ in range(50):
            b.act(np.random.RandomState(1).randn(8))
            b.observe(0.1, False)
        c = b.clone_weights(seed=9)
        for k in b.p:
            self.assertTrue(np.array_equal(b.p[k], c.p[k]))
        self.assertEqual(float(np.abs(c.h).sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
