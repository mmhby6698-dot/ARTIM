"""alpha.7 brain growth: function-preserving, optimiser-consistent, capped, triggered by a plateau."""

import os
import shutil
import tempfile
import unittest

import numpy as np

from cognition.v2.brain import N_ACT, V2Brain
from core import brain_io
from core.v2_runner import V2Runner

USER_BRAIN = os.environ.get("ARTIM_USER_BRAIN", "/workspace/artim-experiments/user_brain_lvl4.npz")
HEAD_KEYS = ("move", "interact", "emit", "symbol")


def small_runner(seed=5, **extra):
    cfg = {"v2_size": 20, "v2_n_orgs": 1, "v2_genome": {"hidden": 16, "wm_hidden": 12}}
    cfg.update(extra)
    return V2Runner(cfg, seed=seed)


def rollout(brain, xs, steps=None):
    """Deterministic forward roll (no learning): per step head probabilities, value and wm prediction."""
    h = brain.h.copy()
    a = brain.a_prev.copy()
    out = []
    for t, x in enumerate(xs):
        o = brain.outputs(x, h, a)
        a_vec = np.zeros(N_ACT)
        a_vec[(t * 3) % N_ACT] = 1.0  # fixed action sequence, same for both brains
        pred = brain._wm(o["h"], a_vec)[0]
        out.append((o, pred))
        h, a = o["h"], a_vec
    return out


class GrowthTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="artim_growth_test_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def assert_same_outputs(self, before, after, tol=1e-9):
        H = before[0][0]["h"].shape[0]
        for (o1, p1), (o2, p2) in zip(before, after):
            for k in HEAD_KEYS:
                self.assertLess(np.max(np.abs(o1[k] - o2[k])), tol, k)
            self.assertLess(abs(o1["value"] - o2["value"]), tol)
            self.assertLess(np.max(np.abs(p1 - p2)), tol)
            self.assertLess(np.max(np.abs(o1["h"] - o2["h"][:H])), tol)

    def trained_runner(self, ticks=600):
        r = small_runner()
        for _ in range(ticks):
            r.step()
        return r

    def test_growth_preserves_outputs_over_a_sequence(self):
        r = self.trained_runner()
        b = r.brain
        rng = np.random.RandomState(0)
        xs = [rng.randn(b.obs_dim) for _ in range(60)]
        before = rollout(b, xs)
        b.grow(8, 8)
        self.assertEqual((b.H, b.M), (24, 20))
        self.assertEqual((b.genome["hidden"], b.genome["wm_hidden"]), (24, 20))
        after = rollout(b, xs)
        self.assert_same_outputs(before, after)
        # new units are not dead: they carry a signal that learning can use
        self.assertGreater(np.max(np.abs(after[-1][0]["h"][16:])), 1e-6)

    def test_sampled_actions_identical_after_growth(self):
        r = self.trained_runner(300)
        b1 = r.brain.clone_weights(seed=11)
        b2 = r.brain.clone_weights(seed=11)
        b1.learning = b2.learning = False
        b2.grow(8, 0)
        rng = np.random.RandomState(1)
        for _ in range(200):
            x = rng.randn(b1.obs_dim)
            self.assertEqual(b1.act(x), b2.act(x))

    def test_optimizer_slow_and_state_are_consistent(self):
        r = self.trained_runner()
        b = r.brain
        old_p = {k: v.copy() for k, v in b.p.items()}
        old_m = {k: v.copy() for k, v in b.adam_m.items()}
        old_v = {k: v.copy() for k, v in b.adam_v.items()}
        old_s = {k: v.copy() for k, v in b.slow.items()}
        H, M, t = b.H, b.M, b.adam_t
        b.grow(8, 4)
        for k in b.p:
            for store in (b.adam_m, b.adam_v, b.slow):
                self.assertEqual(store[k].shape, b.p[k].shape, k)
        self.assertEqual(b.adam_t, t)
        # old entries are kept in place (Wm1: the action columns move behind the new hidden columns)
        for name, src, dst in (("p", old_p, b.p), ("m", old_m, b.adam_m), ("v", old_v, b.adam_v), ("s", old_s, b.slow)):
            self.assertTrue(np.array_equal(dst["Wh"][:H, :H], src["Wh"]), name)
            self.assertTrue(np.array_equal(dst["Wm1"][:M, :H], src["Wm1"][:, :H]), name)
            self.assertTrue(np.array_equal(dst["Wm1"][:M, H + 8:], src["Wm1"][:, H:]), name)
        # outgoing weights of the new units are exactly zero
        self.assertFalse(np.any(b.p["Wh"][:H, H:]))
        self.assertFalse(np.any(b.p["wv"][H:]))
        self.assertFalse(np.any(b.p["Wm1"][:M, H:H + 8]))
        self.assertFalse(np.any(b.p["Wm2"][:, M:]))
        for k in HEAD_KEYS:
            self.assertFalse(np.any(b.p["W_" + k][:, H:]))
        self.assertFalse(np.any(b.adam_m["Wx"][H:]))  # fresh first moments
        self.assertEqual(b.h.shape, (b.H,))
        self.assertEqual(b.win_h0.shape, (b.H,))
        for _win, h0, _boot in b.replay:
            self.assertEqual(h0.shape, (b.H,))
        # learning continues without shape errors and the clone keeps the new size
        for _ in range(300):
            r.step()
        self.assertEqual(r.brain.H, 24)
        self.assertTrue(all(np.all(np.isfinite(v)) for v in r.brain.p.values()))

    def test_gradient_check_after_growth(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "replay_k": 0}, seed=2)
        rng = np.random.RandomState(3)
        for k in b.p:
            b.p[k] = b.p[k] + rng.randn(*b.p[k].shape) * 0.1
        b.grow(3, 2, init_scale=1.0)
        window = []
        a_prev = np.zeros(N_ACT)
        for t in range(5):
            acts = (t % 4, t % 3, 1, t % 8)
            a_vec = V2Brain.action_vector(acts)
            window.append({"x": rng.randn(6), "a_prev": a_prev, "a": acts, "a_vec": a_vec, "r": rng.randn(),
                           "done": False, "next_x": rng.randn(6)})
            a_prev = a_vec
        h0 = rng.randn(b.H) * 0.1
        rets, adv = rng.randn(5), rng.randn(5)  # fixed advantages (the actor uses a semi-gradient)
        _l, grads = b.loss_and_grads(window, h0, rets, adv)
        for key in ("Wh", "Wm1", "W_move"):
            idx = np.unravel_index(np.argmax(np.abs(grads[key])), grads[key].shape)
            old = b.p[key][idx]
            b.p[key][idx] = old + 1e-6
            lp, _ = b.loss_and_grads(window, h0, rets, adv)
            b.p[key][idx] = old - 1e-6
            lm, _ = b.loss_and_grads(window, h0, rets, adv)
            b.p[key][idx] = old
            self.assertAlmostEqual((lp - lm) / 2e-6, grads[key][idx], places=5)

    def test_cap_holds(self):
        r = small_runner(v2_brain_max_hidden=30, v2_brain_max_wm_hidden=14)
        ev1 = r.grow_brain()
        self.assertEqual((ev1["old_hidden"], ev1["new_hidden"], ev1["new_wm"]), (16, 24, 14))
        ev2 = r.grow_brain()
        self.assertEqual(ev2["new_hidden"], 30)
        self.assertIsNone(r.grow_brain())
        self.assertFalse(r.can_grow())
        self.assertEqual((r.brain.H, r.brain.M), (30, 14))
        self.assertEqual(len(r.growth_events), 2)
        self.assertEqual(r.stats()["hidden"], 30)

    def test_trigger_fires_on_plateau_and_respects_gap(self):
        r = small_runner(v2_growth_check_ticks=10, v2_growth_window=3, v2_growth_min_gap=0,
                         v2_growth_on_level_up=False)
        r.brain.err_fast = 0.1  # stand-in for a flat prediction error
        r.brain._close_transition = lambda x: None
        H = r.brain.H
        for t in range(1, 61):
            r._grow_sum += 0.1
            r._grow_n += 1
            r.tick = t
            if t % 10 == 0:
                r._growth_block()
        self.assertEqual(len(r.growth_events), 1)  # 6 flat blocks -> plateau -> grow, window cleared
        self.assertEqual(r.growth_events[0]["reason"], "plateau")
        self.assertEqual(r.brain.H, H + 8)
        # an improving error does not trigger growth
        r2 = small_runner(v2_growth_check_ticks=10, v2_growth_window=3, v2_growth_min_gap=0)
        for i, e in enumerate(np.linspace(0.2, 0.05, 6)):
            r2._grow_sum, r2._grow_n, r2.tick = e, 1, (i + 1) * 10
            r2._growth_block()
        self.assertEqual(r2.growth_events, [])
        # minimum gap and off switch
        r3 = small_runner(v2_growth_check_ticks=10, v2_growth_window=1, v2_growth_min_gap=1000)
        r3.last_growth_tick = 0
        for i in range(5):
            r3._grow_sum, r3._grow_n, r3.tick = 0.1, 1, (i + 1) * 10
            r3._growth_block()
        self.assertEqual(r3.growth_events, [])
        r4 = small_runner(v2_growth_check_ticks=10, v2_growth_window=1, v2_brain_growth=False)
        for i in range(5):
            r4._grow_sum, r4._grow_n, r4.tick = 0.1, 1, (i + 1) * 10
            r4._growth_block()
        self.assertEqual(r4.growth_events, [])

    def test_trigger_inside_real_steps(self):
        r = small_runner(v2_growth_check_ticks=50, v2_growth_window=2, v2_growth_min_gap=0,
                         v2_growth_min_improvement=10.0)  # threshold no error drop can reach
        for _ in range(450):
            r.step()
        self.assertGreaterEqual(len(r.growth_events), 1)
        self.assertEqual(r.growth_events[0]["tick"], 200)

    def test_level_up_growth(self):
        r = small_runner()
        r.set_level(1, "sustained_life")
        self.assertEqual(r.brain.H, 24)
        self.assertEqual(r.growth_events[-1]["reason"], "level_up")
        r.set_level(2, "manual")  # manual level changes are not a learning signal
        self.assertEqual(r.brain.H, 24)

    def test_save_and_load_grown_brain(self):
        r = self.trained_runner(300)
        r.grow_brain()
        path = r.save_brain(os.path.join(self.dir, "grown.npz"))
        r2 = small_runner(seed=77, v2_n_orgs=1)
        report = r2.load_brain(path)
        self.assertTrue(report.fully_compatible, report.summary_fa())
        self.assertEqual((r2.brain.H, r2.brain.M), (24, 20))
        for k in r.brain.p:
            self.assertTrue(np.array_equal(r.brain.p[k], r2.brain.p[k]), k)
            self.assertTrue(np.array_equal(r.brain.adam_v[k], r2.brain.adam_v[k]), k)
        self.assertEqual(len(r2.growth_events), 1)
        self.assertEqual(r2.growth_events[0]["new_hidden"], 24)
        for _ in range(100):
            r2.step()

    def _check_file_brain(self, path, hidden):
        r = V2Runner({"v2_n_orgs": 1}, seed=4)
        report = r.load_brain(path)
        # alpha.12 adds hearing inputs; old files load with zero-padded new columns
        self.assertIn("Wx", report.partial + report.exact)
        b = r.brain
        self.assertEqual(b.H, hidden)
        old_dim = int((report.header.get("layout") or {}).get("obs_dim") or b.obs_dim)
        if old_dim < b.obs_dim:
            self.assertTrue(np.allclose(b.p["Wx"][:, old_dim:], 0.0))
            self.assertTrue(np.allclose(b.p["Wm2"][old_dim:, :], 0.0))
        rng = np.random.RandomState(9)
        xs = [rng.rand(b.obs_dim) for _ in range(80)]
        before = rollout(b, xs)
        ev = r.grow_brain()
        self.assertEqual((ev["old_hidden"], ev["new_hidden"]), (hidden, hidden + 8))
        self.assert_same_outputs(before, rollout(b, xs))
        path2 = r.save_brain(os.path.join(self.dir, "grown_file.npz"))
        r2 = V2Runner({"v2_n_orgs": 1}, seed=8)
        rep2 = r2.load_brain(path2)
        self.assertTrue(rep2.fully_compatible, rep2.summary_fa())
        self.assertEqual(r2.brain.H, hidden + 8)
        self.assertEqual(r2.world.level, r.world.level)
        self.assert_same_outputs(before, rollout(r2.brain, xs))
        for _ in range(50):
            r2.step()

    def test_shipped_32_unit_brain_loads_unchanged_and_grows(self):
        self._check_file_brain(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            brain_io.SHIPPED_BRAIN), 32)

    @unittest.skipUnless(os.path.isfile(USER_BRAIN), "user brain file not on this machine")
    def test_user_level4_brain_grows_correctly(self):
        self._check_file_brain(USER_BRAIN, 32)
        r = V2Runner({}, seed=4)
        r.load_brain(USER_BRAIN)
        self.assertEqual(r.world.level, 4)


if __name__ == "__main__":
    unittest.main()
