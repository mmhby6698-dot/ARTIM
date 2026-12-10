"""alpha.10: input normalisation and advantage normalisation (generic learning aids)."""
import os
import shutil
import tempfile
import unittest

import numpy as np

from cognition.v2.brain import N_ACT, V2Brain
from core import brain_io
from core.v2_runner import V2Runner

USER_BRAIN = os.environ.get("ARTIM_USER_BRAIN", "/workspace/artim-experiments/user_brain_lvl4.npz")


def _window(rng, d, n=5):
    window, a_prev = [], np.zeros(N_ACT)
    for t in range(n):
        acts = (t % 4, t % 3, 1, t % 8)
        a_vec = V2Brain.action_vector(acts)
        window.append({"x": rng.randn(d) * 3 + 2, "a_prev": a_prev, "a": acts, "a_vec": a_vec, "r": rng.randn(),
                       "done": False, "next_x": rng.randn(d)})
        a_prev = a_vec
    return window


class InputNormTests(unittest.TestCase):
    def test_fresh_defaults(self):
        b = V2Brain(5, {"hidden": 6, "wm_hidden": 4}, seed=1)
        self.assertTrue(b.genome["obs_norm"])
        self.assertFalse(b.genome["adv_norm"])  # tried in alpha.10 and rejected (worse)
        self.assertEqual(b.genome["window"], 16)

    def test_off_is_raw(self):
        b = V2Brain(5, {"hidden": 6, "wm_hidden": 4, "obs_norm": False}, seed=1)
        x = np.arange(5.0) * 10
        np.testing.assert_array_equal(b._nx(x), x)
        b.act(x)
        self.assertEqual(b.obs_count, 0)

    def test_running_stats_converge_and_clip(self):
        b = V2Brain(3, {"hidden": 6, "wm_hidden": 4, "obs_norm": True, "obs_norm_horizon": 100000}, seed=1)
        rng = np.random.RandomState(0)
        for _ in range(4000):
            b._update_obs_stats(np.array([5.0, -2.0, 0.0]) + rng.randn(3) * np.array([2.0, 0.5, 1.0]))
        np.testing.assert_allclose(b.obs_mu, [5, -2, 0], atol=0.15)
        np.testing.assert_allclose(np.sqrt(b.obs_var), [2, 0.5, 1], rtol=0.1)
        z = b._nx(np.array([1e6, -2.0, 0.0]))
        self.assertEqual(z[0], 5.0)  # clipped
        self.assertLess(abs(z[1]), 0.5)

    def test_gradient_check_with_norm(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "replay_k": 0, "obs_norm": True, "adv_norm": True}, seed=2)
        rng = np.random.RandomState(3)
        for k in b.p:
            b.p[k] = b.p[k] + rng.randn(*b.p[k].shape) * 0.1
        for _ in range(50):
            b._update_obs_stats(rng.randn(6) * 3 + 2)
        window = _window(rng, 6)
        h0 = rng.randn(b.H) * 0.1
        rets, adv = rng.randn(5), rng.randn(5)
        _l, grads = b.loss_and_grads(window, h0, rets, adv)
        for key in ("Wx", "Wh", "W_move"):
            idx = np.unravel_index(np.argmax(np.abs(grads[key])), grads[key].shape)
            old = b.p[key][idx]
            b.p[key][idx] = old + 1e-6
            lp, _ = b.loss_and_grads(window, h0, rets, adv)
            b.p[key][idx] = old - 1e-6
            lm, _ = b.loss_and_grads(window, h0, rets, adv)
            b.p[key][idx] = old
            self.assertAlmostEqual((lp - lm) / 2e-6, grads[key][idx], places=5)

    def test_adv_norm_changes_actor_grads_only(self):
        rng = np.random.RandomState(4)
        g = {"hidden": 5, "wm_hidden": 4, "replay_k": 0}
        b0, b1 = V2Brain(6, g, seed=2), V2Brain(6, dict(g, adv_norm=True), seed=2)
        b0.p = {k: v + rng.randn(*v.shape) * 0.1 for k, v in b0.p.items()}
        b1.p = {k: v.copy() for k, v in b0.p.items()}
        window, h0, rets = _window(rng, 6), rng.randn(5) * 0.1, rng.randn(5) * 50
        _, g0 = b0.loss_and_grads(window, h0, rets)
        _, g1 = b1.loss_and_grads(window, h0, rets)
        np.testing.assert_allclose(g0["wv"], g1["wv"])  # the critic still learns the raw return
        self.assertFalse(np.allclose(g0["W_move"], g1["W_move"]))
        self.assertTrue(all(np.isfinite(v).all() for v in g1.values()))

    def test_growth_keeps_stats_and_function(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "obs_norm": True}, seed=2)
        rng = np.random.RandomState(5)
        for _ in range(30):
            b.act(rng.randn(6) * 4 + 1)
        mu, var = b.obs_mu.copy(), b.obs_var.copy()
        x = rng.randn(6)
        before = b._core(x, b.h, b.a_prev)
        b.grow(3, 2)
        np.testing.assert_array_equal(b.obs_mu, mu)
        np.testing.assert_array_equal(b.obs_var, var)
        np.testing.assert_allclose(b._core(x, b.h, b.a_prev)[:5], before, atol=1e-12)

    def test_clone_copies_stats(self):
        b = V2Brain(4, {"hidden": 5, "wm_hidden": 4, "obs_norm": True}, seed=2)
        for i in range(10):
            b.act(np.ones(4) * i)
        c = b.clone_weights(seed=3)
        np.testing.assert_array_equal(c.obs_mu, b.obs_mu)
        self.assertEqual(c.obs_count, b.obs_count)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_stats_round_trip(self):
        r = V2Runner({"v2_n_orgs": 1, "v2_genome": {"obs_norm": True, "hidden": 8, "wm_hidden": 6}}, seed=1)
        for _ in range(300):
            r.step()
        path = r.save_brain(os.path.join(self.dir, "n.npz"))
        r2 = V2Runner({"v2_n_orgs": 1}, seed=2)
        r2.load_brain(path)
        self.assertTrue(r2.brain.genome["obs_norm"])
        np.testing.assert_allclose(r2.brain.obs_mu, r.brain.obs_mu)
        np.testing.assert_allclose(r2.brain.obs_var, r.brain.obs_var)
        self.assertEqual(r2.brain.obs_count, r.brain.obs_count)

    def test_old_file_without_flags_stays_raw(self):
        r = V2Runner({"v2_n_orgs": 1, "v2_genome": {"hidden": 8, "wm_hidden": 6, "obs_norm": False}}, seed=1)
        for _ in range(50):
            r.step()
        path = r.save_brain(os.path.join(self.dir, "old.npz"))
        header, arrays, _n = brain_io.read_brain_file(path)
        header["genome"].pop("obs_norm", None)
        header["genome"].pop("adv_norm", None)
        report = brain_io.BrainLoadReport()
        brain = brain_io.build_brain_from_file(r, header, arrays, report)
        self.assertFalse(brain.genome["obs_norm"])
        self.assertFalse(brain.genome["adv_norm"])
        self.assertEqual(brain.obs_count, 0)
        np.testing.assert_array_equal(brain.obs_mu, 0)
        np.testing.assert_array_equal(brain.obs_var, 1)

    @unittest.skipUnless(os.path.isfile(USER_BRAIN), "user brain file not on this machine")
    def test_user_brain_unchanged(self):
        r = V2Runner({"v2_n_orgs": 1}, seed=4)
        r.load_brain(USER_BRAIN)
        self.assertFalse(r.brain.genome["obs_norm"])
        self.assertEqual(r.brain.obs_count, 0)
        x = np.linspace(-1, 1, r.brain.obs_dim)
        np.testing.assert_array_equal(r.brain._nx(x), x)


if __name__ == "__main__":
    unittest.main()
