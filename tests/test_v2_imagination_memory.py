"""alpha.8: reward head, imagination, episodic memory, weight scaling, format 2 migration."""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from cognition.v2.brain import N_ACT, V2Brain
from core import brain_io
from core.v2_runner import V2Runner

USER_BRAIN = os.environ.get("ARTIM_USER_BRAIN", "/workspace/artim-experiments/user_brain_lvl4.npz")
SHIPPED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), brain_io.SHIPPED_BRAIN)


def small_runner(seed=5, **extra):
    cfg = {"v2_size": 20, "v2_genome": {"hidden": 16, "wm_hidden": 12}}
    cfg.update(extra)
    return V2Runner(cfg, seed=seed)


def window(b, rng, T=5, r_ext=True):
    win, ap = [], np.zeros(N_ACT)
    for t in range(T):
        a = (rng.randint(4), rng.randint(3), rng.randint(2), rng.randint(8))
        av = b.action_vector(a)
        tr = {"x": rng.randn(b.obs_dim), "a_prev": ap, "a": a, "a_vec": av, "r": rng.randn(),
              "done": False, "next_x": rng.randn(b.obs_dim)}
        if r_ext:
            tr["r_ext"] = rng.randn()
            tr["err"] = abs(rng.randn()) * 0.01
        win.append(tr)
        ap = av
    return win


class ImaginationMemoryTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="artim_imag_test_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    # ---------------------------------------------------------- reward head
    def test_gradient_check_with_reward_head(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4}, seed=1)
        rs = np.random.RandomState(2)
        for k in b.p:
            b.p[k] = b.p[k] + rs.randn(*b.p[k].shape) * 0.3
        win = window(b, rs, T=4)
        h0, rets, adv = rs.randn(5) * 0.5, rs.randn(4), rs.randn(4)
        _l, grads = b.loss_and_grads(win, h0, rets, adv)
        worst = 0.0
        for k in ("wr", "br", "Wm1", "bm1", "Wh", "Wx"):
            flat = b.p[k].reshape(-1)
            for i in range(0, flat.size, max(1, flat.size // 8)):
                old = flat[i]
                flat[i] = old + 1e-5
                lp, _ = b.loss_and_grads(win, h0, rets, adv)
                flat[i] = old - 1e-5
                lm, _ = b.loss_and_grads(win, h0, rets, adv)
                flat[i] = old
                num, ana = (lp - lm) / 2e-5, grads[k].reshape(-1)[i]
                worst = max(worst, abs(num - ana) / max(1e-7, abs(num) + abs(ana)))
        self.assertLess(worst, 1e-4)
        self.assertGreater(np.abs(grads["wr"]).sum(), 0)

    def test_reward_head_learns_real_reward_only(self):
        b = V2Brain(4, {"hidden": 8, "wm_hidden": 8, "lr": 0.01, "replay_k": 0, "lr_decay_updates": 0}, seed=3)
        rs = np.random.RandomState(4)
        xs = [rs.randn(4) for _ in range(2)]
        # observation 0 is followed by reward +1, observation 1 by -1 (a pure world fact)
        def err():
            e = 0.0
            for i, x in enumerate(xs):
                h = b._core(x, np.zeros(b.H), np.zeros(N_ACT))
                e += (b.predict_reward(h, b.action_vector((0, 0, 0, 0))) - (1.0 if i == 0 else -1.0)) ** 2
            return e
        before = err()
        for _ in range(400):
            win = []
            for i in rs.randint(2, size=6):
                av = b.action_vector((0, 0, 0, 0))
                win.append({"x": xs[i], "a_prev": np.zeros(N_ACT), "a": (0, 0, 0, 0), "a_vec": av,
                            "r": 0.0, "r_ext": 1.0 if i == 0 else -1.0, "done": True, "next_x": None})
            # done=True cuts the recurrence (each step starts from h0 = 0 for the core), as above
            for tr in win:
                _l, g = b.loss_and_grads([tr], np.zeros(b.H), np.zeros(1), adv=np.zeros(1), policy_coef=0.0)
                b.apply_grads(g)
        self.assertLess(err(), 0.1 * before)
        # imagined transitions (no r_ext) give the reward head no gradient
        win = window(b, rs, r_ext=False)
        for tr in win:
            tr["next_x"] = None
        _l, g = b.loss_and_grads(win, np.zeros(b.H), np.zeros(len(win)))
        self.assertFalse(np.any(g["wr"]))
        self.assertFalse(np.any(g["Wm2"]))  # nor the world model (no learning from own predictions)

    # ------------------------------------------------------- imagination
    def test_imagination_starts_from_real_post_observation_state(self):
        r = small_runner(v2_imagination=True)
        b = r.brain
        b.genome["imagination_every"] = 1
        seen = []
        orig = b.imagine_rollout

        def spy(x0, h_prev, a_prev, horizon):
            win, boot = orig(x0, h_prev, a_prev, horizon)
            seen.append((np.array(x0), np.array(h_prev), np.array(a_prev), win))
            return win, boot
        b.imagine_rollout = spy
        w = r.world
        for _ in range(200):
            obs = np.asarray(w.observe(b.genome["eye_rays"], b.genome["eye_fov"], b.genome["eye_range"]), dtype=float)
            h_before, a_before = b.h.copy(), b.a_prev.copy()
            n0 = len(seen)
            acts = b.act(obs)
            if len(seen) > n0:
                x0, hp, ap, win = seen[-1]
                self.assertTrue(np.array_equal(x0, obs))           # the real current observation
                self.assertTrue(np.array_equal(hp, h_before))      # state before it
                self.assertTrue(np.array_equal(ap, a_before))      # the real previous action
                self.assertGreater(ap.sum(), 0)
                # first imagined step = the real post-observation state (with the current weights)
                self.assertTrue(np.allclose(b._core(win[0]["x"], hp, win[0]["a_prev"]), b._core(obs, h_before, a_before)))
                self.assertTrue(all(tr["next_x"] is None and "r_ext" not in tr for tr in win))
            reward, died = w.step(acts)
            b.observe(reward, died)
            if died:
                w.respawn()
        self.assertGreater(len(seen), 3)
        self.assertGreater(b.imagined_rollouts, 3)

    def test_imagined_reward_comes_from_reward_head_and_bootstrap_from_critic(self):
        b = V2Brain(5, {"hidden": 6, "wm_hidden": 6}, seed=7)
        rs = np.random.RandomState(1)
        for k in b.p:
            b.p[k] = b.p[k] + rs.randn(*b.p[k].shape) * 0.2
        x0, hp, ap = rs.randn(5), rs.randn(6) * 0.3, b.action_vector((1, 2, 1, 3))
        win, boot = b.imagine_rollout(x0, hp, ap, 4)
        h = hp
        for tr in win:
            h = b._core(tr["x"], h, tr["a_prev"])
            self.assertAlmostEqual(tr["r"], float(np.clip(b.predict_reward(h, tr["a_vec"]), -2, 2)), places=12)
        h_end = b._core(np.clip(b._wm(h, win[-1]["a_vec"])[0], -5, 5), h, win[-1]["a_vec"])
        self.assertAlmostEqual(boot, float(b.p["wv"].dot(h_end) + b.p["bv"][0]), places=12)

    # ----------------------------------------------------- weight scaling
    def test_extra_update_weight_scales_the_step_and_keeps_counters(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4}, seed=2)
        rs = np.random.RandomState(3)
        win = window(b, rs)
        _l, g = b.loss_and_grads(win, np.zeros(5), rs.randn(5))
        b.apply_grads(g)  # one normal step so the moments are warm
        t, u, slow = b.adam_t, b.updates, {k: v.copy() for k, v in b.slow.items()}
        deltas = {}
        for w in (1.0, 0.3):
            c = b.clone_weights(seed=1)
            p0 = {k: v.copy() for k, v in c.p.items()}
            c.apply_grads(g, step_scale=w, main=False)
            deltas[w] = {k: c.p[k] - p0[k] for k in p0}
            self.assertEqual((c.adam_t, c.updates), (t, u))
            for k in slow:
                self.assertTrue(np.array_equal(c.slow[k], slow[k]))
        for k in deltas[1.0]:
            self.assertTrue(np.allclose(deltas[0.3][k], 0.3 * deltas[1.0][k], atol=1e-15), k)
        c = b.clone_weights(seed=1)
        p0 = {k: v.copy() for k, v in c.p.items()}
        c.apply_grads(g, step_scale=0.0, main=False)
        self.assertTrue(all(np.array_equal(c.p[k], p0[k]) for k in p0))

    def test_extras_do_not_advance_lr_decay(self):
        b = small_runner(seed=9, v2_imagination=True, v2_episodic=True)
        b.brain.genome["imagination_every"] = 1
        b.brain.genome["episodic_surprise"] = 0.0
        calls = {"main": 0, "extra": 0}
        orig = b.brain.apply_grads

        def count(grads, step_scale=1.0, main=True):
            calls["main" if main else "extra"] += 1
            return orig(grads, step_scale=step_scale, main=main)
        b.brain.apply_grads = count
        u0, t0 = b.brain.updates, b.brain.adam_t
        for _ in range(300):
            b.step()
            if b.brain.apply_grads is not count:  # a new life clones the brain: keep counting
                orig = b.brain.apply_grads
                b.brain.apply_grads = count
        self.assertGreater(calls["extra"], calls["main"])
        self.assertEqual(b.brain.updates - u0, calls["main"])
        self.assertEqual(b.brain.adam_t - t0, calls["main"])

    # --------------------------------------------------- episodic memory
    def test_episodic_surprise_is_per_event_and_replay_never_touches_the_policy(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "episodic_size": 4, "episodic_surprise": 0.5, "replay_k": 0}, seed=4)
        rs = np.random.RandomState(5)
        win = window(b, rs, T=6)
        for tr in win:
            tr["r"], tr["r_ext"], tr["err"] = 0.3, 0.1, 0.0   # window total |r| = 0.6 > 0.5, but no single event
        b._episodic_round(win, np.zeros(5), 0.0)
        self.assertEqual(b.episodic, [])
        win[3]["r_ext"], win[3]["err"] = -0.4, 0.2              # one event: 0.4 + 0.2 = 0.6
        b._episodic_round(win, np.zeros(5), 0.0)
        self.assertEqual(len(b.episodic), 1)
        self.assertAlmostEqual(b.episodic[0]["surprise"], 0.6)
        self.assertTrue(np.array_equal(b.episodic[0]["key"], win[3]["x"]))
        # replay of the memory: heads of the policy stay exactly the same
        heads = {k: b.p[k].copy() for k in b.p if k.startswith(("W_", "b_"))}
        others = {k: b.p[k].copy() for k in ("wv", "Wm2", "wr")}
        b._episodic_round(window(b, rs), np.zeros(5), 0.0)
        for k, v in heads.items():
            self.assertTrue(np.array_equal(b.p[k], v), k)
        self.assertTrue(any(not np.array_equal(b.p[k], v) for k, v in others.items()))

    def test_episodic_capacity_keeps_the_most_surprising(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "episodic_size": 3, "episodic_surprise": 0.0, "episodic_k": 0}, seed=4)
        rs = np.random.RandomState(6)
        for s in (0.1, 0.9, 0.5, 0.2, 0.7):
            win = window(b, rs, T=3)
            for tr in win:
                tr["r_ext"], tr["err"] = 0.0, 0.0
            win[1]["err"] = s
            b._episodic_round(win, np.zeros(5), 0.0)
        self.assertEqual(len(b.episodic), 3)
        self.assertEqual(sorted(round(e["surprise"], 2) for e in b.episodic), [0.5, 0.7, 0.9])

    def test_episodic_save_load_roundtrip(self):
        r = small_runner(v2_episodic=True)
        r.brain.genome["episodic_surprise"] = 0.0
        for _ in range(600):
            r.step()
        mem = r.brain.episodic
        self.assertGreater(len(mem), 0)
        path = r.save_brain(os.path.join(self.dir, "mem.npz"))
        r2 = small_runner(seed=77)
        rep = r2.load_brain(path)
        self.assertTrue(rep.fully_compatible, rep.summary_fa())
        self.assertEqual(len(r2.brain.episodic), len(mem))
        for e1, e2 in zip(mem, r2.brain.episodic):
            self.assertTrue(np.array_equal(e1["h0"], e2["h0"]))
            self.assertTrue(np.array_equal(e1["key"], e2["key"]))
            self.assertEqual(e1["boot"], e2["boot"])
            self.assertEqual(len(e1["win"]), len(e2["win"]))
            for t1, t2 in zip(e1["win"], e2["win"]):
                self.assertEqual(tuple(t1["a"]), t2["a"])
                self.assertTrue(np.array_equal(t1["x"], t2["x"]))
                self.assertEqual(t1["done"], t2["done"])
                self.assertEqual(t1["next_x"] is None, t2["next_x"] is None)
        self.assertTrue(r2.episodic_on())
        with np.load(path) as z:
            self.assertEqual(json.loads(str(z["header"]))["format_version"], 2)
        for _ in range(100):
            r2.step()

    def test_growth_with_episodic_memory_on(self):
        r = small_runner(v2_episodic=True, v2_imagination=True)
        r.brain.genome["episodic_surprise"] = 0.0
        for _ in range(500):
            r.step()
        self.assertGreater(len(r.brain.episodic), 0)
        r.grow_brain()
        self.assertTrue(all(e["h0"].shape == (r.brain.H,) for e in r.brain.episodic))
        self.assertEqual(r.brain.p["wr"].shape, (r.brain.M,))
        self.assertEqual(r.brain.adam_v["wr"].shape, (r.brain.M,))
        for _ in range(500):
            r.step()  # used to crash: shapes (24,24) and (16,) not aligned
        path = r.save_brain(os.path.join(self.dir, "grown_mem.npz"))
        r2 = small_runner(seed=3)
        self.assertTrue(r2.load_brain(path).fully_compatible)
        self.assertEqual(r2.brain.H, 24)

    def test_growth_keeps_reward_prediction(self):
        r = small_runner()
        for _ in range(400):
            r.step()
        b = r.brain
        b.p["wr"] = np.random.RandomState(1).randn(b.M)
        x = np.random.RandomState(2).randn(b.obs_dim)
        av = b.action_vector((1, 0, 1, 2))
        h = b._core(x, b.h, b.a_prev)
        before = b.predict_reward(h, av)
        b.grow(8, 8)
        h2 = b._core(x, b.h, b.a_prev)
        self.assertAlmostEqual(before, b.predict_reward(h2, av), places=10)

    # ---------------------------------------------------- format migration
    def _old_file_loads(self, path):
        r = V2Runner({}, seed=4)
        rep = r.load_brain(path)
        self.assertTrue(rep.fully_compatible, rep.summary_fa())
        self.assertTrue(any("قالب 1 به قالب 2" in n for n in rep.notes), rep.notes)
        self.assertFalse(np.any(r.brain.p["wr"]))
        self.assertEqual(r.brain.episodic, [])
        self.assertFalse(r.imagination_on() or r.episodic_on())
        # same weights as in the file, and the old outputs are unchanged
        with np.load(path) as z:
            for k in z.files:
                if k.startswith("p__"):
                    self.assertTrue(np.array_equal(z[k], r.brain.p[k[3:]]), k)
        for _ in range(100):
            r.step()
        out = r.save_brain(os.path.join(self.dir, "migrated.npz"))
        r2 = V2Runner({}, seed=5)
        self.assertTrue(r2.load_brain(out).fully_compatible)
        return r

    def test_shipped_old_brain_migrates(self):
        self._old_file_loads(SHIPPED)

    @unittest.skipUnless(os.path.isfile(USER_BRAIN), "user brain file not on this machine")
    def test_user_level4_brain_migrates(self):
        r = self._old_file_loads(USER_BRAIN)
        self.assertEqual(r.world.level, 4)

    def test_config_switches(self):
        r = small_runner(v2_imagination=True, v2_episodic=True)
        self.assertEqual(r.brain.genome["imagination_k"], 2)
        self.assertEqual(r.brain.genome["episodic_size"], 64)
        r.set_episodic(False)
        r.set_imagination(False)
        self.assertFalse(r.imagination_on() or r.episodic_on())
        st = r.stats()
        self.assertIn("episodic", st)
        self.assertIn("imagination", st)


class EnergyDisplayTests(unittest.TestCase):
    def test_energy_never_shown_above_its_max(self):
        from god_mode.v2_panel import V2Panel

        for e, m, want in ((199.6, 200, "199 / 200"), (200.0, 200, "200 / 200"), (250, 200, "200 / 200"),
                           (-3, 200, "0 / 200"), (57.9, 200, "57 / 200")):
            text, shown = V2Panel.energy_text(e, m)
            self.assertEqual(text.strip("\u200e"), want)
            self.assertLessEqual(shown, m)


if __name__ == "__main__":
    unittest.main()
