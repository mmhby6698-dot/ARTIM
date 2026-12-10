"""alpha.8/alpha.9: episodic memory (cheap replay), weight scaling, format 2 files, energy display."""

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
        b = small_runner(seed=9, v2_episodic=True)
        b.brain.genome["episodic_every"] = 1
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
        self.assertGreater(calls["extra"], 0)
        self.assertEqual(b.brain.updates - u0, calls["main"])
        self.assertEqual(b.brain.adam_t - t0, calls["main"])

    # --------------------------------------------------- episodic memory
    def test_episodic_surprise_is_per_event_and_replay_never_touches_the_policy(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "episodic_size": 4, "episodic_surprise": 0.5, "replay_k": 0,
                        "episodic_every": 1}, seed=4)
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
        others = {k: b.p[k].copy() for k in ("wv", "Wm2", "Wm1")}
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
        self.assertTrue("Wx" in (rep.partial + rep.exact), rep.summary_fa())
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
        r = small_runner(v2_episodic=True)
        r.brain.genome["episodic_surprise"] = 0.0
        for _ in range(500):
            r.step()
        self.assertGreater(len(r.brain.episodic), 0)
        r.grow_brain()
        self.assertTrue(all(e["h0"].shape == (r.brain.H,) for e in r.brain.episodic))
        for _ in range(500):
            r.step()  # used to crash: shapes (24,24) and (16,) not aligned
        path = r.save_brain(os.path.join(self.dir, "grown_mem.npz"))
        r2 = small_runner(seed=3)
        self.assertTrue(r2.load_brain(path).fully_compatible)
        self.assertEqual(r2.brain.H, 24)

    # ---------------------------------------------------- format migration
    def _old_file_loads(self, path):
        r = V2Runner({"v2_n_orgs": 1}, seed=4)
        rep = r.load_brain(path)
        self.assertTrue("Wx" in (rep.partial + rep.exact), rep.summary_fa())
        self.assertTrue(any("قالب 1 به قالب 2" in n for n in rep.notes), rep.notes)
        self.assertNotIn("wr", r.brain.p)
        self.assertEqual(r.brain.episodic, [])
        self.assertFalse(r.episodic_on())
        # overlapping weights match the file; new hearing columns are zero
        with np.load(path) as z:
            for k in z.files:
                if k.startswith("p__") and k[3:] in r.brain.p:
                    src, cur = z[k], r.brain.p[k[3:]]
                    if src.shape == cur.shape:
                        self.assertTrue(np.array_equal(src, cur), k)
                    else:
                        sl = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, cur.shape))
                        self.assertTrue(np.array_equal(src[sl], cur[sl]), k)
                        if k == "p__Wx" and cur.shape[1] > src.shape[1]:
                            self.assertTrue(np.allclose(cur[:, src.shape[1]:], 0.0))
        for _ in range(100):
            r.step()
        out = r.save_brain(os.path.join(self.dir, "migrated.npz"))
        r2 = V2Runner({"v2_n_orgs": 1}, seed=5)
        self.assertTrue(r2.load_brain(out).fully_compatible)
        return r

    def test_shipped_old_brain_migrates(self):
        self._old_file_loads(SHIPPED)

    @unittest.skipUnless(os.path.isfile(USER_BRAIN), "user brain file not on this machine")
    def test_user_level4_brain_migrates(self):
        r = self._old_file_loads(USER_BRAIN)
        self.assertEqual(r.world.level, 4)

    def test_config_switches(self):
        r = small_runner(v2_episodic=True)
        self.assertEqual(r.brain.genome["episodic_size"], 32)
        r.set_episodic(False)
        self.assertFalse(r.episodic_on())
        st = r.stats()
        self.assertIn("episodic", st)
        self.assertNotIn("imagination", st)

    def test_episodic_replay_is_throttled(self):
        b = V2Brain(6, {"hidden": 5, "wm_hidden": 4, "episodic_size": 8, "episodic_surprise": 0.0, "episodic_every": 4}, seed=4)
        rs = np.random.RandomState(8)
        calls = {"n": 0}
        orig = b.apply_grads
        b.apply_grads = lambda g, step_scale=1.0, main=True: (calls.__setitem__("n", calls["n"] + (0 if main else 1)),
                                                               orig(g, step_scale=step_scale, main=main))[1]
        for _ in range(12):
            win = window(b, rs, T=3)
            b._episodic_round(win, np.zeros(5), 0.0)
        self.assertGreater(calls["n"], 0)
        self.assertLessEqual(calls["n"], 12 // 4 + 1)

    def _alpha8_file(self, name="alpha8.npz"):
        """A format-2 file as alpha.8 wrote it: with a reward head and imagination settings in the genome."""
        r = small_runner()
        r.brain.genome["episodic_surprise"] = 0.0
        r.set_episodic(True)
        for _ in range(500):
            r.step()
        path = r.save_brain(os.path.join(self.dir, name))
        with np.load(path) as z:
            header = json.loads(str(z["header"]))
            arrays = {k: np.array(z[k]) for k in z.files if k != "header"}
        m = r.brain.M
        rng = np.random.RandomState(1)
        arrays.update({"p__wr": rng.randn(m), "p__br": rng.randn(1), "s__wr": np.zeros(m), "s__br": np.zeros(1),
                       "m__wr": np.zeros(m), "m__br": np.zeros(1), "v__wr": np.zeros(m), "v__br": np.zeros(1)})
        header["app_version"] = "2.0.0-alpha.8"
        header["genome"].update({"reward_coef": 1.0, "imagination_k": 2, "imagination_horizon": 8,
                                 "imagination_every": 4, "imagination_weight": 0.3})
        out = os.path.join(self.dir, "alpha8_" + name)
        np.savez_compressed(out, header=np.array(json.dumps(header)), **arrays)
        return out, r

    def test_alpha8_format2_file_with_reward_head_loads(self):
        path, src = self._alpha8_file()
        r = small_runner(seed=9)
        rep = r.load_brain(path)
        self.assertTrue("Wx" in (rep.partial + rep.exact), rep.summary_fa())
        self.assertNotIn("wr", r.brain.p)
        for k in src.brain.p:
            self.assertTrue(np.array_equal(src.brain.p[k], r.brain.p[k]), k)
        self.assertEqual(len(r.brain.episodic), len(src.brain.episodic))
        for _ in range(300):
            r.step()
        r.grow_brain()
        for _ in range(100):
            r.step()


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
