"""alpha.11 bio brain: act/observe, growth, save/load, old v2 files stay v2."""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from cognition.v2.bio_brain import BioBrain
from cognition.v2.brain import V2Brain
from core import brain_io
from core.v2_runner import V2Runner


def bio_runner(seed=3, **extra):
    cfg = {"v2_brain_kind": "bio", "v2_size": 20, "v2_genome": {"hidden": 16, "wm_hidden": 8}}
    cfg.update(extra)
    return V2Runner(cfg, seed=seed)


def v2_runner(seed=3, **extra):
    cfg = {"v2_size": 20, "v2_genome": {"hidden": 16, "wm_hidden": 12}}
    cfg.update(extra)
    return V2Runner(cfg, seed=seed)


class BioBrainTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="artim_bio_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def test_bio_steps_and_learns(self):
        r = bio_runner()
        self.assertEqual(r.brain.kind, "bio")
        self.assertIsInstance(r.brain, BioBrain)
        for _ in range(300):
            r.step()
        self.assertGreater(r.brain.updates, 0)
        self.assertTrue(np.isfinite(r.brain.err_fast))

    def test_growth_does_not_crash_and_adds_neurons(self):
        r = bio_runner()
        for _ in range(50):
            r.step()
        old = r.brain.H
        ev = r.grow_brain(reason="manual")
        self.assertIsNotNone(ev)
        self.assertEqual(r.brain.H, old + 8)
        for _ in range(50):
            r.step()
        self.assertTrue(np.isfinite(r.brain.err_fast))

    def test_bio_save_load_round_trip(self):
        a = bio_runner(seed=11)
        for _ in range(200):
            a.step()
        path = a.save_brain(os.path.join(self.dir, "bio.npz"))
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
        self.assertEqual(header["kind"], "bio")
        b = v2_runner(seed=99)  # default kind v2; file must override
        report = b.load_brain(path)
        self.assertEqual(b.brain.kind, "bio")
        self.assertIsInstance(b.brain, BioBrain)
        self.assertTrue(np.allclose(a.brain.W_in, b.brain.W_in))
        self.assertTrue(np.allclose(a.brain.W_rec, b.brain.W_rec))
        self.assertIn("شبیه مغز زنده", report.summary_fa())

    def test_old_v2_file_still_loads_as_v2(self):
        a = v2_runner(seed=5)
        for _ in range(150):
            a.step()
        path = a.save_brain(os.path.join(self.dir, "v2.npz"))
        b = bio_runner(seed=7)
        self.assertEqual(b.brain.kind, "bio")
        b.load_brain(path)
        self.assertEqual(b.brain.kind, "v2")
        self.assertIsInstance(b.brain, V2Brain)
        for k in a.brain.p:
            self.assertTrue(np.array_equal(a.brain.p[k], b.brain.p[k]), k)

    def test_start_fresh_brain_switches_kind(self):
        r = v2_runner()
        self.assertEqual(r.brain.kind, "v2")
        r.start_fresh_brain("bio")
        self.assertEqual(r.brain.kind, "bio")
        r.start_fresh_brain("v2")
        self.assertEqual(r.brain.kind, "v2")

    def test_clone_weights_keeps_learning(self):
        r = bio_runner(seed=2)
        for _ in range(100):
            r.step()
        other = r.brain.clone_weights(seed=8)
        self.assertTrue(np.allclose(r.brain.W_in, other.W_in))
        self.assertEqual(other.H, r.brain.H)
        # fresh state
        self.assertTrue(np.allclose(other.v, 0))


if __name__ == "__main__":
    unittest.main()
