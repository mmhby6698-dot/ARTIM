"""Saving / loading the v2 brain: round trip, migration, partial load, corruption, autosave."""

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from core import brain_io
from core.v2_runner import V2Runner


def small_runner(seed=3, **extra):
    cfg = {"v2_size": 20, "v2_genome": {"hidden": 16, "wm_hidden": 12}}
    cfg.update(extra)
    return V2Runner(cfg, seed=seed)


class BrainIoTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="artim_brain_test_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def trained(self, ticks=400):
        r = small_runner()
        for _ in range(ticks):
            r.step()
        return r

    def test_round_trip_gives_identical_weights_and_outputs(self):
        a = self.trained()
        path = a.save_brain(os.path.join(self.dir, "b.npz"))
        b = small_runner(seed=99)
        report = b.load_brain(path)
        self.assertTrue(report.fully_compatible)
        for k in a.brain.p:
            self.assertTrue(np.array_equal(a.brain.p[k], b.brain.p[k]), k)
        x = np.linspace(-1, 1, a.brain.obs_dim)
        a_prev = np.zeros(a.brain.p["Wa"].shape[1])
        out_a = a.brain._core(x, np.zeros(a.brain.H), a_prev)
        out_b = b.brain._core(x, np.zeros(b.brain.H), a_prev)
        self.assertTrue(np.array_equal(np.asarray(out_a[0] if isinstance(out_a, tuple) else out_a),
                                       np.asarray(out_b[0] if isinstance(out_b, tuple) else out_b)))

    def test_header_is_versioned_json_and_write_is_atomic(self):
        a = self.trained(50)
        path = a.save_brain(os.path.join(self.dir, "h.npz"))
        with np.load(path, allow_pickle=False) as z:
            header = json.loads(str(z["header"]))
        self.assertEqual(header["format"], "artim-brain")
        self.assertEqual(header["format_version"], brain_io.FORMAT_VERSION)
        for key in ("app_version", "genome", "layout", "hyper", "curriculum", "stats"):
            self.assertIn(key, header)
        self.assertEqual([n for n in os.listdir(self.dir) if n.endswith(".tmp")], [])

    def test_old_format_file_loads_through_migration(self):
        a = self.trained(100)
        old = os.path.join(self.dir, "old.npz")
        data = {"p__" + k: v for k, v in a.brain.p.items()}
        data.update({"s__" + k: v for k, v in a.brain.slow.items()})
        meta = {"genome": a.brain.genome, "obs_dim": a.brain.obs_dim, "updates": 7, "max_level": 1, "lives": 3, "ticks": 100}
        np.savez_compressed(old, meta=np.array(json.dumps(meta)), **data)
        b = small_runner(seed=5)
        report = b.load_brain(old)
        self.assertTrue(any("تبدیل شد" in n for n in report.notes))
        self.assertTrue(np.array_equal(a.brain.p["Wh"], b.brain.p["Wh"]))
        self.assertEqual(b.world.level, 1)

    def test_newer_format_is_refused_without_touching_the_brain(self):
        a = self.trained(50)
        path = a.save_brain(os.path.join(self.dir, "n.npz"))
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        header = json.loads(str(arrays["header"]))
        header["format_version"] = 99
        arrays["header"] = np.array(json.dumps(header))
        np.savez_compressed(path, **arrays)
        b = small_runner(seed=6)
        before = b.brain.p["Wx"].copy()
        with self.assertRaises(brain_io.BrainFileError) as ctx:
            b.load_brain(path)
        self.assertIn("جدیدتر", str(ctx.exception))
        self.assertTrue(np.array_equal(before, b.brain.p["Wx"]))

    def test_partial_load_when_sensors_grew(self):
        a = self.trained(100)
        path = a.save_brain(os.path.join(self.dir, "p.npz"))
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        header = json.loads(str(arrays["header"]))
        # simulate an OLDER program with fewer sensors: shrink the input dimension by 3
        d = a.brain.obs_dim - 3
        for prefix in ("p__", "m__", "v__", "s__"):
            if prefix + "Wx" in arrays:
                arrays[prefix + "Wx"] = arrays[prefix + "Wx"][:, :d]
            if prefix + "Wm2" in arrays:
                arrays[prefix + "Wm2"] = arrays[prefix + "Wm2"][:d]
            if prefix + "bm2" in arrays:
                arrays[prefix + "bm2"] = arrays[prefix + "bm2"][:d]
        header["layout"]["obs_dim"] = d
        arrays["header"] = np.array(json.dumps(header))
        np.savez_compressed(path, **arrays)
        b = small_runner(seed=8)
        report = b.load_brain(path)
        self.assertIn("Wx", report.partial)
        self.assertFalse(report.fully_compatible)
        self.assertTrue(np.array_equal(b.brain.p["Wx"][:, :d], a.brain.p["Wx"][:, :d]))
        self.assertTrue(np.array_equal(b.brain.p["Wh"], a.brain.p["Wh"]))
        self.assertIn("جزئی", report.summary_fa())

    def test_missing_parts_start_fresh_and_are_reported(self):
        a = self.trained(60)
        path = a.save_brain(os.path.join(self.dir, "m.npz"))
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k not in ("p__Wm1", "s__Wm1", "m__Wm1", "v__Wm1")}
        arrays["p__Legacy"] = np.zeros(3)
        np.savez_compressed(path, **arrays)
        b = small_runner(seed=9)
        report = b.load_brain(path)
        self.assertIn("Wm1", report.new)
        self.assertIn("Legacy", report.unused)
        self.assertIn("تازه", report.summary_fa())

    def test_corrupt_and_foreign_files_leave_the_brain_untouched(self):
        b = small_runner(seed=10)
        before = {k: v.copy() for k, v in b.brain.p.items()}
        junk = os.path.join(self.dir, "junk.npz")
        with open(junk, "wb") as f:
            f.write(b"this is not a zip file")
        foreign = os.path.join(self.dir, "foreign.npz")
        np.savez(foreign, x=np.zeros(2))
        nan = self.trained(30).save_brain(os.path.join(self.dir, "nan.npz"))
        with np.load(nan, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["p__Wx"] = arrays["p__Wx"] * np.nan
        np.savez_compressed(nan, **arrays)
        for bad in (junk, foreign, nan, os.path.join(self.dir, "missing.npz")):
            with self.assertRaises(brain_io.BrainFileError):
                b.load_brain(bad)
        for k, v in before.items():
            self.assertTrue(np.array_equal(v, b.brain.p[k]))

    def test_default_folder_is_outside_the_program_and_autosave_rotates(self):
        os.environ["ARTIM_BRAINS_DIR"] = self.dir
        self.addCleanup(os.environ.pop, "ARTIM_BRAINS_DIR", None)
        self.assertEqual(brain_io.default_brain_dir(), self.dir)
        repo = os.path.dirname(os.path.dirname(os.path.abspath(brain_io.__file__)))
        self.assertFalse(brain_io.default_brain_dir().startswith(repo))
        r = self.trained(30)
        manual = r.save_brain()
        self.assertTrue(os.path.dirname(manual) == self.dir)
        for _ in range(5):
            brain_io.autosave(r, keep=2, tag="t%d" % _)
        self.assertEqual(len(brain_io.list_autosaves()), 2)
        self.assertTrue(os.path.exists(manual))  # rotation never touches manual saves

    def test_shipped_brain_loads(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), brain_io.SHIPPED_BRAIN)
        if not os.path.exists(path):
            self.skipTest("no shipped brain")
        r = V2Runner({"v2_n_orgs": 1}, seed=1)
        report = r.load_brain(path)
        # hearing channels grew obs_dim; old weights kept, new columns zero
        self.assertTrue("Wx" in report.partial or report.fully_compatible, report.summary_fa())
        for _ in range(200):
            r.step()


if __name__ == "__main__":
    unittest.main()
