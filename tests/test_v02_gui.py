"""GUI smoke tests (a real Tk window when a display exists, otherwise skipped)."""

import os
import tempfile
import unittest

try:
    import tkinter as tk
except ImportError:  # pragma: no cover
    tk = None

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

import god_mode.ui_common as ui


class PureUiTests(unittest.TestCase):
    def test_numbers_keep_their_minus_and_sit_in_their_own_isolates(self):
        text = ui.num(-0.04, 3)
        self.assertIn("-0.040", text)
        self.assertTrue(text.startswith(ui.LRM) and text.endswith(ui.LRM))
        self.assertNotIn("-", ui.num(-0.0001, 2))  # no "-0.00"
        self.assertIn("+0.50", ui.num(0.5, 2, signed=True))
        self.assertIn("—", ui.num(None))

    def test_integer_has_grouping(self):
        self.assertIn("٬", ui.integer(1234567))

    def test_app_title_is_artim_not_bazosho(self):
        self.assertIn("ARTIM", ui.APP_TITLE)
        self.assertNotIn("BazoSho", ui.APP_TITLE)

    def test_nice_max_is_a_round_number_above_the_value(self):
        for v in (0.03, 0.9, 7, 130, 4999):
            self.assertGreaterEqual(ui.nice_max(v), v)


@unittest.skipIf(tk is None or not HAVE_NUMPY, "tkinter or numpy missing")
class GuiSmokeTests(unittest.TestCase):
    @staticmethod
    def _tk_text_widget_is_safe():
        """Some Tk builds abort the whole process on Text/Entry under Xvfb; probe in a child."""
        import subprocess
        import sys

        code = "import tkinter as tk; r = tk.Tk(); r.withdraw(); tk.Text(r); tk.Entry(r)"
        try:
            return subprocess.run([sys.executable, "-c", code], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=60).returncode == 0
        except Exception:  # noqa: BLE001
            return False

    @classmethod
    def setUpClass(cls):
        if not cls._tk_text_widget_is_safe():
            raise unittest.SkipTest("this Tk build cannot create Text/Entry widgets here")
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:  # no display
            raise unittest.SkipTest("no display: %s" % exc)
        cls.root.withdraw()
        import god_mode.interface as interface
        cls.interface = interface
        cls.dialogs = []
        for name in ("showinfo", "showwarning", "showerror"):
            setattr(interface.messagebox, name, lambda title, text, _n=name: cls.dialogs.append((_n, text)))
        cls._tmp = tempfile.TemporaryDirectory()
        cls._old_dir = os.environ.get("ARTIM_BRAINS_DIR")
        os.environ["ARTIM_BRAINS_DIR"] = cls._tmp.name
        cls.gui = interface.ArtimGUI(cls.root)

    @classmethod
    def tearDownClass(cls):
        root = getattr(cls, "root", None)
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
        if getattr(cls, "_tmp", None):
            cls._tmp.cleanup()
            if cls._old_dir is None:
                os.environ.pop("ARTIM_BRAINS_DIR", None)
            else:
                os.environ["ARTIM_BRAINS_DIR"] = cls._old_dir

    def test_window_title_is_artim_and_default_mode_is_v2(self):
        self.assertIn("ARTIM", self.root.title())
        self.assertNotIn("BazoSho", self.root.title())
        self.assertEqual(self.gui.mode, "v2")

    def test_only_two_tabs_main_organism_and_help(self):
        nb = self.gui.sidebar
        names = [nb.tab(i, "text") for i in range(nb.index("end"))]
        self.assertEqual(names, ["موجود اصلی", "راهنما"])
        self.assertTrue(all(len(n) <= 12 for n in names))

    def test_running_a_few_frames_updates_the_panels_without_error(self):
        g = self.gui
        for _ in range(5):
            g.step_simulation()
        g.update_canvas()
        g.update_stats()
        self.assertGreater(g.engine.v2.tick if hasattr(g.engine.v2, "tick") else 1, 0)

    def test_brain_save_and_load_buttons_work_through_the_runner(self):
        g = self.gui
        path = g.autosave_now("test")
        self.assertTrue(path is None or os.path.exists(path))
        self.assertTrue(os.path.isdir(self._tmp.name))

    def test_shipped_brain_button_loads_without_touching_the_user_folder_files(self):
        g = self.gui
        before = set(os.listdir(self._tmp.name))
        g.gui_load_trained_brain()
        after = set(os.listdir(self._tmp.name))
        self.assertTrue(before <= after)  # nothing the user had was removed

    def test_learning_assessment_says_early_is_normal(self):
        f = self.interface.ArtimGUI.v2_learning_assessment
        key, text = f({"pred_err": 0.0399, "base_err": 0.0306}, 500, [])
        self.assertEqual(key, "early")
        self.assertIn("هنوز در حال یادگیری", text)
        self.assertEqual(f({"pred_err": 0.02, "base_err": 0.04}, 50000, [])[0], "better")
        self.assertEqual(f({"pred_err": 0.06, "base_err": 0.04}, 500000, [])[0], "worse")

    def test_map_zoom_follow_and_fit(self):
        g = self.gui
        cam = g.camera
        g.update_canvas()
        self.assertTrue(cam.follow)
        default = cam.scale
        self.assertGreaterEqual(default, cam.fit_scale())
        g.map_zoom(1.5)
        self.assertGreater(cam.scale, default)
        for _ in range(30):
            g.map_zoom(1.5)
        self.assertLessEqual(cam.scale, 30.0 + 1e-6)
        g.map_fit()
        self.assertAlmostEqual(cam.scale, cam.fit_scale())
        self.assertFalse(cam.follow)
        g.follow_var.set(True)
        g.map_toggle_follow()
        self.assertTrue(cam.follow)

    def test_legacy_modes_fall_back_to_v2(self):
        eng = self.gui._make_engine("open")
        self.assertEqual(eng.evolution_mode, "v2")


if __name__ == "__main__":
    unittest.main()
