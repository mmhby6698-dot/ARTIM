"""v0.15.1: per-era counter reset on reseed, gentler world knobs, canvas edges."""

import tempfile
import unittest

from cognition.contract import Action
from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from world.physics import Physics


def make_open(seed=3, **overrides):
    tmp = tempfile.mkdtemp(prefix="v0151_")
    cfg = {
        "evolution_mode": "open",
        "archive_enabled": False,
        "champions_dir": tmp,
        "champion_autosave_on_extinction": False,
    }
    cfg.update(overrides)
    return SimulationEngine(seed=seed, archive=ArchiveStore(directory=tmp, enabled=False), config_overrides=cfg)


class CounterResetTests(unittest.TestCase):
    def test_action_counts_reset_on_extinction_reseed(self):
        eng = make_open(seed=5)
        eng.env.action_counts["push"] = 17
        eng.env.action_counts["teach"] = 4
        for org in eng.organisms:
            org.energy = 0
            org.alive = False
        before_eras = len(eng.open_era_stats)
        eng.step()
        self.assertGreater(len(eng.open_era_stats), before_eras)
        self.assertTrue(any(o.alive for o in eng.organisms))
        self.assertEqual(eng.env.action_counts.get("push", 0), 0)
        self.assertEqual(eng.env.action_counts.get("teach", 0), 0)

    def test_counts_accumulate_within_era(self):
        eng = make_open(seed=6)
        org = eng.organisms[0]
        eng._publish_social_state()
        org.apply_action(Action((0, 0), channel_values={"mark": 0.9}), eng.env)
        self.assertEqual(eng.env.action_counts["mark"], 1)
        eng.step()
        if len(eng.open_era_stats) == 0:
            self.assertGreaterEqual(eng.env.action_counts["mark"], 1)


class GentleWorldTests(unittest.TestCase):
    def test_gentle_defaults(self):
        eng = make_open(seed=7)
        self.assertLessEqual(eng.env.hazard_drain, 0.5)
        self.assertLessEqual(eng.env.night_metabolism_bonus, 0.25)
        self.assertLessEqual(float(eng.config.get("rich_brain_cost", 1)), 0.02)
        self.assertGreaterEqual(int(eng.config.get("resource_spawn_rate", 0)), 7)
        toxic = eng.env.resource_table["toxic"]["weight"]
        self.assertLessEqual(toxic, 0.06)

    def test_reseed_energy_knob(self):
        eng = make_open(seed=8, open_reseed_energy=130)
        for org in eng.organisms:
            org.energy = 0
            org.alive = False
        eng.step()
        alive = [o for o in eng.organisms if o.alive]
        self.assertTrue(alive)
        self.assertTrue(all(o.energy >= 129 for o in alive))


class EdgePhysicsTests(unittest.TestCase):
    def test_clamp_keeps_positions_inside_on_all_edges_and_corners(self):
        eng = make_open(seed=9, rich_world=False)
        W, H = eng.env.width, eng.env.height
        org = eng.organisms[0]
        cases = [
            ((0, 0), (-1, 0)), ((0, 0), (0, -1)), ((0, 0), (-1, -1)),
            ((W - 1, 0), (1, 0)), ((W - 1, 0), (0, -1)), ((W - 1, 0), (1, -1)),
            ((0, H - 1), (-1, 0)), ((0, H - 1), (0, 1)), ((0, H - 1), (-1, 1)),
            ((W - 1, H - 1), (1, 0)), ((W - 1, H - 1), (0, 1)), ((W - 1, H - 1), (1, 1)),
        ]
        for start, move in cases:
            org.x, org.y = start
            org.energy = 100
            org.alive = True
            org.apply_action(Action(move), eng.env)
            self.assertTrue(0 <= org.x < W and 0 <= org.y < H, (start, move, org.x, org.y))
            self.assertIn(org, eng.organisms)
            self.assertTrue(org.alive)

    def test_push_at_edges_and_corners_stays_in_world(self):
        eng = make_open(seed=10, rich_world=False)
        W, H = eng.env.width, eng.env.height
        a, b = eng.organisms[0], eng.organisms[1]
        cases = [
            ((1, 0), (0, 0), (-1, 0)),
            ((W - 2, 0), (W - 1, 0), (1, 0)),
            ((0, 1), (0, 0), (0, -1)),
            ((0, H - 2), (0, H - 1), (0, 1)),
            ((W - 1, 1), (W - 1, 0), (0, -1)),
            ((W - 2, H - 1), (W - 1, H - 1), (1, 0)),
            ((1, H - 1), (0, H - 1), (-1, 0)),
            ((W - 1, H - 2), (W - 1, H - 1), (0, 1)),
        ]
        for apos, bpos, move in cases:
            a.x, a.y = apos
            b.x, b.y = bpos
            a.energy = b.energy = 100
            a.alive = b.alive = True
            eng._publish_social_state()
            a.apply_action(Action(move, channel_values={"push": 0.9}), eng.env)
            self.assertTrue(0 <= b.x < W and 0 <= b.y < H, (apos, bpos, move, b.x, b.y))
            self.assertTrue(b.alive)
            self.assertIn(b, eng.organisms)

    def test_clamp_helper(self):
        self.assertEqual(Physics.clamp_position((-3, 80), 50, 50), (0, 49))


class CanvasEdgeRenderTests(unittest.TestCase):
    def test_corner_organisms_are_inside_visible_canvas(self):
        import sys
        if sys.version_info < (3, 9):
            # Building the Tk GUI aborts inside xcb on this box's Python 3.8
            # (pre-existing; no other test constructs the GUI). The same check
            # runs on 3.13.
            self.skipTest("Tk GUI construction aborts on Python 3.8 here")
        try:
            import tkinter as tk
        except ImportError:
            self.skipTest("tkinter missing")
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("no display")
        try:
            from god_mode.interface import BazoShoGUI
            root.geometry("800x500")
            gui = BazoShoGUI(root)
            root.update()
            root.geometry("800x500")
            root.update_idletasks()
            root.update()
            eng = gui.engine
            W, H = eng.env.width, eng.env.height
            orgs = [o for o in eng.organisms if o.alive]
            spots = [(0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)]
            for org, spot in zip(orgs, spots):
                org.x, org.y = spot
            gui.update_canvas()
            root.update()
            canvas = gui.canvas
            cw, ch = canvas.winfo_width(), canvas.winfo_height()
            ws, hs, _vw, _vh = gui._canvas_scale()
            for org, spot in zip(orgs, spots):
                ex, ey = org.x * ws, org.y * hs
                matches = [
                    canvas.coords(i) for i in canvas.find_all()
                    if canvas.type(i) == "rectangle"
                    and abs(canvas.coords(i)[0] - ex) < 0.5
                    and abs(canvas.coords(i)[1] - ey) < 0.5
                ]
                self.assertTrue(matches, "no rectangle for %s" % (spot,))
                rect = matches[0]
                self.assertLessEqual(rect[2], cw + 1.0, spot)
                self.assertLessEqual(rect[3], ch + 1.0, spot)
                self.assertGreaterEqual(rect[0], -1.0, spot)
                self.assertGreaterEqual(rect[1], -1.0, spot)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
