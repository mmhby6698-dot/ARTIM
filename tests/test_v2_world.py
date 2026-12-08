"""ARTIM v2 world, runner, curriculum, symbols, principles."""

import ast
import inspect
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from world import v2_world
from world.v2_world import FOOD, STONE, V2World

if np is not None:
    from cognition.v2 import brain as v2_brain
    from core import v2_runner
    from core.v2_runner import V2Runner


def eats(learning, ticks=20000, seed=11):
    r = V2Runner({"v2_size": 12, "v2_food_density": 0.06, "v2_learning": learning, "v2_auto_advance": False}, seed=seed)
    for _ in range(ticks - 5000):
        r.step()
    before = r.world.counters.get("eat", 0)
    for _ in range(5000):
        r.step()
    return r.world.counters.get("eat", 0) - before


class V2WorldTests(unittest.TestCase):
    def test_symbols_are_sensed_and_emitted(self):
        w = V2World({"v2_size": 16, "v2_symbol_ticks": 5}, seed=1)
        dim = w.obs_dim(7)
        self.assertEqual(len(w.observe(7)), dim)
        sym_at = 4 * 7 + 3 + 3 + 1 + 1 + 3
        w.send_symbol(3)
        seen = []
        for _ in range(8):
            o = w.observe(7)
            seen.append(o[sym_at:sym_at + 8])
            w.step((0, 0, 0))
        self.assertEqual(seen[0][3], 1.0)
        self.assertEqual(sum(seen[0]), 1.0)
        self.assertEqual(sum(seen[-1]), 0.0)
        w.step((0, 0, 6))
        last = w.symbol_log[-1]
        self.assertEqual((last["who"], last["symbol"]), ("organism", 5))
        with self.assertRaises(ValueError):
            w.send_symbol(8)

    def test_levels_add_physics(self):
        w = V2World({"v2_size": 24}, seed=2)
        self.assertEqual(w.predators, [])
        self.assertFalse(any(v == STONE for v in w.cells))
        w.set_level(2)
        self.assertEqual(len(w.predators), 2)
        w.set_level(3)
        self.assertTrue(any(v == STONE for v in w.cells))
        w.set_level(0)
        self.assertEqual(w.predators, [])

    def test_presence_is_torus_aware_and_eye_sees_food(self):
        w = V2World({"v2_size": 20}, seed=3)
        w.cells = [0] * 400
        w.x, w.y, w.facing = 1, 10, 1  # facing east
        w.set_presence(19, 10)
        o = w.observe(1, 0.5, 8)
        pres = o[4 + 3 + 3 + 1 + 1: 4 + 3 + 3 + 1 + 1 + 3]
        self.assertLess(pres[0], 0.0)
        self.assertEqual(pres[2], 1.0)
        w.place_food(4, 10)
        ray = w.observe(1, 0.5, 8)[:4]
        self.assertEqual(tuple(ray[:3]), v2_world.COLORS[FOOD])
        self.assertAlmostEqual(ray[3], 3 / 8.0)

    def test_feed_and_punish_signs(self):
        w = V2World({"v2_size": 16}, seed=4)
        w.feed()
        r, _ = w.step((0, 0, 0))
        self.assertGreater(r, 0.5)
        w.punish()
        r, _ = w.step((0, 0, 0))
        self.assertLess(r, -0.5)
        w.energy = 0.1
        r, died = w.step((0, 0, 0))
        self.assertTrue(died)
        self.assertLess(r, 0)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_curriculum_advances_automatically(self):
        r = V2Runner({"v2_size": 16, "v2_start_energy": 3.0, "v2_advance_window": 2, "v2_advance_lifespan": 5,
                      "v2_advance_min_ticks": 0, "v2_regress": False}, seed=5)
        for _ in range(3000):
            r.step()
            if r.world.level >= 2:
                break
        self.assertGreaterEqual(r.max_level, 1)
        self.assertGreater(len(r.level_history), 1)
        r.set_level(4)
        self.assertEqual(r.world.level, 4)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_inherit_keeps_weights_exactly_and_genome_mode_mutates(self):
        r = V2Runner({"v2_size": 16, "v2_start_energy": 5.0, "v2_auto_advance": False}, seed=6)
        old = r.brain
        while r.life == 1:
            r.step()
        for k in old.p:
            self.assertTrue(np.array_equal(old.p[k], r.brain.p[k]))
        r2 = V2Runner({"v2_size": 16, "v2_start_energy": 5.0, "v2_inherit": False, "v2_auto_advance": False}, seed=7)
        genomes = set()
        for _ in range(3000):
            r2.step()
            genomes.add(json.dumps(r2.brain.genome, sort_keys=True))
        self.assertGreater(len(genomes), 1)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_agent_learns_to_reach_food_better_than_random(self):
        learned, control = eats(True), eats(False)
        self.assertGreater(learned, 1.5 * control)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_no_hand_coded_behaviour(self):
        brain_src = inspect.getsource(v2_brain)
        for word in ("v2_world", "COLORS", "FOOD", "predator", "presence", "symbol_log"):
            self.assertNotIn(word, brain_src)
        # the runner passes the brain's actions to the world unchanged
        tree = ast.parse(textwrap.dedent(inspect.getsource(v2_runner.V2Runner.step)))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "step"]
        self.assertTrue(any(isinstance(c.args[0], ast.Name) and c.args[0].id == "actions" for c in calls))
        assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(getattr(t, "id", None) == "actions" for t in n.targets)]
        self.assertEqual(len(assigns), 1)  # only `actions = b.act(obs)`
        # the brain never reads a fixed observation index (no meaning attached)
        for func in (v2_brain.V2Brain.act, v2_brain.V2Brain.loss_and_grads, v2_brain.V2Brain.update):
            t = ast.parse(textwrap.dedent(inspect.getsource(func)))
            for n in ast.walk(t):
                if isinstance(n, ast.Subscript) and getattr(n.value, "id", None) == "x":
                    self.fail("brain indexes the observation directly")
        # world.step only branches on the action numbers, never on observations
        src = inspect.getsource(V2World.step)
        self.assertNotIn("observe(", src)

    def test_old_modes_do_not_import_numpy(self):
        code = ("import sys, tempfile; sys.path.insert(0, '.');\n"
                "from core.engine import SimulationEngine\nfrom storage.archive import ArchiveStore\n"
                "t = tempfile.mkdtemp()\n"
                "e = SimulationEngine(seed=1, archive=ArchiveStore(directory=t, enabled=False), "
                "config_overrides={'archive_enabled': False, 'champions_dir': t})\n"
                "e.step()\nprint('numpy' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False", out.stderr[-500:])

    @unittest.skipIf(np is None, "numpy not installed")
    def test_engine_v2_mode_roundtrip(self):
        from core.engine import SimulationEngine
        from storage.archive import ArchiveStore
        t = tempfile.mkdtemp()
        cfg = {"evolution_mode": "v2", "archive_enabled": False, "champions_dir": t,
               "champion_autosave_on_extinction": False}
        e = SimulationEngine(archive=ArchiveStore(directory=t, enabled=False), config_overrides=cfg)
        for _ in range(200):
            e.step()
        self.assertEqual(e.v2.tick, 200)
        state = json.loads(json.dumps(e.to_dict()))
        e2 = SimulationEngine(archive=ArchiveStore(directory=t, enabled=False), config_overrides=cfg)
        e2.from_dict(state)
        self.assertEqual(e2.v2.tick, 200)
        e2.step()

    @unittest.skipIf(np is None or sys.version_info < (3, 9), "needs numpy; Tk on 3.8 aborts here (pre-existing)")
    def test_gui_v2_tab(self):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("no display")
        from god_mode.interface import BazoShoGUI
        try:
            g = BazoShoGUI(root)
            g.gui_new_v2_world()
            for _ in range(30):
                g.engine.step()

            class Click:
                x, y = 60, 60
            g.on_canvas_click(Click)
            self.assertIsNotNone(g.engine.v2.world.presence)
            g.gui_v2_feed(); g.gui_v2_punish(); g.gui_v2_symbol(3)
            g.v2_level_combo.set(g.v2_level_combo["values"][2]); g.gui_v2_set_level()
            self.assertEqual(g.engine.v2.world.level, 2)
            g.update_canvas(); g.update_stats(); root.update()
            self.assertIn("سطح", g.lbl_v2.cget("text"))
            self.assertGreater(g.v2_symbol_list.size(), 0)
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
