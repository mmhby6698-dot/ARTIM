"""v0.17: mode single_learner — one organism, pain/pleasure learning, eye, world."""

import ast
import inspect
import json
import random
import sys
import tempfile
import textwrap
import unittest

from cognition import sl_net
from cognition.sl_net import EYE_BOUNDS, INPUT_KEYS, OUTPUT_KEYS, SingleLearnerNet
from core import open_evolution, single_learner
from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from world import sl_world


def make_sl(seed=21, **overrides):
    tmp = tempfile.mkdtemp(prefix="v017_")
    cfg = {"evolution_mode": "single_learner", "archive_enabled": False, "champions_dir": tmp,
           "champion_autosave_on_extinction": False}
    cfg.update(overrides)
    return SimulationEngine(seed=seed, archive=ArchiveStore(directory=tmp, enabled=False), config_overrides=cfg)


def clear_around(engine, x, y, r=3):
    env = engine.env
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            cell = env.topology.normalize(x + dx, y + dy)
            env.objects.pop(cell, None)
            env.resources.pop(cell, None)
            engine.sl_world.seeds.pop(cell, None)
    engine.sl_world.threats = []


def bandit(learning, seed, steps=3000):
    net = SingleLearnerNet(hidden=8, memory=0, seed=seed)
    net.seed_rng(seed + 1)
    net.learning = learning
    rng = random.Random(seed + 2)
    hits = []
    for _ in range(steps):
        ctx = rng.random() < 0.5
        net.observe({"sl_pattern_a": 1.0 if ctx else -1.0})
        out = net.decide().channel_values["move_x"]
        good = (out > 0) == ctx
        net.apply_reward(1.0 if good else -1.0)
        hits.append(good)
    tail = hits[-500:]
    return sum(tail) / float(len(tail))


class SingleLearnerTests(unittest.TestCase):
    def test_world_is_200_torus_with_one_organism(self):
        e = make_sl()
        self.assertEqual((e.env.width, e.env.height), (200, 200))
        self.assertTrue(e.env.topology.wraps)
        self.assertEqual(len(e.organisms), 1)
        self.assertEqual(e.organisms[0].arch_type, "single_learner")
        self.assertGreater(len(e.env.objects), 100)
        self.assertGreater(len(e.sl_world.threats), 0)
        self.assertNotEqual(make_sl(seed=None).seed, make_sl(seed=None).seed)

    def test_population_stays_one_over_many_lives(self):
        e = make_sl(sl_start_energy=25.0)
        for _ in range(800):
            e.step()
            self.assertEqual(sum(1 for o in e.organisms if o.alive), 1)
            self.assertEqual(len(e.organisms), 1)
        self.assertGreater(e.sl_life, 3)
        self.assertEqual(len(e.sl_lives), e.sl_life - 1)
        rec = e.sl_lives[0]
        for key in ("lifespan", "reward", "eaten", "actions", "cause"):
            self.assertIn(key, rec)

    def test_respawn_keeps_learned_weights_plus_mutation(self):
        e = make_sl()
        for _ in range(20):
            e.step()
        old = e.sl_organism
        fresh = SingleLearnerNet(e.limits, seed=999)
        old.energy = -50.0
        e.step()
        new = e.sl_organism
        self.assertIsNot(new, old)
        self.assertEqual(e.sl_life, 2)
        a = [w for row in old.cognition.w1 for w in row]
        b = [w for row in new.cognition.w1 for w in row]
        c = [w for row in fresh.w1 for w in row]
        diff_parent = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
        diff_fresh = sum(abs(x - y) for x, y in zip(c, b)) / len(a)
        self.assertGreater(diff_parent, 0.0)
        self.assertLess(diff_parent, diff_fresh / 5.0)
        self.assertEqual(new.cognition.m, [0.0] * new.cognition.memory)  # STM reset
        for key, (lo, hi) in EYE_BOUNDS.items():
            self.assertTrue(lo <= new.cognition.eye[key] <= hi)

    def test_reward_signs_feed_and_punish(self):
        e = make_sl()
        self.assertGreater(e._sl_reward(10.0, 0.0, False), 0)
        self.assertLess(e._sl_reward(-10.0, 0.0, False), 0)
        self.assertLessEqual(e._sl_reward(10.0, 0.0, True), -4.0)
        before = e.sl_organism.energy
        e.sl_feed()
        self.assertGreater(e.sl_organism.energy, before)
        e.step()
        self.assertGreater(e.sl_feeling, 0.5)  # direct pleasure dominates
        e.sl_punish()
        e.step()
        self.assertLess(e.sl_feeling, -0.5)
        sensors = e._sl_sensors(e.sl_organism)
        self.assertAlmostEqual(sensors["sl_feeling"], e.sl_feeling)

    def test_learning_rule_moves_weights_with_reward_sign(self):
        for reward in (1.0, -1.0):
            net = SingleLearnerNet(hidden=4, memory=0, seed=3)
            net.seed_rng(4)
            net.observe({"sl_pattern_a": 1.0})
            net.decide()
            before = [list(r) for r in net.w2]
            traces = [list(r) for r in net.e2]
            net.apply_reward(reward)
            dot = sum((net.w2[k][j] - before[k][j]) * traces[k][j]
                      for k in range(len(before)) for j in range(len(before[k])))
            self.assertGreater(dot * reward, 0.0)
            net2 = SingleLearnerNet(hidden=4, memory=0, seed=3)
            net2.learning = False
            net2.observe({}); net2.decide()
            frozen = [list(r) for r in net2.w2]
            net2.apply_reward(reward)
            self.assertEqual(frozen, net2.w2)

    def test_toy_task_learning_beats_no_learning(self):
        learn = [bandit(True, s) for s in (1, 2, 3)]
        control = [bandit(False, s) for s in (1, 2, 3)]
        self.assertGreater(sum(learn) / 3.0, 0.8)
        self.assertLess(sum(control) / 3.0, 0.65)
        self.assertGreater(min(learn), max(control))

    def test_pulse_patterns_are_sensed_distinctly(self):
        traces = {}
        for kind in ("short", "long", "rhythm"):
            e = make_sl()
            slw = e.sl_world
            slw.pulse_pattern(kind, 10)
            traces[kind] = [tuple(slw.pattern_values(t)[k] for k in ("short", "long", "rhythm")) for t in range(10, 40)]
        self.assertEqual(len(set(map(tuple, traces.values()))), 3)
        self.assertEqual(sum(1 for v in traces["short"] if v[0] > 0), 1)
        self.assertGreater(sum(1 for v in traces["long"] if v[1] > 0), 10)
        rhythm = [v[2] > 0 for v in traces["rhythm"]]
        self.assertTrue(any(rhythm) and not all(rhythm[:24]))
        with self.assertRaises(ValueError):
            e.sl_world.pulse_pattern("nope", 1)

    def test_human_presence_is_torus_aware(self):
        e = make_sl()
        org = e.sl_organism
        org.x, org.y = 1, 100
        e.sl_set_presence(198, 100)
        s = e._sl_sensors(org)
        self.assertEqual(s["sl_presence_on"], 1.0)
        self.assertLess(s["sl_presence_dx"], 0.0)  # shorter way is across the edge
        self.assertLess(s["sl_presence_dist"], 0.05)
        e.sl_clear_presence()
        self.assertEqual(e._sl_sensors(org)["sl_presence_on"], 0.0)

    def test_objects_block_movement_grab_build_and_shelter(self):
        e = make_sl()
        env, slw, org = e.env, e.sl_world, e.sl_organism
        org.x, org.y = 50, 50
        clear_around(e, 50, 50)
        env.objects[(51, 50)] = "stone"
        self.assertTrue(env.is_blocked((51, 50)))
        org.sl_facing = 0.0
        slw.act(org, {"grab": 1.0}, (0, 0), 1)
        self.assertEqual(org.sl_carry, "stone")
        self.assertNotIn((51, 50), env.objects)
        slw.act(org, {"place": 1.0}, (0, 0), 2)
        self.assertEqual(env.objects.get((51, 50)), "stone")
        self.assertIsNone(org.sl_carry)
        env.terrain[50][50] = 3  # hazard cell
        open_drain = None
        env.objects.pop((51, 50))
        open_drain = env.local_drain((50, 50), 1)
        self.assertGreater(open_drain, 0.0)
        env.objects[(51, 50)] = "wood"
        env.objects[(49, 50)] = "stone"
        self.assertTrue(slw.enclosed((50, 50)))
        self.assertEqual(env.local_drain((50, 50), 1), 0.0)

    def test_seeds_planted_on_fertile_ground_grow_food(self):
        e = make_sl()
        env, slw, org = e.env, e.sl_world, e.sl_organism
        org.x, org.y = 60, 60
        clear_around(e, 60, 60)
        env.terrain[60][60] = 1  # fertile
        slw.seeds[(60, 60)] = 1
        slw.act(org, {"grab": 1.0}, (0, 0), 5)
        self.assertEqual(org.sl_carry, "seed")
        slw.act(org, {"place": 1.0}, (0, 0), 6)
        self.assertIn((60, 60), slw.plants)
        ready = slw.plants[(60, 60)]["ready"]
        slw.tick(ready - 1, None)
        self.assertNotIn((60, 60), env.resources)
        slw.tick(ready, None)
        self.assertIn((60, 60), env.resources)
        self.assertEqual(env.resource_kinds.get((60, 60)), "rich")

    def test_predator_drains_energy_and_is_blocked_by_walls(self):
        e = make_sl()
        env, slw, org = e.env, e.sl_world, e.sl_organism
        org.x, org.y = 80, 80
        clear_around(e, 80, 80, r=4)
        slw.threats = [{"x": 81, "y": 80}]
        before = org.energy
        drain = slw.tick(1, org)
        self.assertGreater(drain, 0.0)
        self.assertLess(org.energy, before)
        # caged predator never leaves
        slw.threats = [{"x": 100, "y": 100}]
        clear_around(e, 100, 100, r=2)
        slw.threats = [{"x": 100, "y": 100}]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    env.objects[(100 + dx, 100 + dy)] = "stone"
        for t in range(2, 60):
            slw.tick(t, None)
        self.assertEqual((slw.threats[0]["x"], slw.threats[0]["y"]), (100, 100))
        # sheltered organism is not drained
        org.x, org.y = 80, 80
        slw.threats = [{"x": 81, "y": 80}]
        env.objects[(80, 79)] = "stone"
        env.objects[(80, 81)] = "wood"
        self.assertEqual(slw.tick(61, org), 0.0)

    def test_eye_sees_objects_and_is_blocked(self):
        e = make_sl()
        env, slw, org = e.env, e.sl_world, e.sl_organism
        org.x, org.y = 120, 120
        clear_around(e, 120, 120, r=8)
        org.sl_facing = 0.0
        env.resources[(124, 120)] = 10.0
        eye = {"rays": 1, "fov": 0.5, "range": 10}
        seen_food = slw.cast_rays(org, eye)[0]
        env.objects[(122, 120)] = "stone"
        seen_stone = slw.cast_rays(org, eye)[0]
        self.assertNotEqual(seen_food[:3], seen_stone[:3])
        self.assertLess(seen_stone[3], seen_food[3])
        org.x = 199
        env.objects[(2, 120)] = "wood"
        wrapped = slw.cast_rays(org, eye)[0]
        self.assertLess(wrapped[3], 1.0)  # sees across the torus edge
        s = e._sl_sensors(org)
        self.assertEqual(len(s["sl_vision"]), org.cognition.eye["rays"])

    def test_no_behavior_rules_exist(self):
        """Decision/learning code never branches on a named sensor; sensors carry no meaning."""
        sensor_names = set(INPUT_KEYS) | {"sl_vision"}
        for func in (SingleLearnerNet.decide, SingleLearnerNet.apply_reward, SingleLearnerNet.mutate,
                     single_learner.SingleLearnerMixin._sl_step, single_learner.SingleLearnerMixin._sl_reward,
                     sl_world.SingleLearnerWorld.act):
            tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
            consts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
            self.assertFalse(consts & sensor_names, "%s reads sensor %s" % (func.__name__, consts & sensor_names))
        # the world's act() only reacts to the organism's own output channels
        tree = ast.parse(textwrap.dedent(inspect.getsource(sl_world.SingleLearnerWorld.act)))
        chans = {n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "chan" and isinstance(n.args[0], ast.Constant)}
        self.assertTrue(chans <= set(OUTPUT_KEYS))
        # no hand-written policy symbols anywhere in the new modules
        for module in (sl_net, single_learner, sl_world):
            src = inspect.getsource(module).lower()
            for word in ("flee", "chase", "go_to_food", "seek_food", "avoid_", "policy_rule", "if threat"):
                self.assertNotIn(word, src)

    def test_open_mode_untouched_by_reward(self):
        src = inspect.getsource(open_evolution)
        self.assertNotIn("single_learner", src)
        self.assertNotIn("apply_reward", src)

    def test_learning_off_control_and_state_roundtrip(self):
        e = make_sl(sl_learning=False)
        self.assertFalse(e.sl_organism.cognition.learning)
        for _ in range(30):
            e.step()
        state = e.to_dict()
        json.dumps(state)
        self.assertIn("single_learner", state)
        e2 = make_sl()
        e2.from_dict(json.loads(json.dumps(state)))
        self.assertEqual(e2.sl_life, e.sl_life)
        self.assertIsNotNone(e2.sl_organism)
        e2.step()

    @unittest.skipIf(sys.version_info < (3, 9), "Tk on 3.8 aborts in this environment (pre-existing)")
    def test_gui_single_learner_tab(self):
        import tkinter as tk
        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("no display")
        from god_mode.interface import BazoShoGUI
        try:
            gui = BazoShoGUI(root)
            gui.gui_new_single_world()
            for _ in range(10):
                gui.engine.step()

            class Click:
                x, y = 120, 90
            gui.on_canvas_click(Click)
            self.assertIsNotNone(gui.engine.sl_world.presence)
            gui.gui_sl_feed(); gui.gui_sl_punish(); gui.gui_sl_pulse("long"); gui.gui_sl_zoom(-8)
            gui.update_canvas(); gui.update_stats(); root.update()
            self.assertTrue(gui.canvas.find_withtag("minimap"))
            self.assertIn("زندگی", gui.lbl_sl.cget("text"))
        finally:
            root.destroy()


if __name__ == "__main__":
    unittest.main()
