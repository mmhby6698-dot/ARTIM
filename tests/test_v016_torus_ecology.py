"""v0.16: torus topology, persistent resource ecology, open-mode integrity,
observation-only metrics."""

import inspect
import math
import random
import tempfile
import unittest

from cognition.contract import Action
from cognition.open_net import OpenNetArchitecture
from core import open_evolution
from core.config import DEFAULT_CONFIG, load_config
from core.engine import SimulationEngine
from core.observation import ObservationRecorder, shannon
from entity.evolution import EvolutionSystem
from storage.archive import ArchiveStore
from world.ecology import ResourceEcology
from world.environment import Environment
from world.signals import SignalField
from world.topology import Topology, normalize_topology
from world.traces import TraceField


def make(seed=11, mode="open", **overrides):
    tmp = tempfile.mkdtemp(prefix="v016_")
    cfg = {"evolution_mode": mode, "archive_enabled": False, "champions_dir": tmp,
           "champion_autosave_on_extinction": False}
    cfg.update(overrides)
    return SimulationEngine(seed=seed, archive=ArchiveStore(directory=tmp, enabled=False), config_overrides=cfg)


class TopologyTests(unittest.TestCase):
    def test_torus_wraps_and_uses_minimum_image(self):
        t = Topology(10, 8, "torus")
        self.assertEqual(t.step(9, 0, 1, -1)[:2], (0, 7))
        self.assertEqual(t.step(0, 7, -1, 1)[:2], (9, 0))
        self.assertFalse(t.step(9, 0, 1, 0)[2])
        self.assertEqual(t.delta(0, 0, 9, 7), (-1, -1))
        self.assertAlmostEqual(t.distance((0, 0), (9, 0)), 1.0)
        self.assertAlmostEqual(t.distance((1, 1), (8, 6)), math.hypot(3, 3))
        self.assertEqual(t.direction(0, 3, 9, 3), (-1.0, 0.0))
        self.assertEqual(t.normalize(-1, 9), (9, 1))

    def test_bounded_clamps_and_reports_edge(self):
        t = Topology(10, 8, "bounded")
        self.assertEqual(t.step(9, 0, 1, -1), (9, 0, True))
        self.assertEqual(t.step(3, 3, 1, 0), (4, 3, False))
        self.assertAlmostEqual(t.distance((0, 0), (9, 0)), 9.0)
        self.assertEqual(t.normalize(-4, 99), (0, 7))

    def test_reflective_bounces(self):
        t = Topology(10, 8, "reflective")
        self.assertEqual(t.step(0, 4, -1, 0), (1, 4, True))
        self.assertEqual(t.step(9, 7, 1, 1), (8, 6, True))

    def test_aliases_and_default(self):
        self.assertEqual(normalize_topology("wrap"), "torus")
        self.assertEqual(normalize_topology("clamp"), "bounded")
        self.assertEqual(normalize_topology("nonsense"), "torus")
        self.assertEqual(DEFAULT_CONFIG["world_topology"], "torus")
        self.assertEqual(load_config("config.json")["world_topology"], "torus")

    def test_cells_within_distinct_and_bounded_skips_outside(self):
        torus = Topology(5, 5, "torus")
        cells = [c for c, _d in torus.cells_within(0, 0, 4)]
        self.assertEqual(len(cells), len(set(cells)))
        self.assertTrue(all(0 <= x < 5 and 0 <= y < 5 for x, y in cells))
        bounded = Topology(20, 20, "bounded")
        cells = [c for c, _d in bounded.cells_within(0, 0, 2)]
        self.assertTrue(all(x >= 0 and y >= 0 for x, y in cells))
        self.assertIn((2, 0), cells)

    def test_edge_distance(self):
        t = Topology(10, 10, "torus")
        self.assertEqual(t.edge_distance(0, 5), 0)
        self.assertEqual(t.edge_distance(5, 5), 4)


class WrapAwareWorldTests(unittest.TestCase):
    def setUp(self):
        self.eng = make(seed=21, rich_world=False, open_overrides={}, world_width=30, world_height=20,
                        resource_ecology=False, open_initial_organisms=4)
        self.env = self.eng.env
        self.env.resources.clear()
        self.env.resource_kinds.clear()
        self.a, self.b = self.eng.organisms[0], self.eng.organisms[1]
        for org in self.eng.organisms[2:]:
            org.alive = False
        self.eng.organisms = [self.a, self.b]

    def test_movement_crosses_edges(self):
        W, H = self.env.width, self.env.height
        self.a.x, self.a.y = W - 1, H - 1
        self.a.apply_action(Action((1, 1)), self.env)
        self.assertEqual((self.a.x, self.a.y), (0, 0))
        self.a.apply_action(Action((-1, -1)), self.env)
        self.assertEqual((self.a.x, self.a.y), (W - 1, H - 1))
        self.assertEqual(self.env.move_stats["edge_hit"], 0)

    def test_bounded_mode_still_clamps(self):
        eng = make(seed=22, rich_world=False, open_overrides={}, world_topology="bounded")
        org = eng.organisms[0]
        org.x, org.y = 0, 0
        org.apply_action(Action((-1, -1)), eng.env)
        self.assertEqual((org.x, org.y), (0, 0))
        self.assertGreaterEqual(eng.env.move_stats["edge_hit"], 1)

    def test_resource_sensed_across_edge(self):
        W = self.env.width
        self.a.x, self.a.y = 0, 5
        self.b.x, self.b.y = 15, 15
        self.env.add_resource((W - 1, 5), 20, kind="food")
        self.eng._publish_social_state()
        s = self.a._sense(self.env)
        self.assertAlmostEqual(s["nearest_resource_dist"], 1.0)
        self.assertEqual(s["nearest_dx"], -1.0)
        self.assertEqual(s["nearby_resources"], 1.0)

    def test_neighbour_signal_and_trace_sensed_across_edge(self):
        W, H = self.env.width, self.env.height
        self.a.x, self.a.y = 0, 0
        self.b.x, self.b.y = W - 2, H - 1
        self.eng._publish_social_state()
        s = self.a._sense(self.env)
        self.assertEqual(s["nearby_organisms"], 1.0)
        self.assertAlmostEqual(s["nearest_organism_dist"], math.hypot(2, 1))
        self.assertEqual((s["nearest_organism_dx"], s["nearest_organism_dy"]), (-1.0, -1.0))
        self.env.signals.emit(W - 1, 0, 0.8, tick=self.eng.tick_count, source_id=self.b.id)
        self.env.traces.deposit(0, H - 1, 0.7, tick=self.eng.tick_count, source_id=self.b.id)
        s = self.a._sense(self.env)
        self.assertGreater(s["signal_strength"], 0)
        self.assertEqual(s["signal_dx"], -1.0)
        self.assertGreater(s["mark_strength"], 0)
        self.assertEqual(s["mark_dy"], -1.0)

    def test_fields_without_topology_keep_legacy_plane(self):
        field = SignalField(sense_radius=5)
        field.emit(29, 0, 0.8, tick=0)
        self.assertEqual(field.sense_at(0, 0)["signal_strength"], 0.0)
        field.topology = Topology(30, 20, "torus")
        self.assertGreater(field.sense_at(0, 0)["signal_strength"], 0.0)
        traces = TraceField(sense_radius=5)
        traces.deposit(29, 0, 0.8, tick=0)
        self.assertEqual(traces.sense_at(0, 0)["mark_strength"], 0.0)
        traces.topology = Topology(30, 20, "torus")
        self.assertGreater(traces.sense_at(0, 0)["mark_strength"], 0.0)

    def test_push_share_teach_find_neighbour_across_edge(self):
        W = self.env.width
        self.a.x, self.a.y = 0, 4
        self.b.x, self.b.y = W - 1, 4
        self.a.energy = self.b.energy = 100
        self.eng._publish_social_state()
        found = self.a._find_adjacent_neighbor(self.env)
        self.assertIsNotNone(found)
        self.assertEqual(found[2], self.b.id)
        self.a.apply_action(Action((0, 0), channel_values={"push": 0.9}), self.env)
        self.assertEqual((self.b.x, self.b.y), (W - 2, 4))  # pushed away across the seam

    def test_human_pulse_and_spawn_positions_wrap(self):
        W, H = self.env.width, self.env.height
        pulse = self.eng.inject_human_stimulus(0.5, x=W + 2, y=-1)
        self.assertEqual((pulse["x"], pulse["y"]), (2, H - 1))
        org = self.eng.spawn_organism(-1, H)
        self.assertEqual((org.x, org.y), (W - 1, 0))

    def test_child_placed_across_edge_is_wrapped(self):
        self.a.x, self.a.y = 0, 0
        self.a.energy = 400
        rng = random.Random(1)
        child = EvolutionSystem.reproduce(self.a, mutation_rate=0.0, limits=self.eng.limits, rng=rng,
                                          threshold=150, tick=1)
        child.x, child.y = -1, -1
        child.x, child.y = self.env.normalize_pos((child.x, child.y))
        self.assertEqual((child.x, child.y), (self.env.width - 1, self.env.height - 1))


class EcologyTests(unittest.TestCase):
    def _env(self, **params):
        env = Environment(width=60, height=60, rng=random.Random(5), rich_world=True, topology="torus")
        env.resources.clear()
        env.resource_kinds.clear()
        eco = ResourceEcology(params)
        env.ecology = eco
        eco.generate(env)
        return env, eco

    def test_regrowth_is_local_and_capped(self):
        env, eco = self._env(ecology_background_spawn=0, ecology_season_amplitude=0.0, ecology_drift_interval=0,
                             ecology_decay_interval=0)
        for tick in range(1, 2001):
            eco.tick(env, tick)
        self.assertTrue(env.resources)
        for pos, amount in env.resources.items():
            self.assertLessEqual(amount, eco.cell_cap + 1e-9)
            near = min(env.topology.distance(pos, (p["x"], p["y"])) for p in eco.patches)
            self.assertLessEqual(near, max(p["radius"] for p in eco.patches) + 1.0)

    def test_depleted_patch_recovers_slowly(self):
        env, eco = self._env(ecology_background_spawn=0, ecology_season_amplitude=0.0, ecology_drift_interval=0,
                             ecology_patch_count=1)
        for tick in range(1, 501):
            eco.tick(env, tick)
        full = sum(env.resources.values())
        env.resources.clear()
        env.resource_kinds.clear()
        eco.tick(env, 505)
        self.assertLess(sum(env.resources.values()), full * 0.2)
        for tick in range(506, 1006):
            eco.tick(env, tick)
        self.assertGreater(sum(env.resources.values()), 0)

    def test_patches_drift_slowly_and_seasons_vary(self):
        env, eco = self._env(ecology_drift_fraction=1.0, ecology_drift_interval=40, ecology_turn_chance=0.0)
        start = [(p["x"], p["y"]) for p in eco.patches]
        for tick in range(1, 401):
            eco.tick(env, tick)
        for (sx, sy), patch in zip(start, eco.patches):
            moved = env.topology.distance((sx, sy), (patch["x"], patch["y"]))
            self.assertGreater(moved, 0)
            self.assertLessEqual(moved, 10 * math.sqrt(2) + 1e-6)  # one cell per 40 ticks
        patch = eco.patches[0]
        factors = [eco.season_factor(patch, t) for t in range(0, eco.season_length, 100)]
        self.assertGreater(max(factors) - min(factors), 0.5)

    def test_food_spoils_slowly(self):
        env, eco = self._env(ecology_patch_count=0, ecology_background_spawn=0)
        env.add_resource((3, 3), 5, kind="food")
        for tick in range(1, 81):
            eco.tick(env, tick)
        self.assertEqual(env.resources.get((3, 3)), 1)
        for tick in range(81, 101):
            eco.tick(env, tick)
        self.assertNotIn((3, 3), env.resources)

    def test_round_trip(self):
        env, eco = self._env()
        data = eco.to_dict()
        again = ResourceEcology.from_dict(data)
        self.assertEqual(again.patches, eco.patches)
        self.assertEqual(again.params(), eco.params())

    def test_engine_uses_ecology_in_open_mode_and_old_spawn_in_classic(self):
        open_eng = make(seed=31)
        self.assertIsNotNone(open_eng.env.ecology)
        classic = make(seed=31, mode="classic")
        self.assertIsNone(classic.env.ecology)
        off = make(seed=31, resource_ecology=False)
        self.assertIsNone(off.env.ecology)


class OpenDefaultsAndIntegrityTests(unittest.TestCase):
    def test_open_world_defaults(self):
        eng = make(seed=41)
        self.assertEqual((eng.env.width, eng.env.height), (100, 100))
        self.assertEqual(eng.env.topology_mode, "torus")
        self.assertEqual(len(eng.organisms), 40)
        self.assertEqual(eng.max_organisms, 500)
        self.assertGreaterEqual(len(eng.env.resources), 150)
        self.assertEqual(eng.species_floor, 0)
        self.assertEqual(len({o.species_signature for o in eng.organisms}), 1)
        classic = make(seed=41, mode="classic")
        self.assertEqual((classic.env.width, classic.env.height), (50, 50))

    def test_explicit_overrides_beat_open_defaults(self):
        eng = make(seed=42, world_width=40)
        self.assertEqual(eng.env.width, 40)

    def test_open_step_never_uses_diversity_or_acceptance_paths(self):
        eng = make(seed=43)
        import cognition.hybrid as hybrid

        def boom(*_a, **_k):
            raise AssertionError("selection-like path used in open mode")

        originals = (hybrid.evaluate_recombination, eng.restore_species)
        hybrid.evaluate_recombination = boom
        eng.restore_species = boom
        eng.species_floor = 50  # even a stray floor must not act in open mode
        try:
            for org in eng.organisms:
                org.energy = 400  # everyone fertile
            for _ in range(30):
                eng.step()
            eng._maintain_diversity()
            eng._multi_parent_reproduction(150, 0.3)
        finally:
            hybrid.evaluate_recombination, eng.restore_species = originals

    def test_parent_energy_topup_is_off(self):
        self.assertFalse(DEFAULT_CONFIG["open_parent_energy_topup"])
        eng = make(seed=44)
        parent, child = eng.organisms[0], eng.organisms[1]
        parent.energy = 5
        eng._open_natal_transfer(parent, child)
        self.assertEqual(parent.energy, 5)

    def test_selection_code_never_reads_observation(self):
        sources = [
            inspect.getsource(open_evolution.OpenEvolutionMixin._open_after_step),
            inspect.getsource(open_evolution.OpenEvolutionMixin.open_reseed),
            inspect.getsource(open_evolution.OpenEvolutionMixin._open_may_reproduce),
            inspect.getsource(open_evolution.OpenEvolutionMixin._open_brain_tax),
            inspect.getsource(EvolutionSystem.reproduce),
            inspect.getsource(EvolutionSystem.can_reproduce),
        ]
        for raw in sources:
            text = "\n".join(line.split("#", 1)[0] for line in raw.splitlines())  # code, not comments
            for word in ("observation", "edge_time", "shannon", "stm_reads", "base_err", "signal_response"):
                self.assertNotIn(word, text)

    def test_observation_does_not_change_the_run(self):
        a = make(seed=45, open_overrides={}, world_topology="torus", resource_ecology=True, world_width=40,
                 world_height=40, open_initial_organisms=12)
        b = make(seed=45, open_overrides={}, world_topology="torus", resource_ecology=True, world_width=40,
                 world_height=40, open_initial_organisms=12)
        b.observation = None  # recorder removed entirely
        for _ in range(150):
            a.step()
            b.step()
        # (organism ids are uuids, so compare the physical state only)
        self.assertEqual([(o.x, o.y, round(o.energy, 6), o.age) for o in a.organisms],
                         [(o.x, o.y, round(o.energy, 6), o.age) for o in b.organisms])
        self.assertEqual(sorted(a.env.resources.items()), sorted(b.env.resources.items()))


class ObservationMetricTests(unittest.TestCase):
    def test_shannon(self):
        self.assertEqual(shannon([])["eH"], 0.0)
        one = shannon(["a"] * 5)
        self.assertAlmostEqual(one["H"], 0.0)
        self.assertAlmostEqual(one["eH"], 1.0)
        four = shannon(["a", "b", "c", "d"])
        self.assertAlmostEqual(four["eH"], 4.0)

    def test_recorder_summary_after_run(self):
        eng = make(seed=51, open_overrides={}, world_width=40, world_height=40, resource_ecology=True,
                   open_initial_organisms=15)
        eng.inject_human_stimulus(0.9, broadcast=True, duration=50)
        for _ in range(120):
            eng.step()
        obs = eng.open_observation_stats()
        for key in ("edge_time_pct", "edge_baseline_pct", "band_baseline_pct", "species_H", "species_eH",
                    "stm_reads", "stm_writes", "pred_err_mean", "baseline_err_mean", "pred_vs_baseline",
                    "signal_response_r", "change_rate_with_human", "move_stats", "topology"):
            self.assertIn(key, obs)
        self.assertEqual(obs["topology"], "torus")
        self.assertGreater(obs["organism_ticks"], 0)
        self.assertAlmostEqual(obs["edge_baseline_pct"], 100.0 * (1600 - 38 * 38) / 1600, places=2)
        self.assertGreater(obs["pred_samples"], 0)
        self.assertGreaterEqual(obs["human_samples"], 1)

    def test_stm_reads_and_writes_are_counted(self):
        rng = random.Random(2)
        net = OpenNetArchitecture.founder(rng)
        net.stm_size = 1
        net.stm_slots = {"s0": {"bias": 0.9, "decay": 0.2}}
        net.stm_values = {"s0": 0.0}
        net.conns[("s0", "o:move_x")] = 1.5
        net.observe({"energy_ratio": 1.0})
        net.decide()
        self.assertGreaterEqual(net.stm_writes_tick, 1)
        net.observe({"energy_ratio": 1.0})
        net.decide()
        self.assertGreaterEqual(net.stm_reads_tick, 1)

    def test_prediction_baseline(self):
        net = OpenNetArchitecture.founder(random.Random(3))
        net.observe({"energy_ratio": 1.0, "resource_here": 0.0})
        net.decide()
        net.observe({"energy_ratio": 0.9, "resource_here": 1.0})
        stats = net.prediction_stats()
        self.assertTrue(stats["pred_ready"])
        self.assertAlmostEqual(stats["base_err_mean"], 0.5 * (0.1 + 1.0))

    def test_recorder_round_trip_and_edge_counts(self):
        eng = make(seed=52, open_overrides={}, world_width=20, world_height=20, resource_ecology=False,
                   open_initial_organisms=4)
        rec = ObservationRecorder(band=1)
        for org, pos in zip(eng.organisms, [(0, 5), (5, 5), (19, 19), (1, 10)]):
            org.x, org.y = pos
        rec.observe(eng)
        s = rec.summary(eng)
        self.assertAlmostEqual(s["edge_time_pct"], 50.0)
        self.assertAlmostEqual(s["edge_band_pct"], 75.0)
        again = ObservationRecorder()
        again.load(rec.to_dict())
        self.assertEqual(again.summary(eng)["edge_time_pct"], 50.0)


class PersistenceAndGuiTests(unittest.TestCase):
    def test_engine_save_load_keeps_topology_ecology_observation(self):
        eng = make(seed=61, open_overrides={}, world_width=30, world_height=30, resource_ecology=True,
                   open_initial_organisms=6)
        for _ in range(20):
            eng.step()
        data = eng.to_dict()
        other = make(seed=62, open_overrides={}, world_topology="bounded", resource_ecology=False)
        other.from_dict(data)
        self.assertEqual(other.env.topology_mode, "torus")
        self.assertIsNotNone(other.env.ecology)
        self.assertEqual(other.env.ecology.patches, eng.env.ecology.patches)
        self.assertEqual(other.observation.totals["organism_ticks"], eng.observation.totals["organism_ticks"])

    def test_wrapped_ring_centres(self):
        from god_mode.interface import wrapped_ring_centers
        self.assertEqual(wrapped_ring_centers(50, 50, 5, 100, 100, True), [(50, 50)])
        corner = wrapped_ring_centers(1, 1, 5, 100, 100, True)
        self.assertEqual(set(corner), {(1, 1), (101, 1), (1, 101), (101, 101)})
        self.assertEqual(wrapped_ring_centers(1, 1, 5, 100, 100, False), [(1, 1)])


if __name__ == "__main__":
    unittest.main()
