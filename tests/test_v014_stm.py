"""v0.14: evolvable short-term / working memory in open_net (no fitness)."""

import ast
import inspect
import random
import tempfile
import unittest

from cognition import open_net
from cognition.open_net import MAX_STM_SLOTS, MUTATION_OPERATORS, OpenNetArchitecture
from core.engine import SimulationEngine
from storage.archive import ArchiveStore


def make_open(seed=4, **overrides):
    cfg = {
        "evolution_mode": "open",
        "archive_enabled": False,
        "champions_dir": tempfile.mkdtemp(prefix="stm_"),
        "rich_world": False,
    }
    cfg.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=cfg,
    )


class STMUnitTests(unittest.TestCase):
    def test_founder_starts_without_stm(self):
        net = OpenNetArchitecture.founder(random.Random(1))
        self.assertEqual(net.stm_size, 0)
        self.assertEqual(net.stm_stats()["stm_size"], 0)

    def test_grow_and_shrink_mutations(self):
        rng = random.Random(2)
        net = OpenNetArchitecture.founder(rng)
        grew = False
        for _ in range(200):
            report = net.mutate(0.6, rng)
            for event in report["events"]:
                if event.get("op") == "grow_stm":
                    grew = True
            if net.stm_size >= 2:
                break
        self.assertTrue(grew)
        self.assertGreaterEqual(net.stm_size, 1)
        self.assertLessEqual(net.stm_size, MAX_STM_SLOTS)
        before = net.stm_size
        # force shrink when possible
        if before > 0:
            event = net._apply("shrink_stm", rng)
            self.assertIsNotNone(event)
            self.assertEqual(net.stm_size, before - 1)

    def test_stm_persists_and_changes_across_ticks(self):
        net = OpenNetArchitecture.founder(random.Random(3))
        net.stm_size = 1
        net.stm_slots = {"s0": {"decay": 0.4, "bias": 0.0}}
        net.stm_values = {"s0": 0.0}
        net.conns[("i:bias", "s0")] = 3.0
        net.observe({})
        net.decide()
        first = net.stm_values["s0"]
        self.assertNotEqual(first, 0.0)
        net.observe({})
        net.decide()
        second = net.stm_values["s0"]
        self.assertNotEqual(first, second)
        self.assertGreater(net._stm_write_activity, 0.0)

    def test_decay_mutation(self):
        rng = random.Random(5)
        net = OpenNetArchitecture.founder(rng)
        net._apply("grow_stm", rng)
        before = net.stm_slots["s0"]["decay"]
        changed = False
        for _ in range(30):
            event = net._apply("perturb_stm_decay", rng)
            if event and abs(event["decay"] - before) > 1e-9:
                changed = True
                break
        self.assertTrue(changed)

    def test_save_load_keeps_stm_state(self):
        net = OpenNetArchitecture.founder(random.Random(6))
        net._apply("grow_stm", random.Random(7))
        net.stm_values["s0"] = 0.42
        clone = OpenNetArchitecture.from_dict(net.to_dict())
        self.assertEqual(clone.stm_size, net.stm_size)
        self.assertAlmostEqual(clone.stm_values["s0"], 0.42)
        self.assertEqual(clone.to_dict()["stm_slots"], net.to_dict()["stm_slots"])

    def test_no_fitness_coupling(self):
        names = set()
        tree = ast.parse(inspect.getsource(open_net))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id.lower())
            elif isinstance(node, ast.FunctionDef):
                names.add(node.name.lower())
        blob = " ".join(sorted(names))
        for word in ("fitness", "reward", "score", "novelty", "tournament", "selection"):
            self.assertNotIn(word, blob)
        self.assertIn("grow_stm", MUTATION_OPERATORS)

    def test_brain_tax_includes_stm(self):
        engine = make_open()
        organism = engine.organisms[0]
        cognition = organism.cognition
        cognition._apply("grow_stm", random.Random(9))
        cognition._apply("grow_stm", random.Random(10))
        engine.open_brain_cost = 1.0
        before = organism.energy
        engine._open_brain_tax(organism)
        # tax uses 0.5 * stm_count among other terms
        self.assertLess(organism.energy, before)

    def test_open_memory_stats_observation_only(self):
        engine = make_open(seed=11)
        for organism in engine.organisms:
            organism.cognition._apply("grow_stm", random.Random(organism.id.__hash__() & 0xFFFF))
        stats = engine.open_memory_stats()
        self.assertGreaterEqual(stats["mean_stm_size"], 1.0)
        self.assertGreaterEqual(stats["with_stm"], 1)
        from core import open_evolution
        rebirth = inspect.getsource(open_evolution.OpenEvolutionMixin._open_after_step)
        self.assertNotIn("open_memory_stats", rebirth)
        self.assertNotIn("stm_activity", rebirth)
        self.assertNotIn("stm_size", rebirth)


if __name__ == "__main__":
    unittest.main()
