"""v0.15: prediction, richer body, society physics, pressure knobs, observation-only metrics."""

import inspect
import random
import tempfile
import unittest

from cognition.contract import Action
from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from world.traces import TraceField


def make_open(seed=9, **overrides):
    cfg = {
        "evolution_mode": "single_learner",
        "archive_enabled": False,
        "champions_dir": tempfile.mkdtemp(prefix="v015_"),
        "rich_world": True,
        "open_natal_stm_frac": 0.5,
    }
    cfg.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=cfg,
    )


class TraceAndBodyTests(unittest.TestCase):
    def test_trace_deposit_sense_decay(self):
        field = TraceField(sense_radius=5, default_duration=10, decay=0.5)
        field.deposit(2, 2, 0.8, tick=1, source_id="a")
        sense = field.sense_at(2, 2)
        self.assertGreater(sense["mark_here"], 0.0)
        field.tick(2)
        self.assertAlmostEqual(field.marks[(2, 2)]["strength"], 0.4, places=3)
        field.tick(20)
        self.assertEqual(len(field.marks), 0)


    def test_carry_survives_save(self):
        eng = make_open(seed=12)
        org = eng.spawn_organism(5, 5)
        org.carrying_amount = 7.0
        org.carrying_kind = "rich"
        data = org.to_dict()
        from entity.organism import Organism
        restored = Organism.from_dict(data)
        self.assertEqual(restored.carrying_amount, 7.0)
        self.assertEqual(restored.carrying_kind, "rich")


class ObservationOnlyTests(unittest.TestCase):


    def test_engine_save_load_traces(self):
        eng = make_open(seed=17)
        eng.env.traces.deposit(3, 3, 0.5, tick=1, source_id="t")
        eng.env.action_counts["mark"] = 4
        state = eng.to_dict()
        self.assertIn("traces", state)
        eng2 = make_open(seed=18)
        eng2.from_dict(state)
        self.assertGreaterEqual(len(eng2.env.traces.marks), 1)
        self.assertEqual(eng2.env.action_counts.get("mark"), 4)


if __name__ == "__main__":
    unittest.main()
