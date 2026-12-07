"""v0.12: communication physics and human I/O (no fitness)."""

import ast
import inspect
import tempfile
import unittest

from cognition import open_net
from cognition.contract import Action
from cognition.open_net import OPEN_INPUTS, OPEN_OUTPUTS, OpenNetArchitecture
from core.engine import SimulationEngine
from storage.archive import ArchiveStore
from world import signals as signals_mod
from world.signals import SignalField


def make_engine(seed=3, **overrides):
    config = {
        "evolution_mode": "open",
        "archive_enabled": False,
        "champions_dir": tempfile.mkdtemp(prefix="comm_champ_"),
        "signal_emit_cost": 1.0,
        "signal_duration": 3,
        "signal_radius": 5,
        "rich_world": False,
    }
    config.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=config,
    )


class SignalFieldTests(unittest.TestCase):
    def test_emit_and_decay(self):
        field = SignalField(sense_radius=5, default_duration=2)
        field.emit(1, 1, 0.5, tick=0, source_id="a")
        self.assertEqual(len(field.pulses), 1)
        field.tick(1)
        self.assertEqual(len(field.pulses), 1)
        field.tick(2)
        self.assertEqual(len(field.pulses), 0)

    def test_sense_nearest_and_broadcast(self):
        field = SignalField(sense_radius=5, default_duration=5)
        field.emit(5, 5, 0.8, tick=0, source_id="a", kind="organism")
        local = field.sense_at(5, 5)
        self.assertGreater(local["signal_strength"], 0)
        self.assertEqual(local["human_broadcast"], 0.0)
        field.broadcast_human(-0.4, tick=0, duration=3)
        heard = field.sense_at(0, 0)
        self.assertEqual(heard["human_broadcast"], -0.4)
        self.assertEqual(heard["human_value"], -0.4)


class NeighborAndEmitTests(unittest.TestCase):
    def test_organism_senses_neighbors(self):
        engine = make_engine()
        a, b = engine.organisms[0], engine.organisms[1]
        a.x, a.y = 10, 10
        b.x, b.y = 11, 10
        engine._publish_social_state()
        sensors = a._sense(engine.env)
        self.assertGreaterEqual(sensors["nearby_organisms"], 1.0)
        self.assertEqual(sensors["nearest_organism_dx"], 1.0)
        self.assertLess(sensors["nearest_organism_dist"], 999)

    def test_emit_places_signal_and_costs_energy(self):
        engine = make_engine(signal_emit_cost=2.0)
        organism = engine.organisms[0]
        engine.env.resources.pop((organism.x, organism.y), None)
        before = organism.energy
        result = organism.apply_action(Action((0, 0), channel_values={"emit": 0.9}), engine.env)
        self.assertEqual(result, "emitted")
        # metabolism still runs on the same tick, then the emit cost
        self.assertAlmostEqual(organism.energy, before - organism.metabolic_cost - 2.0, places=5)
        log = engine.recent_signals()
        self.assertTrue(log)
        self.assertEqual(log[-1]["source_id"], organism.id)
        self.assertEqual(log[-1]["kind"], "organism")
        self.assertGreater(log[-1]["value"], 0)

    def test_emit_below_threshold_is_silent(self):
        engine = make_engine()
        organism = engine.organisms[0]
        organism.apply_action(Action((0, 0), channel_values={"emit": 0.1}), engine.env)
        self.assertEqual(engine.recent_signals(), [])

    def test_human_stimulus_visible_in_sensors(self):
        engine = make_engine()
        organism = engine.organisms[0]
        engine.inject_human_stimulus(0.75, broadcast=True)
        engine._publish_social_state()
        sensors = organism._sense(engine.env)
        self.assertEqual(sensors["human_broadcast"], 0.75)
        self.assertEqual(sensors["human_value"], 0.75)
        engine.inject_human_stimulus(-0.5, x=organism.x, y=organism.y)
        engine._publish_social_state()
        sensors = organism._sense(engine.env)
        self.assertEqual(sensors["signal_value"], -0.5)
        self.assertGreater(sensors["signal_here"], 0)

    def test_open_brain_has_emit_and_social_inputs(self):
        self.assertIn("emit", OPEN_OUTPUTS)
        for name in ("near_count", "sig_value", "human_broadcast"):
            self.assertIn(name, OPEN_INPUTS)
        net = OpenNetArchitecture.founder(__import__("random").Random(1))
        self.assertIn("o:emit", net.output_bias)
        net.observe({"nearby_organisms": 3, "human_broadcast": 0.5, "signal_value": 0.2})
        action = net.decide()
        self.assertIn("emit", action.channel_values)

    def test_no_fitness_coupling_in_communication_code(self):
        names = set()
        for module in (signals_mod, open_net):
            tree = ast.parse(inspect.getsource(module))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    names.add(node.id.lower())
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr.lower())
                elif isinstance(node, ast.FunctionDef):
                    names.add(node.name.lower())
        blob = " ".join(sorted(names))
        for word in ("fitness", "reward", "novelty", "tournament", "halloffame", "selection"):
            self.assertNotIn(word, blob)
        # engine inject helper must not mention fitness either
        source = inspect.getsource(SimulationEngine.inject_human_stimulus)
        self.assertNotIn("fitness", source.lower())
        self.assertNotIn("reward", source.lower())

    def test_classic_mode_still_has_signal_field(self):
        engine = SimulationEngine(
            seed=2,
            archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
            config_overrides={"archive_enabled": False, "species_floor": 0},
        )
        self.assertFalse(engine.open_mode)
        self.assertIsNotNone(engine.env.signals)
        engine.inject_human_stimulus(0.2, broadcast=True)
        engine.step()
        self.assertTrue(engine.recent_signals())

    def test_save_load_keeps_signals(self):
        engine = make_engine(seed=9)
        engine.inject_human_stimulus(0.3, x=1, y=2)
        state = engine.to_dict()
        self.assertIn("signals", state)
        other = make_engine(seed=1)
        other.from_dict(state)
        self.assertEqual(len(other.env.signals.pulses), 1)
        self.assertEqual(other.env.signals.pulses[0]["value"], 0.3)


if __name__ == "__main__":
    unittest.main()
