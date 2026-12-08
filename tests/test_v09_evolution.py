"""v0.9 evolution mechanisms: self-adaptive mutation, fitness, hall of fame,
tournament selection, elite restoration, founder diversity, determinism."""

import random
import tempfile
import unittest

from cognition.registry import create_architecture
from core.engine import SimulationEngine
from entity.evolution import EvolutionSystem
from entity.organism import Organism
from entity.selection import HallOfFame, adapt_mutation_rate, fitness_of, tournament
from storage.archive import ArchiveStore


def make_engine(seed=1, **overrides):
    # The opt-in mechanisms are switched on here so they are exercised.
    # v0.10 rebirth is pinned off here: this test checks the species-floor order.
    config = {
        "archive_enabled": False,
        "mutation_self_adaptive": True,
        "hall_of_fame_enabled": True,
        "rebirth_on_extinction": False,
        "champions_dir": tempfile.mkdtemp(prefix="champ_"),
    }
    config.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=config,
    )


def organism(arch_type="graph", gained=0.0, offspring=0, rate=None):
    body = Organism(architecture=create_architecture(arch_type))
    body.energy_gained = gained
    body.offspring = offspring
    body.mutation_rate = rate
    return body


class MutationRateTests(unittest.TestCase):
    def test_rate_stays_within_bounds(self):
        rng = random.Random(3)
        rate = 0.2
        for _ in range(2000):
            rate = adapt_mutation_rate(rate, rng, tau=1.5, low=0.05, high=0.6)
            self.assertGreaterEqual(rate, 0.05)
            self.assertLessEqual(rate, 0.6)

    def test_tau_zero_keeps_the_rate(self):
        self.assertEqual(adapt_mutation_rate(0.3, random.Random(1), tau=0.0), 0.3)

    def test_same_seed_same_rate(self):
        self.assertEqual(
            adapt_mutation_rate(0.2, random.Random(9)), adapt_mutation_rate(0.2, random.Random(9))
        )

    def test_child_inherits_and_varies_the_parent_rate(self):
        parent = organism(rate=0.3)
        parent.energy = 200
        adaptation = {"tau": 0.2, "low": 0.02, "high": 0.8}
        child = EvolutionSystem.reproduce(parent, threshold=150, rng=random.Random(4), adaptation=adaptation)
        self.assertIsNotNone(child.mutation_rate)
        self.assertNotEqual(child.mutation_rate, 0.3)
        self.assertTrue(0.02 <= child.mutation_rate <= 0.8)
        self.assertEqual(parent.offspring, 1)

    def test_without_adaptation_the_child_has_no_rate(self):
        parent = organism()
        parent.energy = 200
        child = EvolutionSystem.reproduce(parent, threshold=150, rng=random.Random(4))
        self.assertIsNone(child.mutation_rate)

    def test_engine_seeds_founders_with_the_law_rate(self):
        engine = make_engine(mutation_self_adaptive=True)
        self.assertTrue(all(o.mutation_rate == 0.2 for o in engine.organisms))
        engine = make_engine(mutation_self_adaptive=False)
        self.assertTrue(all(o.mutation_rate is None for o in engine.organisms))


class FitnessAndHallOfFameTests(unittest.TestCase):
    def test_fitness_counts_food_and_offspring(self):
        self.assertEqual(fitness_of(organism(gained=45.0, offspring=2), offspring_bonus=50.0), 145.0)

    def test_food_is_recorded_as_energy_gained(self):
        engine = make_engine(species_floor=0)
        body = engine.organisms[0]
        engine.env.resources.clear()
        engine.env.add_resource((body.x, body.y), 10)
        before = body.energy_gained
        body.apply_action(type("A", (), {"rest": True, "move": (0, 0)})(), engine.env)
        self.assertEqual(body.energy_gained - before, 10 * body.energy_per_resource)

    def test_one_entry_per_species_keeps_the_best(self):
        hof = HallOfFame(limit=5)
        weak, strong = organism(gained=10), organism(gained=90)
        self.assertEqual(weak.species_signature, strong.species_signature)
        hof.consider(weak, 10)
        hof.consider(strong, 90)
        hof.consider(weak, 10)
        self.assertEqual(len(hof), 1)
        self.assertEqual(hof.best()["fitness"], 90)

    def test_bounded_and_evicts_the_weakest_species(self):
        hof = HallOfFame(limit=2)
        bodies = [organism("graph"), organism("reflex"), organism("rule_table")]
        hof.consider(bodies[0], 5)
        hof.consider(bodies[1], 50)
        self.assertFalse(hof.consider(bodies[2], 1))  # weaker than everything: rejected
        self.assertTrue(hof.consider(bodies[2], 30))  # evicts the 5-fitness graph
        self.assertEqual(len(hof), 2)
        self.assertNotIn(bodies[0].species_signature, hof.entries)

    def test_round_trip(self):
        hof = HallOfFame(limit=3)
        hof.consider(organism("reflex"), 12.5)
        again = HallOfFame.from_dict(hof.to_dict())
        self.assertEqual(again.ranked()[0]["fitness"], 12.5)

    def test_tournament_pressure(self):
        items = list(range(100))
        rng = random.Random(5)
        greedy = [tournament(items, rng, 50, key=lambda v: v) for _ in range(50)]
        uniform = [tournament(items, rng, 1, key=lambda v: v) for _ in range(50)]
        self.assertGreater(sum(greedy) / 50.0, sum(uniform) / 50.0 + 20)
        self.assertIsNone(tournament([], rng, 3, key=lambda v: v))


class EliteRestorationTests(unittest.TestCase):
    def setUp(self):
        self.engine = make_engine(seed=2, species_floor=0, multi_parent_chance=0.0)
        self.engine.organisms = []

    def kill_reflex_with_fitness(self, gained):
        reflex = self.engine.spawn_organism(6, 5, arch_type="reflex")
        reflex.energy_gained = gained
        reflex.generation = 7
        self.engine.step()
        reflex.alive = False
        self.engine.step()
        return reflex

    def test_dead_organisms_enter_the_hall_of_fame(self):
        reflex = self.kill_reflex_with_fitness(80.0)
        entry = self.engine.hall_of_fame.get(reflex.species_signature)
        self.assertIsNotNone(entry)
        self.assertEqual(entry["fitness"], 80.0)

    def test_restoration_continues_the_elite_lineage(self):
        self.engine.spawn_organism(5, 5, arch_type="graph")
        reflex = self.kill_reflex_with_fitness(80.0)
        restored = self.engine.restore_species(reflex.species_signature)
        self.assertEqual(restored.arch_type, "reflex")
        self.assertEqual(restored.generation, 8)
        self.assertEqual(restored.parents, [reflex.id])
        self.assertEqual(self.engine.lineage_events[-1]["source"], "hall_of_fame")
        self.assertEqual(self.engine.elite_restorations, 1)

    def test_disabled_hall_of_fame_uses_the_species_sample(self):
        engine = make_engine(seed=2, species_floor=0, hall_of_fame_enabled=False)
        engine.organisms = []
        reflex = engine.spawn_organism(6, 5, arch_type="reflex")
        engine.step()
        reflex.alive = False
        engine.step()
        restored = engine.restore_species(reflex.species_signature)
        self.assertEqual(restored.generation, 1)
        self.assertEqual(engine.lineage_events[-1]["source"], "sample")

    def test_fitter_extinct_species_is_restored_first(self):
        engine = make_engine(seed=4, species_floor=0, selection_tournament_size=50)
        engine.organisms = []
        weak = engine.spawn_organism(1, 1, arch_type="rule_table")
        strong = engine.spawn_organism(9, 9, arch_type="state_machine")
        weak.energy_gained, strong.energy_gained = 1.0, 99.0
        engine.step()
        weak.alive = strong.alive = False
        engine.step()
        engine.species_floor = 1
        engine.step()
        restored = [e for e in engine.lineage_events if e.get("event") == "species_restored"]
        self.assertTrue(restored)
        self.assertEqual(restored[0]["species"], strong.species_signature)

    def test_snapshot_keeps_the_hall_of_fame(self):
        self.kill_reflex_with_fitness(42.0)
        state = self.engine.to_dict()
        other = make_engine(seed=9)
        other.from_dict(state)
        self.assertEqual(other.hall_of_fame.best()["fitness"], 42.0)


class FounderAndDeterminismTests(unittest.TestCase):
    def test_founder_mix_round_robin(self):
        engine = make_engine(initial_arch_mix=["reflex", "graph", "no_such_type"], initial_organisms=4)
        self.assertEqual([o.arch_type for o in engine.organisms], ["reflex", "graph", "reflex", "graph"])

    def test_default_founders_cover_every_builtin_type(self):
        engine = make_engine(initial_organisms=7)
        self.assertEqual(
            sorted(o.arch_type for o in engine.organisms),
            sorted(["graph", "rule_table", "state_machine", "reflex", "composite", "planner", "adaptive"]),
        )

    def test_opt_in_mechanisms_are_off_by_default(self):
        engine = SimulationEngine(seed=1, config_overrides={"archive_enabled": False})
        self.assertFalse(engine.mutation_self_adaptive)
        self.assertFalse(engine.hall_of_fame_enabled)

    def test_empty_mix_keeps_graph_founders(self):
        engine = make_engine(initial_arch_mix=[])
        self.assertTrue(all(o.arch_type == "graph" for o in engine.organisms))

    def test_organism_round_trip_keeps_evolution_state(self):
        body = organism(gained=12.0, offspring=3, rate=0.33)
        again = Organism.from_dict(body.to_dict())
        self.assertEqual((again.energy_gained, again.offspring, again.mutation_rate), (12.0, 3, 0.33))

    def test_all_mechanisms_are_deterministic_with_a_seed(self):
        def fingerprint(seed):
            engine = make_engine(seed=seed)
            for _ in range(120):
                engine.step()
            return (
                len(engine.organisms),
                sorted(o.species_signature for o in engine.organisms),
                sorted(round(o.mutation_rate or 0, 5) for o in engine.organisms),
                [round(e["fitness"], 3) for e in engine.hall_of_fame.ranked()],
                engine.elite_restorations,
            )

        self.assertEqual(fingerprint(3), fingerprint(3))
        self.assertNotEqual(fingerprint(3), fingerprint(4))


class BenchmarkToolTests(unittest.TestCase):
    def test_benchmark_runs_headless_and_reports_metrics(self):
        import importlib.util
        import os

        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "evolution_benchmark.py")
        spec = importlib.util.spec_from_file_location("evolution_benchmark", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.run(seed=1, ticks=15, overrides={})
        for key in ("population", "species_entropy", "arch_entropy", "max_generation", "evolved_gain", "runtime_s"):
            self.assertIn(key, result)
        self.assertEqual(result, dict(result, runtime_s=result["runtime_s"]))
        again = module.run(seed=1, ticks=15, overrides={})
        self.assertEqual(result["evolved_gain"], again["evolved_gain"])
        self.assertEqual(result["population"], again["population"])


if __name__ == "__main__":
    unittest.main()
