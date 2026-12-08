"""v0.11: open-ended evolution mode (single founder, no goal, longest-lived reseeds)."""

import ast
import csv
import inspect
import random
import tempfile
import unittest

from cognition import open_net
from cognition.open_net import MUTATION_OPERATORS, OpenNetArchitecture, ROOT_SPECIES
from core import open_evolution
from core.config import DEFAULT_CONFIG, load_config
from core.engine import SimulationEngine
from storage.archive import ArchiveStore


def make_open(seed=7, **overrides):
    config = {
        "evolution_mode": "open",
        "archive_enabled": False,
        "champions_dir": tempfile.mkdtemp(prefix="open_champ_"),
        "archive_dir": tempfile.mkdtemp(prefix="open_arch_"),
        # v0.16: these tests exercise the extinction/reseed *mechanism*, so they
        # pin the old small bounded world (the big torus ecology rarely goes extinct).
        # v0.16.1: keep the brain reproduce gate so births stay rare enough that
        # extinctions still land inside the 6000-tick limit; fission is covered
        # by tests/test_v0161_physical_fission.py.
        "open_overrides": {},
        "world_topology": "bounded",
        "resource_ecology": False,
        "open_initial_organisms": 10,
        "open_brain_reproduce": True,
    }
    config.update(overrides)
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=config,
    )


def run_until_eras(engine, eras, limit=6000):
    for _ in range(limit):
        engine.step()
        if len(engine.open_era_stats) >= eras:
            return
    raise AssertionError("did not reach %d eras" % eras)


class OpenNetTests(unittest.TestCase):
    def test_founder_is_minimal_and_random(self):
        a = OpenNetArchitecture.founder(random.Random(1))
        b = OpenNetArchitecture.founder(random.Random(2))
        self.assertEqual(a.hidden_count(), 0)
        self.assertLessEqual(a.connection_count(), 2)
        self.assertNotEqual(a.to_dict()["conns"], b.to_dict()["conns"])

    def test_every_mutation_call_changes_the_genome(self):
        rng = random.Random(3)
        net = OpenNetArchitecture.founder(rng)
        for _ in range(300):
            before = net.to_dict()
            report = net.mutate(0.3, rng)
            self.assertTrue(report["changed"])
            self.assertNotEqual(before, net.to_dict())

    def test_growth_respects_limits_and_round_trips(self):
        rng = random.Random(4)
        net = OpenNetArchitecture.founder(rng)
        seen_ops = set()
        for _ in range(1500):
            for event in net.mutate(0.5, rng)["events"]:
                seen_ops.add(event["op"])
            self.assertLessEqual(net.component_count(), net.limits.max_components)
            self.assertLessEqual(net.connection_count(), net.limits.max_connections)
        self.assertTrue(set(MUTATION_OPERATORS) <= seen_ops | {"speciation"})
        self.assertIn("speciation", seen_ops)
        self.assertEqual(OpenNetArchitecture.from_dict(net.to_dict()).to_dict(), net.to_dict())
        net.observe({"nearest_dx": 1.0, "energy_ratio": 0.5})
        net.decide()

    def test_species_lineage_keeps_the_root(self):
        rng = random.Random(5)
        net = OpenNetArchitecture.founder(rng)
        for _ in range(400):
            net.mutate(0.3, rng)
        self.assertEqual(net.species_lineage[0], ROOT_SPECIES)
        self.assertNotEqual(net.species_tag, ROOT_SPECIES)

    def test_step_budget_is_per_tick(self):
        net = OpenNetArchitecture.founder(random.Random(8))
        for _ in range(1000):  # far more ticks than max_steps / nodes
            net.observe({})
            net.decide()

    def test_zero_rate_means_no_change(self):
        rng = random.Random(6)
        net = OpenNetArchitecture.founder(rng)
        before = net.to_dict()
        self.assertFalse(net.mutate(0.0, rng)["changed"])
        self.assertEqual(before, net.to_dict())


class OpenModeEngineTests(unittest.TestCase):
    def test_one_founding_species_at_start(self):
        engine = make_open()
        self.assertEqual(engine.species_floor, 0)
        self.assertEqual({o.arch_type for o in engine.organisms}, {"open"})
        self.assertEqual({o.species_signature for o in engine.organisms}.__len__(), 1)
        engine.species.refresh(engine.organisms, engine.tick_count)
        self.assertEqual(len(engine.species.alive()), 1)
        structures = {str(o.cognition.to_dict()["anchor"]) for o in engine.organisms}
        self.assertEqual(len(structures), 1)
        for organism in engine.organisms:
            self.assertEqual(organism.parents, [engine.open_root_id])

    def test_every_birth_carries_a_mutation(self):
        engine = make_open(seed=11, rich_world=False, open_brain_cost=0.0, open_reproduce_gate=False,
                         open_world_laws={"resource_spawn_rate": 40})
        births = 0
        for _ in range(1500):
            engine.step()
        for event in engine.lineage_events:
            if event.get("event") == "birth":
                births += 1
                self.assertTrue(event["mutation_changed"])
        self.assertGreater(births, 0)
        for organism in engine.organisms:
            if organism.mutation_log:
                self.assertTrue(organism.mutation_log[-1]["changed"])

    def test_no_objective_is_hard_coded(self):
        names = set()
        for module in (open_evolution, open_net):
            for node in ast.walk(ast.parse(inspect.getsource(module))):
                if isinstance(node, ast.Name):
                    names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    names.add(node.attr)
                elif isinstance(node, (ast.FunctionDef, ast.ImportFrom)):
                    names.add(getattr(node, "name", None) or getattr(node, "module", ""))
                    names.update(alias.name for alias in getattr(node, "names", []))
        lowered = " ".join(sorted(str(name).lower() for name in names))
        for word in ("fitness", "tournament", "novelty", "reward", "halloffame", "score", "selection"):
            self.assertNotIn(word, lowered)
        # lifespan is only read once the whole population is dead
        engine = make_open(seed=12)
        engine.step()
        self.assertEqual(engine.open_era_stats, [])

    def test_longest_lived_seeds_the_next_era(self):
        engine = make_open(seed=13)
        run_until_eras(engine, 1)
        stats = engine.open_era_stats[0]
        best = engine.genealogy.get(stats["reseed_source"])
        self.assertIsNotNone(best)
        self.assertEqual(engine.era, 2)
        new_born = [o for o in engine.organisms if o.arch_origin.get("origin") == "open_reseed"]
        self.assertEqual(len(new_born), engine.open_reseed_count)
        for organism in new_born:
            self.assertEqual(organism.parents, [stats["reseed_source"]])
            self.assertEqual(organism.arch_origin["reseed_lifespan"], stats["max_lifespan"])
        self.assertEqual(len({o.species_signature for o in engine.organisms}) >= 1, True)

    def test_single_root_lineage(self):
        engine = make_open(seed=14, open_world_laws={"resource_spawn_rate": 20})
        run_until_eras(engine, 5)
        for _ in range(100):
            engine.step()
        for organism in engine.organisms:
            self.assertEqual(engine.open_lineage_root(organism.id), engine.open_root_id)
        for record in engine.dead_organisms[-50:]:
            self.assertEqual(engine.open_lineage_root(record["id"]), engine.open_root_id)
        summary = engine.open_species_tree_summary()
        self.assertEqual(summary["roots"], [ROOT_SPECIES])
        for organism in engine.organisms:
            self.assertEqual(organism.cognition.species_lineage[0], ROOT_SPECIES)

    def test_no_outside_species_is_ever_injected(self):
        engine = make_open(seed=15)
        run_until_eras(engine, 4)
        origins = {node.get("method") for node in engine.genealogy.nodes.values()}
        self.assertTrue(origins <= {"open_founder", "open_founder_copy", "open_reseed", "mutation", "fission"}, origins)

    def test_era_stats_and_csv(self):
        engine = make_open(seed=16)
        run_until_eras(engine, 3)
        row = engine.open_era_stats[0]
        for key in open_evolution.ERA_FIELDS:
            self.assertIn(key, row)
        self.assertGreaterEqual(row["max_lifespan"], row["mean_lifespan"])
        self.assertEqual(row["duration"], row["end_tick"] - row["start_tick"])
        self.assertEqual(row["seed"], 16)
        path = engine.export_open_era_csv()
        self.assertTrue(path.startswith(engine.config["archive_dir"]))
        with open(path, encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreaterEqual(len(rows), 3)
        self.assertEqual(rows[0]["seed"], "16")

    def test_determinism_with_explicit_seed(self):
        a, b = make_open(seed=21), make_open(seed=21)
        run_until_eras(a, 3)
        run_until_eras(b, 3)
        strip = lambda rows: [{k: v for k, v in r.items() if k != "reseed_source"} for r in rows]  # noqa: E731
        self.assertEqual(strip(a.open_era_stats), strip(b.open_era_stats))

    def test_fresh_random_seed_by_default_and_fixed_seed_option(self):
        seeds = {make_open(seed=None).seed for _ in range(4)}
        self.assertGreater(len(seeds), 1)
        self.assertEqual(make_open(seed=None, open_seed=99).seed, 99)

    def test_save_load_keeps_mode_seed_and_tree(self):
        engine = make_open(seed=17)
        run_until_eras(engine, 2)
        state = engine.to_dict()
        self.assertEqual(state["evolution_mode"], "open")
        self.assertEqual(state["seed"], 17)
        other = SimulationEngine(seed=1, archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
                                 config_overrides={"archive_enabled": False, "species_floor": 0})
        other.from_dict(state)
        self.assertTrue(other.open_mode)
        self.assertEqual(other.seed, 17)
        self.assertEqual(other.open_species_tree, engine.open_species_tree)
        self.assertEqual(len(other.open_era_stats), 2)
        other.step()

    def test_no_brain_errors_in_a_long_run(self):
        engine = make_open(seed=22)
        for _ in range(800):
            engine.step()
        self.assertEqual(engine.error_log, [])

    def test_extinction_autosaves_the_longest_lived(self):
        engine = make_open(seed=18)
        run_until_eras(engine, 1)
        saved = engine.saved_champions()
        self.assertTrue(saved)
        self.assertEqual(engine.best_ever["lifespan"], engine.open_best_ever["lifespan"])

    def test_controls(self):
        frozen = make_open(seed=19, open_mutation_enabled=False)
        ancestor = frozen.open_ancestor["conns"]
        run_until_eras(frozen, 2)
        for organism in frozen.organisms:
            self.assertEqual([c[:2] for c in organism.cognition.to_dict()["conns"]], [c[:2] for c in ancestor])
        randomised = make_open(seed=19, open_reseed_strategy="random")
        run_until_eras(randomised, 2)
        self.assertEqual(randomised.open_era_stats[0]["reseed_strategy"], "random")


class OpenModeConfigTests(unittest.TestCase):
    def test_config_defaults(self):
        self.assertEqual(DEFAULT_CONFIG["evolution_mode"], "classic")
        self.assertIsNone(DEFAULT_CONFIG["open_seed"])
        self.assertEqual(load_config("config.json")["evolution_mode"], "classic")
        for key in ("open_reseed_count", "open_mutation_rate", "open_brain_cost", "open_world_laws"):
            self.assertIn(key, load_config("config.json"))
        self.assertEqual(DEFAULT_CONFIG["open_brain_cost"], 0.0)

    def test_classic_mode_is_unchanged(self):
        engine = SimulationEngine(seed=3, archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
                                  config_overrides={"archive_enabled": False})
        self.assertFalse(engine.open_mode)
        self.assertGreater(len({o.arch_type for o in engine.organisms}), 1)
        self.assertEqual(engine.seed, 3)

    def test_multiverse_open_world_gets_fresh_seed(self):
        from multiverse.manager import MultiverseManager

        manager = MultiverseManager(directory=tempfile.mkdtemp(prefix="mv_"))
        a = manager.create_world(config_overrides={"evolution_mode": "open"})
        b = manager.create_world(config_overrides={"evolution_mode": "open"})
        self.assertTrue(a.engine.open_mode)
        self.assertNotEqual(a.engine.seed, b.engine.seed)


if __name__ == "__main__":
    unittest.main()
