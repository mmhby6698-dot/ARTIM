import tempfile
import unittest

from core.engine import SimulationEngine
from storage.archive import ArchiveStore


def make_engine(directory, seed=1):
    # Pinned to the legacy all-graph founders: these tests build their own
    # populations (see tests/test_v02_engine.py for why).
    return SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=directory, enabled=False),
        config_overrides={"initial_arch_mix": []},
    )


class MultiParentReproductionTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.engine = make_engine(self._temp.name, seed=1)
        self.engine.organisms = []
        self.engine.laws.set_law("multi_parent_chance", 1.0)
        self.engine.laws.set_law("reproduction_energy_threshold", 500)
        self.engine.hybrid_evaluation = False

    def tearDown(self):
        self._temp.cleanup()

    def test_two_parents_produce_a_composite_child(self):
        graph = self.engine.spawn_organism(10, 10, arch_type="graph")
        reflex = self.engine.spawn_organism(11, 10, arch_type="reflex")
        graph.energy = 1000
        reflex.energy = 1000

        self.engine.step()

        composites = [organism for organism in self.engine.organisms if organism.arch_type == "composite"]
        self.assertTrue(composites, "expected a composite child from two different architectures")
        child = composites[0]
        self.assertEqual(set(child.parents), {graph.id, reflex.id})
        self.assertEqual(child.generation, 2)
        self.assertEqual(child.arch_origin["origin"], "composite")

        events = [
            event
            for event in self.engine.lineage_events
            if event.get("event") == "birth" and len(event.get("parents") or []) == 2
        ]
        self.assertTrue(events)
        self.assertEqual(events[-1]["child_id"], child.id)

        node = self.engine.genealogy.get(child.id)
        self.assertEqual(set(node["parents"]), {graph.id, reflex.id})

    def test_multi_parent_can_be_disabled(self):
        self.engine.laws.set_law("multi_parent_chance", 0.0)
        parent = self.engine.spawn_organism(10, 10, arch_type="graph")
        parent.energy = 1000
        self.engine.step()
        two_parent_events = [
            event for event in self.engine.lineage_events if len(event.get("parents") or []) == 2
        ]
        self.assertEqual(two_parent_events, [])

    def test_incompatible_pair_is_rejected_not_forced(self):
        from tests.helpers import SilentArchitecture

        graph = self.engine.spawn_organism(10, 10, arch_type="graph")
        silent = self.engine.spawn_organism(11, 10, architecture=SilentArchitecture())
        graph.energy = 1000
        silent.energy = 1000

        self.engine.step()

        rejected = [event for event in self.engine.lineage_events if event.get("event") == "mating_rejected"]
        self.assertTrue(rejected)
        self.assertIn("incompatible", (rejected[-1].get("reason") or "").lower())
        composites = [organism for organism in self.engine.organisms if organism.arch_type == "composite"]
        self.assertEqual(composites, [])

    def test_energy_cost_is_paid_only_on_acceptance(self):
        # The parents must pay for BOTH the asexual clone and the mating; the
        # total is 75 + 40 plus one tick of metabolism. Food is removed so the
        # amount they gain from eating cannot mask the reproduction cost.
        self.engine.env.resources.clear()
        graph = self.engine.spawn_organism(10, 10, arch_type="graph")
        reflex = self.engine.spawn_organism(11, 10, arch_type="reflex")
        graph.energy = 1000
        reflex.energy = 1000
        self.engine.step()
        # each parent paid 75 for asexual reproduction plus 40 for mating
        self.assertLess(graph.energy, 1000 - 100)
        self.assertLess(reflex.energy, 1000 - 100)
        graph = self.engine.spawn_organism(10, 10, arch_type="graph")
        reflex = self.engine.spawn_organism(11, 10, arch_type="reflex")
        graph.energy = 1000
        reflex.energy = 1000
        self.engine.step()
        # each parent paid 75 for asexual reproduction plus 40 for mating
        self.assertLess(graph.energy, 1000 - 100)


class SpeciesEngineTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.engine = make_engine(self._temp.name, seed=2)
        self.engine.organisms = []
        self.engine.laws.set_law("multi_parent_chance", 0.0)
        # The shipped default floor is 10; these tests exercise the floor explicitly.
        self.engine.species_floor = 0

    def tearDown(self):
        self._temp.cleanup()

    def test_species_floor_restores_an_extinct_species(self):
        self.engine.spawn_organism(5, 5, arch_type="graph")
        reflex = self.engine.spawn_organism(6, 5, arch_type="reflex")
        self.engine.step()
        self.assertIn("reflex", self.engine.population_by_arch())

        reflex.alive = False
        self.engine.step()
        self.assertNotIn("reflex", self.engine.population_by_arch())
        self.assertTrue(any(record["arch_type"] == "reflex" for record in self.engine.species.extinct()))

        self.engine.species_floor = 2
        self.engine.step()
        self.assertIn("reflex", self.engine.population_by_arch())
        restored = [event for event in self.engine.lineage_events if event.get("event") == "species_restored"]
        self.assertTrue(restored)

    def test_restoring_a_species_records_its_origin(self):
        reflex = self.engine.spawn_organism(6, 5, arch_type="reflex")
        signature = reflex.species_signature
        self.engine.step()
        reflex.alive = False
        self.engine.step()
        organism = self.engine.restore_species(signature, x=7, y=5)
        self.assertEqual(organism.arch_origin["origin"], "species_restore")
        self.assertEqual(organism.arch_origin.get("species"), signature)
        self.assertEqual(organism.arch_type, "reflex")

    def test_diversity_is_measured(self):
        self.engine.spawn_organism(5, 5, arch_type="graph")
        self.engine.step()
        self.assertEqual(self.engine.diversity_index(), 0.0)
        self.engine.spawn_organism(6, 5, arch_type="reflex")
        self.engine.step()
        self.assertGreater(self.engine.diversity_index(), 0.0)


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._temp.cleanup()

    def test_genealogy_and_species_survive_a_snapshot(self):
        engine = make_engine(self._temp.name, seed=4)
        engine.organisms[0].energy = 1000
        engine.step()
        state = engine.to_dict()

        restored = make_engine(self._temp.name, seed=0)
        restored.from_dict(state)
        self.assertEqual(
            restored.genealogy.stats()["nodes"],
            engine.genealogy.stats()["nodes"],
        )
        self.assertEqual(len(restored.species.species), len(engine.species.species))
        self.assertEqual(restored.tick_count, engine.tick_count)

    def test_v02_state_without_genealogy_still_loads(self):
        engine = make_engine(self._temp.name, seed=4)
        state = engine.to_dict()
        state.pop("genealogy", None)
        state.pop("species", None)

        restored = make_engine(self._temp.name, seed=0)
        restored.from_dict(state)
        self.assertEqual(restored.genealogy.stats()["nodes"], len(restored.organisms))
        self.assertGreaterEqual(len(restored.species.species), 1)
        restored.step()


class ArchiveIntegrationTests(unittest.TestCase):
    def test_death_is_written_to_the_durable_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = ArchiveStore(directory=directory, enabled=True, flush_threshold=1)
            engine = SimulationEngine(seed=3, archive=archive)
            engine.organisms = []
            engine.laws.set_law("multi_parent_chance", 0.0)
            organism = engine.spawn_organism(0, 0, arch_type="graph")
            engine.env.resources.clear()
            organism.energy = 1
            engine.step()

            self.assertFalse(organism.alive)
            records = archive.read("organisms", limit=10)
            self.assertTrue(any(record["id"] == organism.id for record in records))
            self.assertTrue(any(record["cause"] == "starvation" for record in records))


if __name__ == "__main__":
    unittest.main()
