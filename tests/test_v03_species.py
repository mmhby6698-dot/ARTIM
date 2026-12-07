import unittest

from cognition.declarative import ReflexArchitecture
from cognition.graph import GraphArchitecture
from cognition.species import SpeciesRegistry, species_signature
from entity.organism import Organism


class SpeciesSignatureTests(unittest.TestCase):
    def test_clone_keeps_the_species(self):
        architecture = GraphArchitecture.starter()
        self.assertEqual(species_signature(architecture), species_signature(architecture.clone()))

    def test_structural_change_creates_a_new_species(self):
        architecture = GraphArchitecture.starter()
        before = species_signature(architecture)
        architecture.add_processor("extra", "negate")
        self.assertNotEqual(before, species_signature(architecture))

    def test_different_types_differ(self):
        self.assertNotEqual(
            species_signature(GraphArchitecture.starter()),
            species_signature(ReflexArchitecture.starter()),
        )


class SpeciesRegistryTests(unittest.TestCase):
    def _organism(self, architecture):
        organism = Organism(architecture=architecture)
        organism.alive = True
        return organism

    def test_refresh_counts_population(self):
        registry = SpeciesRegistry()
        graph = GraphArchitecture.starter()
        organisms = [self._organism(graph.clone()) for _ in range(3)]
        registry.refresh(organisms, tick=4)
        self.assertEqual(len(registry.alive()), 1)
        record = registry.alive()[0]
        self.assertEqual(record["population"], 3)
        self.assertEqual(record["peak"], 3)

    def test_extinction_is_detected_once(self):
        registry = SpeciesRegistry()
        organisms = [self._organism(GraphArchitecture.starter())]
        registry.refresh(organisms, tick=1)
        organisms[0].alive = False
        newly = registry.refresh(organisms, tick=2)
        self.assertEqual(len(newly), 1)
        self.assertTrue(registry.get(newly[0])["extinct"])
        self.assertEqual(registry.refresh(organisms, tick=3), [])
        self.assertTrue(registry.extinct())

    def test_diversity_index(self):
        registry = SpeciesRegistry()
        one = [self._organism(GraphArchitecture.starter()) for _ in range(2)]
        registry.refresh(one, tick=1)
        self.assertEqual(registry.diversity(), 0.0)

        two = one + [self._organism(ReflexArchitecture.starter())]
        registry.refresh(two, tick=2)
        self.assertGreater(registry.diversity(), 0.0)
        self.assertLessEqual(registry.diversity(), 1.0)

    def test_extinct_species_can_be_restored_from_sample(self):
        registry = SpeciesRegistry()
        organism = self._organism(GraphArchitecture.starter())
        registry.refresh([organism], tick=1)
        signature = species_signature(organism.cognition)
        organism.alive = False
        registry.refresh([], tick=2)
        restored = registry.sample(signature)
        self.assertEqual(restored.arch_type, "graph")
        self.assertEqual(restored.component_count(), 6)

    def test_roundtrip(self):
        registry = SpeciesRegistry()
        registry.refresh([self._organism(GraphArchitecture.starter())], tick=1)
        restored = SpeciesRegistry.from_dict(registry.to_dict())
        self.assertEqual(len(restored.species), len(registry.species))
        self.assertEqual(len(restored.alive()), 1)


if __name__ == "__main__":
    unittest.main()
