import os
import tempfile
import unittest

from cognition.graph import GraphArchitecture
from cognition.registry import create_architecture
from cognition.versioning import ArchitectureHistory
from entity.organism import Organism


class VersioningTests(unittest.TestCase):
    def test_record_and_revert(self):
        architecture = GraphArchitecture.starter()
        history = ArchitectureHistory(limit=5)
        history.record(architecture, reason="birth")
        architecture.remove_component("p1")
        history.record(architecture, reason="edit")
        self.assertEqual(len(history), 2)

        restored = history.revert(1)
        self.assertEqual(restored.arch_type, "graph")
        self.assertEqual(restored.component_count(), 6)
        self.assertEqual(len(history.snapshot(2)["nodes"]), 5)

    def test_limit_trims_the_oldest_versions(self):
        architecture = GraphArchitecture.starter()
        history = ArchitectureHistory(limit=2)
        for index in range(4):
            history.record(architecture, reason="edit_%d" % index)
        self.assertEqual(len(history), 2)
        self.assertEqual([entry["reason"] for entry in history.versions()], ["edit_2", "edit_3"])

    def test_missing_version_is_reported(self):
        history = ArchitectureHistory()
        with self.assertRaises(Exception):
            history.revert(99)

    def test_organism_reverts_its_own_architecture(self):
        organism = Organism(architecture=create_architecture("graph"))
        original = organism.cognition.component_count()
        organism.cognition.remove_component("p1")
        organism.arch_history.record(organism.cognition, reason="self_edit")
        organism.revert_architecture(1)
        self.assertEqual(organism.cognition.component_count(), original)
        self.assertIn("revert_to_1", [entry["reason"] for entry in organism.arch_history.versions()])

    def test_history_roundtrip(self):
        architecture = GraphArchitecture.starter()
        history = ArchitectureHistory(limit=4)
        history.record(architecture, reason="birth")
        restored = ArchitectureHistory.from_dict(history.to_dict())
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored.versions()[0]["arch_type"], "graph")
        self.assertEqual(restored.revert(1).component_count(), 6)


if __name__ == "__main__":
    unittest.main()
