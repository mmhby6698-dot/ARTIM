import unittest

from entity.organism import Organism
from storage.genealogy import Genealogy


def make_organism(identifier, generation=1, parents=None):
    organism = Organism(generation=generation, parents=parents)
    organism.id = identifier
    assert organism.arch_type  # touch property
    return organism


class GenealogyTests(unittest.TestCase):
    def test_birth_and_death_are_recorded(self):
        genealogy = Genealogy()
        organism = make_organism("a", generation=1)
        genealogy.add_birth(organism, tick=3, parents=[], method="created")
        self.assertEqual(genealogy.get("a")["born_tick"], 3)
        self.assertTrue(genealogy.record_death("a", tick=9, cause="starvation"))
        self.assertEqual(genealogy.get("a")["died_tick"], 9)
        self.assertEqual(genealogy.get("a")["cause"], "starvation")

    def test_ancestors_and_descendants(self):
        genealogy = Genealogy()
        for identifier, generation, parents in (
            ("root", 1, []),
            ("child", 2, ["root"]),
            ("grandchild", 3, ["child"]),
        ):
            genealogy.add_birth(make_organism(identifier, generation, parents), tick=1, parents=parents)

        ancestor_ids = [node["id"] for node in genealogy.ancestors("grandchild")]
        self.assertEqual(ancestor_ids, ["grandchild", "child", "root"])
        descendant_ids = [node["id"] for node in genealogy.descendants("root")]
        self.assertEqual(set(descendant_ids), {"child", "grandchild"})

    def test_tree_and_generations(self):
        genealogy = Genealogy()
        genealogy.add_birth(make_organism("root", 1), tick=1, parents=[])
        genealogy.add_birth(make_organism("child", 2, ["root"]), tick=2, parents=["root"])
        tree = genealogy.tree("root")
        self.assertEqual(tree["node"]["id"], "root")
        self.assertEqual(tree["children"][0]["node"]["id"], "child")
        generations = genealogy.by_generation()
        self.assertEqual(set(generations), {1, 2})
        self.assertEqual(genealogy.stats()["max_generation"], 2)

    def test_changes_since_tick(self):
        genealogy = Genealogy()
        genealogy.add_birth(make_organism("old", 1), tick=1, parents=[], detail={"mutation": "x"})
        genealogy.add_birth(make_organism("new", 1), tick=5, parents=[], detail={"mutation": "y"})
        changes = genealogy.changes_since(4)
        self.assertEqual([node["id"] for node in changes], ["new"])

    def test_memory_limit_drops_oldest_but_counts_them(self):
        genealogy = Genealogy(memory_limit=2)
        for index in range(4):
            genealogy.add_birth(make_organism("o%d" % index), tick=index, parents=[])
        self.assertEqual(len(genealogy.nodes), 2)
        self.assertEqual(genealogy.dropped, 2)

    def test_roundtrip(self):
        genealogy = Genealogy()
        genealogy.add_birth(make_organism("root"), tick=1, parents=[])
        genealogy.record_death("root", tick=2, cause="unknown")
        restored = Genealogy.from_dict(genealogy.to_dict())
        self.assertEqual(restored.get("root")["died_tick"], 2)
        self.assertEqual(restored.stats()["nodes"], 1)


if __name__ == "__main__":
    unittest.main()
