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





class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._temp.cleanup()




if __name__ == "__main__":
    unittest.main()
