from cognition.metacognition import MetacognitiveController
from cognition.registry import architecture_types, create_architecture
from storage.architecture_store import ArchitectureLibrary


class GodController:
    """Creator actions. World mechanics stay in the engine; cognition is a plugin."""

    def __init__(self, engine):
        self.engine = engine
        self._metacognition = None

    # ---------------------------------------------------------------- world
    def spawn_organism(self, x, y, arch_type=None, energy=None):
        return self.engine.spawn_organism(x, y, arch_type=arch_type, energy=energy)

    def add_resources(self, x, y, amount):
        self.engine.env.add_resource((x, y), amount)

    def set_world_law(self, key, value):
        return self.engine.laws.set_law(key, value)

    def kill_organism(self, org_id):
        organism = self._find(org_id)
        if organism is None:
            return False
        organism.alive = False
        return True

    def _find(self, org_id):
        return self.engine.get_organism(org_id)

    # ----------------------------------------------------------- cognition
    def architecture_types(self):
        return architecture_types()

    def architecture_details(self, org_id):
        organism = self._find(org_id)
        if organism is None:
            return None
        return organism.architecture_summary()

    def replace_architecture(self, org_id, arch_type, reason="god_replace"):
        organism = self._find(org_id)
        if organism is None:
            return False
        architecture = create_architecture(arch_type, limits=self.engine.limits)
        organism.replace_architecture(architecture, reason=reason)
        return True

    def revert_architecture(self, org_id, version):
        organism = self._find(org_id)
        if organism is None:
            return False
        organism.revert_architecture(version)
        return True

    # ---------------------------------------------------------- metacognition
    def metacognition_controller(self):
        if self._metacognition is None or self._metacognition.engine is not self.engine:
            self._metacognition = MetacognitiveController(
                self.engine,
                experiment_ticks=int(self.engine.config.get("metacognition_experiment_ticks", 30)),
                margin=float(self.engine.config.get("metacognition_margin", 0.05)),
            )
        return self._metacognition

    def propose_base_change(self, org_id, arch_type, ticks=None):
        return self.metacognition_controller().propose_replacement(org_id, arch_type, ticks=ticks)

    def propose_structural_change(self, org_id, ticks=None):
        return self.metacognition_controller().propose_variant(org_id, ticks=ticks)

    def metacognition_history(self, limit=20):
        return self.metacognition_controller().history(limit)

    def rollback_metacognition(self, org_id):
        return self.metacognition_controller().rollback(org_id)

    def add_object(self, x, y, kind="wall"):
        return self.engine.add_object(x, y, kind)

    # ------------------------------------------------------------- library
    def library(self):
        directory = self.engine.config.get("architecture_store_dir", "architectures")
        return ArchitectureLibrary(directory)

    def save_architecture(self, org_id, name):
        organism = self._find(org_id)
        if organism is None:
            return None
        return self.library().save(
            name,
            organism.cognition,
            metadata={
                "organism_id": organism.id,
                "generation": organism.generation,
                "arch_type": organism.arch_type,
                "arch_version": organism.cognition.arch_version,
            },
        )

    def library_entries(self):
        return self.library().entries()

    def load_architecture(self, org_id, name):
        organism = self._find(org_id)
        if organism is None:
            return False
        architecture = self.library().load(name)
        organism.replace_architecture(architecture, reason="library:%s" % name)
        return True

    # ------------------------------------------------- species / genealogy
    def species_list(self):
        return sorted(
            self.engine.species.species.values(),
            key=lambda record: (-int(record.get("population", 0)), record.get("signature", "")),
        )

    def diversity_index(self):
        return self.engine.diversity_index()

    def restore_species(self, signature):
        return self.engine.restore_species(signature)

    def genealogy_node(self, org_id):
        return self.engine.genealogy.get(org_id)

    def genealogy_summary(self, org_id):
        node = self.engine.genealogy.get(org_id)
        if node is None:
            return None
        return {
            "node": node,
            "ancestors": [entry["id"] for entry in self.engine.genealogy.ancestors(org_id)],
            "descendants": [entry["id"] for entry in self.engine.genealogy.descendants(org_id)],
            "stats": self.engine.genealogy.stats(),
        }

    def genealogy_by_generation(self):
        return self.engine.genealogy.by_generation()

    def set_species_floor(self, value):
        self.engine.species_floor = max(0, int(value))
        return self.engine.species_floor

    # ------------------------------------------------------- architecture lab
    def compare_architectures(self, ticks=120, seeds=(0, 1)):
        from cognition.lab import compare_architectures

        types = self.architecture_types()
        if not types:
            return []
        return compare_architectures(types, ticks=ticks, seeds=seeds, limits=self.engine.limits)
