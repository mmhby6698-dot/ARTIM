import copy
import random
from entity.organism import Organism

class EvolutionSystem:
    @staticmethod
    def can_reproduce(organism, threshold=150):
        return organism.alive and organism.energy >= threshold

    @staticmethod
    def reproduce(organism, mutation_rate=0.2):
        if not EvolutionSystem.can_reproduce(organism):
            return None

        # Energy cost of reproduction
        organism.energy -= 75

        # Create child
        child_x = organism.x + random.choice([-1, 0, 1])
        child_y = organism.y + random.choice([-1, 0, 1])
        child = Organism(
            x=child_x,
            y=child_y,
            energy=75,
            generation=organism.generation + 1,
            parent_id=organism.id
        )

        # Inherit & mutate cognitive architecture
        child.cognition = copy.deepcopy(organism.cognition)
        child.cognition.mutate(mutation_rate)

        # Inherit persistent memory items
        child.memory_store = copy.deepcopy(organism.memory_store)

        return child
