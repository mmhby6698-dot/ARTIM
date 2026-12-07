import random
from world.environment import Environment
from entity.organism import Organism
from entity.evolution import EvolutionSystem
from core.laws import WorldLaws
from core.sandbox import Sandbox
from storage.history import HistoryManager
from storage.persistence import Persistence

class SimulationEngine:
    def __init__(self, config_path="config.json"):
        self.laws = WorldLaws(config_path)
        self.env = Environment(width=50, height=50)
        self.organisms = []
        self.dead_organisms = []
        self.history = HistoryManager()
        self.tick_count = 0
        self.running = False

        self.initialize_world()

    def initialize_world(self):
        self.env.spawn_resources(count=30)
        for _ in range(10):
            x = random.randint(0, self.env.width - 1)
            y = random.randint(0, self.env.height - 1)
            org = Organism(x=x, y=y, energy=100, generation=1)
            self.organisms.append(org)

    def step(self):
        self.tick_count += 1

        # Periodic resource spawning based on laws
        spawn_rate = self.laws.get_law("resource_spawn_rate")
        if self.tick_count % 10 == 0:
            self.env.spawn_resources(count=spawn_rate)

        new_organisms = []
        surviving_organisms = []

        for org in self.organisms:
            if not org.alive:
                self.dead_organisms.append(org.to_dict())
                self.history.archive_organism(org.to_dict())
                continue

            # Execute organism step via sandbox
            res, err = Sandbox.execute_safely(org.perceive_and_act, self.env)
            if err:
                # Handle organism exception safely without crashing world
                org.alive = False
                self.dead_organisms.append(org.to_dict())
                continue

            # Check reproduction
            rep_threshold = self.laws.get_law("reproduction_cost") * 2
            if EvolutionSystem.can_reproduce(org, threshold=rep_threshold):
                mut_rate = self.laws.get_law("mutation_rate")
                child = EvolutionSystem.reproduce(org, mutation_rate=mut_rate)
                if child:
                    new_organisms.append(child)

            if org.alive:
                surviving_organisms.append(org)
            else:
                self.dead_organisms.append(org.to_dict())

        self.organisms = surviving_organisms + new_organisms

    def to_dict(self):
        return {
            "tick_count": self.tick_count,
            "laws": self.laws.to_dict(),
            "environment": self.env.to_dict(),
            "organisms": [org.to_dict() for org in self.organisms],
            "dead_organisms": self.dead_organisms[-100:] # keep recent dead
        }

    def from_dict(self, data):
        self.tick_count = data.get("tick_count", 0)
        self.laws.from_dict(data.get("laws", {}))
        self.env.from_dict(data.get("environment", {}))
        self.organisms = [Organism.from_dict(odata) for odata in data.get("organisms", [])]
        self.dead_organisms = data.get("dead_organisms", [])

    def save_snapshot(self, filepath="save_state.json"):
        state = self.to_dict()
        self.history.push_snapshot(state)
        return Persistence.save_state(filepath, state)

    def load_snapshot(self, filepath="save_state.json"):
        state = Persistence.load_state(filepath)
        if state:
            self.from_dict(state)
            return True
        return False
