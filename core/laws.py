import json
import os

from core.paths import resolve_path


class WorldLaws:
    """Mutable world laws. Values are read by the engine every tick."""

    DEFAULT_LAWS = {
        # v0.1 laws
        "energy_depletion_rate": 2,
        "resource_spawn_rate": 5,
        "resource_spawn_interval": 10,
        "reproduction_cost": 50,
        "reproduction_energy_threshold": 150,
        "max_age": 1000,
        "mutation_rate": 0.2,
        "physics_friction": 1.0,
        # v0.2 laws
        "organism_start_energy": 100,
        "energy_per_resource": 3,
        # v0.3 laws
        "multi_parent_chance": 0.25,
        "mating_radius": 3,
        "diversity_preference": 0.7,
        # v0.5 laws
        "object_gate_ticks": 0,
    }

    def __init__(self, config_path=None):
        self.laws = dict(self.DEFAULT_LAWS)
        config_path = resolve_path(config_path)
        if config_path and os.path.exists(config_path):
            self.load_from_config(config_path)

    def load_from_config(self, path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            print("Error loading config laws: %s" % exc)
            return
        if not isinstance(data, dict):
            return
        for key in self.laws:
            if key in data:
                self.laws[key] = data[key]

    def set_law(self, key, value):
        if key in self.laws:
            self.laws[key] = value
            return True
        return False

    def get_law(self, key):
        return self.laws.get(key, None)

    def to_dict(self):
        return self.laws.copy()

    def from_dict(self, data):
        for key, value in (data or {}).items():
            self.laws[key] = value
