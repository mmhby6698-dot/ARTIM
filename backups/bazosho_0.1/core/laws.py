import json
import os

class WorldLaws:
    def __init__(self, config_path=None):
        self.laws = {
            "energy_depletion_rate": 2,
            "resource_spawn_rate": 5,
            "reproduction_cost": 50,
            "max_age": 1000,
            "mutation_rate": 0.2,
            "physics_friction": 1.0
        }
        if config_path and os.path.exists(config_path):
            self.load_from_config(config_path)

    def load_from_config(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for k in self.laws:
                    if k in data:
                        self.laws[k] = data[k]
        except Exception as e:
            print(f"Error loading config laws: {e}")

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
        for k, v in data.items():
            self.laws[k] = v
