import uuid
from entity.cognition import CognitiveArchitecture

class Organism:
    def __init__(self, x=0, y=0, energy=100, generation=1, parent_id=None):
        self.id = str(uuid.uuid4())[:8]
        self.x = x
        self.y = y
        self.energy = energy
        self.age = 0
        self.generation = generation
        self.parent_id = parent_id
        self.alive = True
        self.cognition = CognitiveArchitecture()
        self.memory_store = {}  # Persistent long-term memory dict
        self.history = []       # Decision and event history

    def perceive_and_act(self, environment):
        if not self.alive:
            return "dead"

        # 1. Sense environment
        nearby_res = environment.get_nearby_resources((self.x, self.y), radius=5)
        nearest_res_dist = 999.0
        if nearby_res:
            from world.physics import Physics
            nearest_res_dist = min(Physics.distance((self.x, self.y), rpos) for rpos in nearby_res.keys())

        sensor_data = {
            "nearest_resource_dist": nearest_res_dist,
            "energy": self.energy,
            "age": self.age
        }

        # 2. Cognitive processing
        motor_outputs = self.cognition.process(sensor_data)

        # 3. Choose action based on motor outputs
        move_x_val = motor_outputs.get("motor_move_x", 0.0)
        move_y_val = motor_outputs.get("motor_move_y", 0.0)
        action_val = motor_outputs.get("motor_action", 0.0)

        dx = 1 if move_x_val > 0.5 else (-1 if move_x_val < -0.5 else 0)
        dy = 1 if move_y_val > 0.5 else (-1 if move_y_val < -0.5 else 0)

        action_result = self.execute_action(dx, dy, action_val, environment)
        self.history.append((self.age, action_result))
        if len(self.history) > 100:
            self.history.pop(0)

        return action_result

    def execute_action(self, dx, dy, action_val, environment):
        self.age += 1
        self.energy -= 2 # metabolic cost

        # Move
        self.x += dx
        self.y += dy
        from world.physics import Physics
        self.x, self.y = Physics.clamp_position((self.x, self.y), environment.width, environment.height)

        # Check resource collection
        pos = (self.x, self.y)
        if pos in environment.resources:
            collected = min(15, environment.resources[pos])
            environment.remove_resource(pos, collected)
            self.energy += collected * 3
            self.memory_store["last_fed_age"] = self.age
            return "ate"

        if self.energy <= 0:
            self.alive = False
            return "died"

        return "moved"

    def to_dict(self):
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "energy": self.energy,
            "age": self.age,
            "generation": self.generation,
            "parent_id": self.parent_id,
            "alive": self.alive,
            "cognition": self.cognition.to_dict(),
            "memory_store": self.memory_store,
            "history": self.history
        }

    @classmethod
    def from_dict(cls, data):
        org = cls(data["x"], data["y"], data["energy"], data["generation"], data.get("parent_id"))
        org.id = data["id"]
        org.age = data["age"]
        org.alive = data["alive"]
        org.cognition = CognitiveArchitecture.from_dict(data["cognition"])
        org.memory_store = data.get("memory_store", {})
        org.history = data.get("history", [])
        return org
