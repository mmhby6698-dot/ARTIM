import random
from world.physics import Physics

class Environment:
    def __init__(self, width=50, height=50):
        self.width = width
        self.height = height
        # Resources stored as dict: (x, y) -> amount
        self.resources = {}
        # Obstacles or objects: {(x, y): type_str}
        self.objects = {}

    def spawn_resources(self, count=5):
        for _ in range(count):
            rx = random.randint(0, self.width - 1)
            ry = random.randint(0, self.height - 1)
            pos = (rx, ry)
            self.resources[pos] = self.resources.get(pos, 0) + random.randint(10, 30)

    def add_resource(self, pos, amount):
        pos = Physics.clamp_position(pos, self.width, self.height)
        self.resources[pos] = self.resources.get(pos, 0) + amount

    def remove_resource(self, pos, amount=10):
        if pos in self.resources:
            self.resources[pos] -= amount
            if self.resources[pos] <= 0:
                del self.resources[pos]

    def get_nearby_resources(self, pos, radius=5):
        nearby = {}
        for rpos, amount in self.resources.items():
            if Physics.distance(pos, rpos) <= radius:
                nearby[rpos] = amount
        return nearby

    def to_dict(self):
        return {
            "width": self.width,
            "height": self.height,
            "resources": {f"{k[0]},{k[1]}": v for k, v in self.resources.items()},
            "objects": {f"{k[0]},{k[1]}": v for k, v in self.objects.items()}
        }

    def from_dict(self, data):
        self.width = data.get("width", 50)
        self.height = data.get("height", 50)
        self.resources = {}
        for k_str, v in data.get("resources", {}).items():
            parts = k_str.split(",")
            self.resources[(int(parts[0]), int(parts[1]))] = v
        self.objects = {}
        for k_str, v in data.get("objects", {}).items():
            parts = k_str.split(",")
            self.objects[(int(parts[0]), int(parts[1]))] = v
