import random

from world.physics import Physics

OBJECT_KINDS = ("wall", "switch", "gate")


class Environment:
    def __init__(self, width=50, height=50, rng=None):
        self.width = width
        self.height = height
        # Resource layout is drawn from this generator so that two engines seeded
        # with the same seed get the same world. When no generator is given (the
        # god-mode panel), a private one is used.
        self.rng = rng if rng is not None else random.Random()
        # Resources stored as dict: (x, y) -> amount
        self.resources = {}
        # Obstacles or objects: {(x, y): type_str}
        self.objects = {}
        self.open_gates = set()
        self.activated_switches = set()
        self.gate_opened_at = {}
        self.causal_events = []

    def spawn_resources(self, count=5):
        for _ in range(count):
            rx = self.rng.randint(0, self.width - 1)
            ry = self.rng.randint(0, self.height - 1)
            pos = (rx, ry)
            self.resources[pos] = self.resources.get(pos, 0) + self.rng.randint(10, 30)

    def add_resource(self, pos, amount):
        pos = Physics.clamp_position(pos, self.width, self.height)
        self.resources[pos] = self.resources.get(pos, 0) + amount

    def remove_resource(self, pos, amount=10):
        if pos in self.resources:
            self.resources[pos] -= amount
            if self.resources[pos] <= 0:
                del self.resources[pos]

    # ------------------------------------------------------------- objects
    def add_object(self, pos, kind="wall"):
        kind = str(kind).lower()
        if kind not in OBJECT_KINDS:
            raise ValueError("unknown object kind %r" % kind)
        pos = Physics.clamp_position(pos, self.width, self.height)
        self.objects[pos] = kind
        if kind == "gate":
            self.open_gates.discard(pos)
            self.gate_opened_at.pop(pos, None)
        return pos

    def remove_object(self, pos):
        pos = Physics.clamp_position(pos, self.width, self.height)
        self.objects.pop(pos, None)
        self.open_gates.discard(pos)
        self.activated_switches.discard(pos)
        self.gate_opened_at.pop(pos, None)

    def object_at(self, pos):
        return self.objects.get(tuple(pos))

    def is_blocked(self, pos):
        kind = self.object_at(pos)
        if kind == "wall":
            return True
        if kind == "gate" and tuple(pos) not in self.open_gates:
            return True
        return False

    def activate_switch(self, pos, tick=0):
        """Step on a switch: causally open every closed gate in this world."""
        pos = tuple(pos)
        if self.object_at(pos) != "switch":
            return 0
        self.activated_switches.add(pos)
        opened = [gate for gate, kind in self.objects.items() if kind == "gate" and gate not in self.open_gates]
        for gate in opened:
            self.open_gates.add(gate)
            self.gate_opened_at[gate] = int(tick)
        if opened:
            self.causal_events.append(
                {
                    "tick": int(tick),
                    "cause": "switch",
                    "position": list(pos),
                    "effect": "gates_open",
                    "gates": [list(gate) for gate in opened],
                }
            )
            self.causal_events = self.causal_events[-100:]
        return len(opened)

    def tick_objects(self, tick=0, gate_ticks=0):
        """Optional dynamic law: gates close again after N ticks."""
        gate_ticks = int(gate_ticks or 0)
        if gate_ticks <= 0:
            return []
        closed = []
        for gate in list(self.open_gates):
            opened_at = int(self.gate_opened_at.get(gate, tick))
            if int(tick) - opened_at >= gate_ticks:
                self.open_gates.discard(gate)
                self.gate_opened_at.pop(gate, None)
                closed.append(gate)
        if closed:
            self.causal_events.append(
                {
                    "tick": int(tick),
                    "cause": "gate_timer",
                    "effect": "gates_close",
                    "gates": [list(gate) for gate in closed],
                }
            )
            self.causal_events = self.causal_events[-100:]
        return closed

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
            "objects": {f"{k[0]},{k[1]}": v for k, v in self.objects.items()},
            "open_gates": [[int(x), int(y)] for x, y in sorted(self.open_gates)],
            "activated_switches": [[int(x), int(y)] for x, y in sorted(self.activated_switches)],
            "gate_opened_at": {f"{k[0]},{k[1]}": v for k, v in self.gate_opened_at.items()},
            "causal_events": list(self.causal_events[-100:]),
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
        self.open_gates = {(int(item[0]), int(item[1])) for item in data.get("open_gates", []) if len(item) == 2}
        self.activated_switches = {
            (int(item[0]), int(item[1])) for item in data.get("activated_switches", []) if len(item) == 2
        }
        self.gate_opened_at = {}
        for k_str, value in (data.get("gate_opened_at") or {}).items():
            parts = k_str.split(",")
            self.gate_opened_at[(int(parts[0]), int(parts[1]))] = int(value)
        self.causal_events = [item for item in (data.get("causal_events") or []) if isinstance(item, dict)][-100:]