import random

from world.physics import Physics
from world.rich import (
    DEFAULT_RESOURCE_TABLE,
    TERRAIN_BARREN,
    TERRAIN_FERTILE,
    TERRAIN_HAZARD,
    TERRAIN_NAMES,
    day_phase,
    generate_terrain,
    night_factor,
    pick_resource_kind,
    terrain_at,
)

OBJECT_KINDS = ("wall", "switch", "gate")


class Environment:
    def __init__(self, width=50, height=50, rng=None, rich_world=False):
        self.width = width
        self.height = height
        # Resource layout is drawn from this generator so that two engines seeded
        # with the same seed get the same world. When no generator is given (the
        # god-mode panel), a private one is used.
        self.rng = rng if rng is not None else random.Random()
        # Resources stored as dict: (x, y) -> amount
        self.resources = {}
        # v0.13: optional kind per cell ("food" | "rich" | "toxic")
        self.resource_kinds = {}
        self.resource_table = {key: dict(value) for key, value in DEFAULT_RESOURCE_TABLE.items()}
        self.rich_world = bool(rich_world)
        self.terrain = []
        self.terrain_blob_count = 8
        self.hazard_drain = 1.0
        self.day_length = 100
        self.night_metabolism_bonus = 0.5
        self.storm_interval = 0
        self.storm_drain = 2.0
        self.storm_until = 0
        self.current_tick = 0
        # Obstacles or objects: {(x, y): type_str}
        self.objects = {}
        self.open_gates = set()
        self.activated_switches = set()
        self.gate_opened_at = {}
        self.causal_events = []
        if self.rich_world:
            self.regenerate_terrain()

    # -------------------------------------------------------------- terrain
    def regenerate_terrain(self):
        self.terrain = generate_terrain(self.width, self.height, self.rng, blob_count=self.terrain_blob_count)

    def terrain_code(self, pos):
        x, y = pos
        return terrain_at(self.terrain, x, y)

    def terrain_name(self, pos):
        code = self.terrain_code(pos)
        if 0 <= code < len(TERRAIN_NAMES):
            return TERRAIN_NAMES[code]
        return "plain"

    def day_phase(self, tick=None):
        tick = self.current_tick if tick is None else tick
        return day_phase(tick, self.day_length)

    def night_intensity(self, tick=None):
        return night_factor(self.day_phase(tick))

    def is_night(self, tick=None):
        return self.night_intensity(tick) > 0.55

    def storm_active(self, tick=None):
        tick = self.current_tick if tick is None else int(tick)
        return tick < int(self.storm_until)

    def tick_world(self, tick):
        """Advance rich-world clocks (storms). Safe no-op when rich_world is off."""
        self.current_tick = int(tick)
        if not self.rich_world:
            return
        interval = int(self.storm_interval or 0)
        if interval > 0 and self.current_tick > 0 and self.current_tick % interval == 0:
            if self.rng.random() < 0.35:
                self.storm_until = self.current_tick + max(3, self.day_length // 10)

    def local_drain(self, pos, tick=None):
        """Extra energy drain this tick from hazard terrain and storms."""
        drain = 0.0
        if self.rich_world and self.terrain_code(pos) == TERRAIN_HAZARD:
            drain += float(self.hazard_drain)
        if self.storm_active(tick):
            drain += float(self.storm_drain)
        return drain

    # ------------------------------------------------------------ resources
    def spawn_resources(self, count=5):
        for _ in range(count):
            pos = self._pick_spawn_cell()
            amount = self.rng.randint(10, 30)
            kind = "food"
            if self.rich_world:
                kind = pick_resource_kind(self.rng, self.resource_table)
            self.add_resource(pos, amount, kind=kind)

    def _pick_spawn_cell(self):
        """Prefer fertile cells, avoid barren when rich_world is on."""
        if not self.rich_world or not self.terrain:
            return (self.rng.randint(0, self.width - 1), self.rng.randint(0, self.height - 1))
        for _ in range(24):
            pos = (self.rng.randint(0, self.width - 1), self.rng.randint(0, self.height - 1))
            code = self.terrain_code(pos)
            if code == TERRAIN_BARREN and self.rng.random() > 0.15:
                continue
            if code == TERRAIN_FERTILE or self.rng.random() < 0.55:
                return pos
        return (self.rng.randint(0, self.width - 1), self.rng.randint(0, self.height - 1))

    def add_resource(self, pos, amount, kind=None):
        pos = Physics.clamp_position(pos, self.width, self.height)
        self.resources[pos] = self.resources.get(pos, 0) + amount
        if kind is None:
            kind = self.resource_kinds.get(pos, "food")
        self.resource_kinds[pos] = str(kind)

    def remove_resource(self, pos, amount=10):
        if pos in self.resources:
            self.resources[pos] -= amount
            if self.resources[pos] <= 0:
                del self.resources[pos]
                self.resource_kinds.pop(pos, None)

    def resource_kind_at(self, pos):
        pos = tuple(pos)
        return self.resource_kinds.get(pos, "food" if pos in self.resources else None)

    def energy_for_resource(self, pos, amount, fallback_per_unit=3):
        """Energy gained (or lost) for eating ``amount`` at ``pos``."""
        kind = self.resource_kind_at(pos) or "food"
        if self.rich_world and kind in self.resource_table:
            per = float(self.resource_table[kind].get("energy_per_unit", fallback_per_unit))
        else:
            per = float(fallback_per_unit)
        return float(amount) * per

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

    def get_nearby_resources_by_kind(self, pos, radius=5):
        counts = {name: 0.0 for name in self.resource_table}
        for rpos, amount in self.resources.items():
            if Physics.distance(pos, rpos) > radius:
                continue
            kind = self.resource_kind_at(rpos) or "food"
            counts[kind] = counts.get(kind, 0.0) + float(amount)
        return counts

    def to_dict(self):
        return {
            "width": self.width,
            "height": self.height,
            "resources": {"%s,%s" % (k[0], k[1]): v for k, v in self.resources.items()},
            "resource_kinds": {"%s,%s" % (k[0], k[1]): v for k, v in self.resource_kinds.items()},
            "rich_world": bool(self.rich_world),
            "terrain": [list(row) for row in self.terrain] if self.terrain else [],
            "hazard_drain": self.hazard_drain,
            "day_length": self.day_length,
            "night_metabolism_bonus": self.night_metabolism_bonus,
            "storm_interval": self.storm_interval,
            "storm_drain": self.storm_drain,
            "storm_until": self.storm_until,
            "current_tick": self.current_tick,
            "objects": {"%s,%s" % (k[0], k[1]): v for k, v in self.objects.items()},
            "open_gates": [[int(x), int(y)] for x, y in sorted(self.open_gates)],
            "activated_switches": [[int(x), int(y)] for x, y in sorted(self.activated_switches)],
            "gate_opened_at": {"%s,%s" % (k[0], k[1]): v for k, v in self.gate_opened_at.items()},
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
        self.rich_world = bool(data.get("rich_world", getattr(self, "rich_world", False)))
        self.resource_kinds = {}
        for k_str, kind in (data.get("resource_kinds") or {}).items():
            parts = k_str.split(",")
            self.resource_kinds[(int(parts[0]), int(parts[1]))] = str(kind)
        for pos in self.resources:
            self.resource_kinds.setdefault(pos, "food")
        terrain = data.get("terrain")
        if isinstance(terrain, list) and terrain:
            self.terrain = [list(row) for row in terrain]
        elif self.rich_world:
            self.regenerate_terrain()
        else:
            self.terrain = []
        for key, default in (
            ("hazard_drain", 1.0),
            ("night_metabolism_bonus", 0.5),
            ("storm_drain", 2.0),
        ):
            try:
                setattr(self, key, float(data.get(key, getattr(self, key, default))))
            except (TypeError, ValueError):
                setattr(self, key, default)
        for key, default in (("day_length", 100), ("storm_interval", 0), ("storm_until", 0), ("current_tick", 0)):
            try:
                setattr(self, key, int(data.get(key, getattr(self, key, default))))
            except (TypeError, ValueError):
                setattr(self, key, default)
