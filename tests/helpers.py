"""Shared fixtures: two extra architectures and a genuine v0.1 save shape."""

from cognition.contract import Action, CognitiveArchitecture
from cognition.registry import register_architecture


class ConstantArchitecture(CognitiveArchitecture):
    """A trivial architecture proving the engine accepts unknown designs."""

    arch_type = "test_constant"
    description = "Always takes the same step; used by the test suite."

    def __init__(self, limits=None, step=(1, 0)):
        super().__init__(limits)
        try:
            self.step = (int(step[0]), int(step[1]))
        except (TypeError, ValueError, IndexError):
            self.step = (1, 0)

    def observe(self, sensors):
        self._last_sensors = dict(sensors or {})

    def decide(self):
        action = Action(self.step)
        self.last_action = action
        return action

    def to_dict(self):
        return {"arch_type": self.arch_type, "step": list(self.step)}

    @classmethod
    def from_dict(cls, data, limits=None):
        data = data or {}
        return cls(limits=limits, step=data.get("step") or (1, 0))


class BrokenArchitecture(CognitiveArchitecture):
    """Raises during decision; the world must survive it."""

    arch_type = "test_broken"
    description = "Deliberately crashes; used to test error isolation."

    def observe(self, sensors):
        pass

    def decide(self):
        raise RuntimeError("deliberate cognitive failure")

    def to_dict(self):
        return {"arch_type": self.arch_type}

    @classmethod
    def from_dict(cls, data, limits=None):
        return cls(limits=limits)


class SilentArchitecture(CognitiveArchitecture):
    """Declares no motor channel: it cannot be combined with anything."""

    arch_type = "test_silent"
    description = "Idle architecture with an explicitly empty motor interface."

    def observe(self, sensors):
        pass

    def decide(self):
        return Action.idle()

    def io_profile(self):
        return {"arch_type": self.arch_type, "sensors": [], "channels": [], "required_sensors": []}

    def signature_parts(self):
        return {"arch_type": self.arch_type}

    def to_dict(self):
        return {"arch_type": self.arch_type}

    @classmethod
    def from_dict(cls, data, limits=None):
        return cls(limits=limits)


register_architecture(ConstantArchitecture)
register_architecture(BrokenArchitecture)
register_architecture(SilentArchitecture)


LEGACY_COGNITION = {
    "nodes": {
        "s1": {"node_id": "s1", "node_type": "sensor", "config": {"target": "nearest_resource_dist"}, "value": 0.0},
        "m1": {"node_id": "m1", "node_type": "memory", "config": {"retention": 0.8}, "value": 0.0},
        "p1": {"node_id": "p1", "node_type": "processor", "config": {"operation": "threshold", "threshold": 5.0}, "value": 0.0},
        "motor_move_x": {"node_id": "motor_move_x", "node_type": "motor", "config": {}, "value": 0.0},
        "motor_move_y": {"node_id": "motor_move_y", "node_type": "motor", "config": {}, "value": 0.0},
        "motor_action": {"node_id": "motor_action", "node_type": "motor", "config": {}, "value": 0.0},
    },
    "edges": [
        ["s1", "m1", 1.0],
        ["m1", "p1", 1.0],
        ["p1", "motor_move_x", 1.0],
        ["p1", "motor_move_y", 0.5],
        ["p1", "motor_action", 1.0],
    ],
}

LEGACY_ORGANISM = {
    "id": "legacy01",
    "x": 1,
    "y": 1,
    "energy": 50,
    "age": 3,
    "generation": 2,
    "parent_id": None,
    "alive": True,
    "cognition": LEGACY_COGNITION,
    "memory_store": {"last_fed_age": 2},
    "history": [[1, "moved"], [2, "ate"]],
}

LEGACY_STATE = {
    "tick_count": 7,
    "laws": {"mutation_rate": 0.2, "reproduction_energy_threshold": 150},
    "environment": {
        "width": 10,
        "height": 10,
        "resources": {"1,1": 20, "5,5": 10},
        "objects": {},
    },
    "organisms": [LEGACY_ORGANISM],
    "dead_organisms": [],
}
