"""Graph cognitive architecture.

This is *one* cognitive language among several, and it is fully editable at
runtime: components can be added or removed, edges connected or cut, memory
structure, decision method and learning method reconfigured. Nothing in the
simulation engine requires an organism to use it.

The default wiring is byte-for-byte behaviour-compatible with v0.1, so the
existing population keeps its inherited dynamics.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, Optional, Tuple

from cognition.contract import (
    Action,
    ArchitectureError,
    BudgetExceeded,
    CognitiveArchitecture,
    Limits,
    channels_to_action,
    clamp,
)
from cognition.safe_expr import SafeExpression, SafeExpressionError

__all__ = [
    "CognitiveNode",
    "GraphArchitecture",
    "COMPONENT_TYPES",
    "PROCESSOR_OPERATIONS",
    "MEMORY_STRUCTURES",
    "DECISION_METHODS",
    "LEARNING_METHODS",
]

COMPONENT_TYPES = ("sensor", "memory", "processor", "motor")
PROCESSOR_OPERATIONS = (
    "sum",
    "mean",
    "max",
    "min",
    "product",
    "threshold",
    "expression",
    "identity",
    "negate",
)
ACTIVATIONS = ("none", "relu", "tanh", "sign", "sigmoid")
MEMORY_STRUCTURES = ("exponential", "ring", "sliding")
DECISION_METHODS = ("threshold", "sign")
LEARNING_METHODS = ("none", "hebbian", "reward")

_LEGACY_CHANNELS = {
    "motor_move_x": "move_x",
    "motor_move_y": "move_y",
    "motor_action": "aux",
}
_MOTOR_CHANNELS = ("move_x", "move_y", "interact", "rest", "aux")


def _activation(name: str, value: float) -> float:
    if name == "relu":
        return max(0.0, value)
    if name == "tanh":
        return __import__("math").tanh(clamp(value, -60.0, 60.0))
    if name == "sign":
        return 1.0 if value > 0 else (-1.0 if value < 0 else 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + __import__("math").exp(-clamp(value, -60.0, 60.0)))
    return value


class CognitiveNode:
    """A single editable processing component."""

    def __init__(self, node_id: str, node_type: str, config: Optional[Dict[str, Any]] = None) -> None:
        if node_type not in COMPONENT_TYPES:
            raise ArchitectureError("unknown component type %r" % (node_type,))
        self.node_id = str(node_id)
        self.node_type = str(node_type)
        self.config: Dict[str, Any] = dict(config or {})
        self.value: float = 0.0
        self._buffer: List[float] = []
        self._compiled: Optional[SafeExpression] = None
        self._compiled_source: Optional[str] = None

    # ---------------------------------------------------------------- compute
    def compute(self, inputs: Any) -> float:
        if self.node_type == "sensor":
            self.value = self._compute_sensor(inputs if isinstance(inputs, dict) else {})
        elif self.node_type == "memory":
            self.value = self._compute_memory(inputs if isinstance(inputs, list) else [])
        elif self.node_type == "motor":
            self.value = self._compute_motor(inputs if isinstance(inputs, list) else [])
        else:
            self.value = self._compute_processor(inputs if isinstance(inputs, list) else [])
        return self.value

    def _compute_sensor(self, sensors: Dict[str, float]) -> float:
        target = str(self.config.get("target", "nearest_resource_dist"))
        try:
            raw = float(sensors.get(target, 0.0))
        except (TypeError, ValueError):
            raw = 0.0
        gain = clamp(self.config.get("gain", 1.0), -1e6, 1e6)
        offset = clamp(self.config.get("offset", 0.0), -1e6, 1e6)
        return raw * gain + offset

    def _compute_memory(self, incoming: List[float]) -> float:
        structure = str(self.config.get("structure", "exponential"))
        retention = clamp(self.config.get("retention", 0.8), 0.0, 0.999)
        incoming_value = sum(incoming) if incoming else 0.0
        if structure == "ring":
            capacity = max(1, int(self.config.get("capacity", 8)))
            self._buffer.append(incoming_value)
            if len(self._buffer) > capacity:
                del self._buffer[: len(self._buffer) - capacity]
            return sum(self._buffer) / len(self._buffer)
        if structure == "sliding":
            capacity = max(1, int(self.config.get("capacity", 8)))
            return (self.value * (capacity - 1) + incoming_value) / capacity
        return self.value * retention + incoming_value * (1.0 - retention)

    def _compute_motor(self, incoming: List[float]) -> float:
        value = sum(incoming) if incoming else 0.0
        return _activation(str(self.config.get("activation", "none")), value)

    def _compute_processor(self, incoming: List[float]) -> float:
        operation = str(self.config.get("operation", "sum"))
        values = [float(v) for v in incoming]
        first = values[0] if values else 0.0
        bias = clamp(self.config.get("bias", 0.0), -1e6, 1e6)

        if operation == "sum":
            out = sum(values) + bias
        elif operation == "mean":
            out = (sum(values) / len(values) if values else 0.0) + bias
        elif operation == "max":
            out = (max(values) if values else 0.0) + bias
        elif operation == "min":
            out = (min(values) if values else 0.0) + bias
        elif operation == "product":
            out = 1.0
            for value in values or [0.0]:
                out *= value
            out += bias
        elif operation == "identity":
            out = first + bias
        elif operation == "negate":
            out = -first + bias
        elif operation == "threshold":
            threshold = clamp(self.config.get("threshold", 0.5), -1e12, 1e12)
            out = 1.0 if first > threshold else 0.0
        elif operation == "expression":
            expression = self._expression()
            out = 0.0 if expression is None else expression.evaluate(
                {
                    "x": first,
                    "x1": values[1] if len(values) > 1 else 0.0,
                    "x2": values[2] if len(values) > 2 else 0.0,
                    "n": float(len(values)),
                    "sum": sum(values),
                    "mean": (sum(values) / len(values)) if values else 0.0,
                    "bias": bias,
                    "self": self.value,
                }
            )
        else:
            out = sum(values) + bias
        return _activation(str(self.config.get("activation", "none")), out)

    def _expression(self) -> Optional[SafeExpression]:
        source = str(self.config.get("expression") or self.config.get("expr") or "").strip()
        if not source:
            return None
        if self._compiled is None or self._compiled_source != source:
            try:
                self._compiled = SafeExpression(source)
                self._compiled_source = source
            except SafeExpressionError:
                self._compiled = None
                self._compiled_source = source
        return self._compiled

    # ---------------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "config": dict(self.config),
            "value": float(self.value),
            "buffer": list(self._buffer[-32:]),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CognitiveNode":
        data = data or {}
        node_type = str(data.get("node_type", "processor"))
        if node_type not in COMPONENT_TYPES:
            node_type = "processor"
        node = cls(str(data.get("node_id", "node")), node_type, data.get("config") or {})
        try:
            node.value = float(data.get("value", 0.0))
        except (TypeError, ValueError):
            node.value = 0.0
        buffer = data.get("buffer")
        if isinstance(buffer, list):
            node._buffer = []
            for item in buffer[-32:]:
                try:
                    node._buffer.append(float(item))
                except (TypeError, ValueError):
                    continue
        return node


class GraphArchitecture(CognitiveArchitecture):
    arch_type = "graph"
    description = "Editable directed graph of sensor/memory/processor/motor components."
    supports_crossover = True

    def __init__(self, limits: Optional[Limits] = None, build_default: bool = False) -> None:
        super().__init__(limits)
        self.nodes: Dict[str, CognitiveNode] = {}
        self.edges: List[Tuple[str, str, float]] = []
        self.memory_structure: Dict[str, Any] = {"kind": "exponential", "retention": 0.8, "capacity": 8}
        self.decision: Dict[str, Any] = {"method": "threshold", "threshold": 0.5}
        self.learning: Dict[str, Any] = {"method": "none", "rate": 0.05}
        self.mutation_log: List[Dict[str, Any]] = []
        self.learning_log: List[Dict[str, Any]] = []
        if build_default:
            self.build_default_architecture()

    # ------------------------------------------------------------- structure
    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "GraphArchitecture":
        return cls(limits=limits, build_default=True)

    @classmethod
    def create_blank(cls, limits: Optional[Limits] = None) -> "GraphArchitecture":
        """An architecture with no components at all."""
        return cls(limits=limits, build_default=False)

    def build_default_architecture(self) -> None:
        """The inherited v0.1 topology, recreated exactly."""
        self.add_component("s1", "sensor", {"target": "nearest_resource_dist"})
        self.add_component("m1", "memory", {"retention": 0.8})
        self.add_component("p1", "processor", {"operation": "threshold", "threshold": 5.0})
        self.add_component("motor_move_x", "motor", {})
        self.add_component("motor_move_y", "motor", {})
        self.add_component("motor_action", "motor", {})
        self.connect("s1", "m1", 1.0)
        self.connect("m1", "p1", 1.0)
        self.connect("p1", "motor_move_x", 1.0)
        self.connect("p1", "motor_move_y", 0.5)
        self.connect("p1", "motor_action", 1.0)

    def _require_node(self, node_id: str) -> CognitiveNode:
        node = self.nodes.get(str(node_id))
        if node is None:
            raise ArchitectureError("component %r does not exist" % (node_id,))
        return node

    def _unique_id(self, prefix: str, rng: random.Random) -> str:
        for _ in range(200):
            candidate = "%s_%d" % (prefix, rng.randint(1000, 9999))
            if candidate not in self.nodes:
                return candidate
        raise ArchitectureError("cannot allocate a unique component id")

    def add_component(self, node_id: str, node_type: str, config: Optional[Dict[str, Any]] = None) -> CognitiveNode:
        node_id = str(node_id)
        if node_id in self.nodes:
            raise ArchitectureError("component %r already exists" % node_id)
        if len(self.nodes) >= self.limits.max_components:
            raise BudgetExceeded("max_components (%d) reached" % self.limits.max_components)
        node = CognitiveNode(node_id, node_type, config or {})
        if node.node_type == "memory":
            node.config.setdefault("structure", self.memory_structure["kind"])
            node.config.setdefault("retention", self.memory_structure["retention"])
            node.config.setdefault("capacity", min(int(self.memory_structure["capacity"]), self.limits.max_memory_capacity))
        self.nodes[node_id] = node
        return node

    def remove_component(self, node_id: str) -> bool:
        node_id = str(node_id)
        if node_id not in self.nodes:
            return False
        del self.nodes[node_id]
        self.edges = [edge for edge in self.edges if edge[0] != node_id and edge[1] != node_id]
        return True

    def connect(self, from_id: str, to_id: str, weight: float = 1.0) -> bool:
        from_id, to_id = str(from_id), str(to_id)
        self._require_node(from_id)
        self._require_node(to_id)
        if from_id == to_id:
            return False
        weight = clamp(weight, -4.0, 4.0)
        for index, (source, target, _old) in enumerate(self.edges):
            if source == from_id and target == to_id:
                self.edges[index] = (source, target, weight)
                return True
        if len(self.edges) >= self.limits.max_connections:
            raise BudgetExceeded("max_connections (%d) reached" % self.limits.max_connections)
        self.edges.append((from_id, to_id, weight))
        return True

    def disconnect(self, from_id: str, to_id: str) -> bool:
        before = len(self.edges)
        self.edges = [edge for edge in self.edges if not (edge[0] == str(from_id) and edge[1] == str(to_id))]
        return len(self.edges) != before

    def add_processor(self, node_id: str, operation: str = "sum", **config: Any) -> CognitiveNode:
        operation = str(operation)
        if operation not in PROCESSOR_OPERATIONS:
            raise ArchitectureError("unknown processor operation %r" % operation)
        settings = dict(config)
        settings["operation"] = operation
        if operation == "expression":
            source = str(settings.get("expression", ""))
            if SafeExpression.try_compile(
                source,
                max_length=self.limits.max_expression_length,
                max_depth=self.limits.max_expression_depth,
            ) is None:
                raise ArchitectureError("invalid processor expression %r" % source)
        return self.add_component(str(node_id), "processor", settings)

    # ----------------------------------------------------------- reconfiguration
    def set_memory_structure(self, kind: str, retention: Optional[float] = None, capacity: Optional[int] = None) -> None:
        kind = str(kind)
        if kind not in MEMORY_STRUCTURES:
            raise ArchitectureError("unknown memory structure %r" % kind)
        self.memory_structure["kind"] = kind
        if retention is not None:
            self.memory_structure["retention"] = clamp(retention, 0.0, 0.999)
        if capacity is not None:
            self.memory_structure["capacity"] = max(1, min(int(capacity), self.limits.max_memory_capacity))
        for node in self.nodes.values():
            if node.node_type == "memory":
                node.config["structure"] = kind
                node.config["retention"] = self.memory_structure["retention"]
                node.config["capacity"] = self.memory_structure["capacity"]
                node._buffer = []

    def set_decision_method(self, method: str, threshold: Optional[float] = None) -> None:
        method = str(method)
        if method not in DECISION_METHODS:
            raise ArchitectureError("unknown decision method %r" % method)
        self.decision["method"] = method
        if threshold is not None:
            self.decision["threshold"] = abs(float(threshold))

    def set_learning_method(self, method: str, rate: Optional[float] = None) -> None:
        method = str(method)
        if method not in LEARNING_METHODS:
            raise ArchitectureError("unknown learning method %r" % method)
        self.learning["method"] = method
        if rate is not None:
            self.learning["rate"] = clamp(rate, 0.0, 1.0)

    # ------------------------------------------------------------------- run
    def observe(self, sensors: Dict[str, float]) -> None:
        clean: Dict[str, float] = {}
        for key, value in (sensors or {}).items():
            try:
                clean[str(key)] = float(value)
            except (TypeError, ValueError):
                continue
        self._last_sensors = clean

    def _evaluation_order(self) -> List[str]:
        indegree = {node_id: 0 for node_id in self.nodes}
        outgoing: Dict[str, List[str]] = {node_id: [] for node_id in self.nodes}
        for source, target, _weight in self.edges:
            if source in self.nodes and target in self.nodes:
                indegree[target] += 1
                outgoing[source].append(target)
        queue = [node_id for node_id in self.nodes if indegree[node_id] == 0]
        order: List[str] = []
        while queue:
            node_id = queue.pop(0)
            order.append(node_id)
            for target in outgoing[node_id]:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        order.extend(sorted(node_id for node_id in self.nodes if node_id not in order))
        return order

    def _evaluate(self) -> Dict[str, float]:
        values: Dict[str, float] = {}
        for node_id in self._evaluation_order():
            node = self.nodes[node_id]
            self.consume_step()
            if node.node_type == "sensor":
                node.compute(self._last_sensors)
            else:
                incoming = [
                    self.nodes[source].value * weight
                    for source, target, weight in self.edges
                    if target == node_id and source in self.nodes
                ]
                node.compute(incoming)
            values[node_id] = node.value
        return values

    def _channel_for(self, node: CognitiveNode) -> str:
        configured = str(node.config.get("channel") or "")
        if configured:
            return configured
        return _LEGACY_CHANNELS.get(node.node_id, "aux")

    def decide(self) -> Action:
        self.work_units = 0
        self._evaluate()
        channels: Dict[str, float] = {}
        for node in self.nodes.values():
            if node.node_type != "motor":
                continue
            channel = self._channel_for(node)
            if channel not in _MOTOR_CHANNELS:
                channel = "aux"
            channels[channel] = channels.get(channel, 0.0) + node.value
        action = channels_to_action(
            channels,
            threshold=float(self.decision.get("threshold", 0.5)),
            method=str(self.decision.get("method", "threshold")),
        )
        self.last_action = action
        return action

    def process(self, sensor_data: Dict[str, float]) -> Dict[str, float]:
        """v0.1 compatibility: return raw motor values keyed by node id."""
        self.observe(sensor_data)
        self.decide()
        return {
            node_id: node.value
            for node_id, node in self.nodes.items()
            if node.node_type == "motor"
        }

    # ---------------------------------------------------------------- learning
    def learn(self, experience: Dict[str, Any]) -> None:
        method = str(self.learning.get("method", "none"))
        if method == "none":
            return
        rate = clamp(self.learning.get("rate", 0.05), 0.0, 1.0)
        try:
            reward = float(experience.get("energy_delta", 0.0) or 0.0)
        except (TypeError, ValueError):
            reward = 0.0
        if method == "hebbian":
            for index, (source, target, weight) in enumerate(list(self.edges)):
                pre = self.nodes[source].value if source in self.nodes else 0.0
                post = self.nodes[target].value if target in self.nodes else 0.0
                if abs(pre) > 0.05 and abs(post) > 0.05:
                    self.edges[index] = (source, target, clamp(weight + rate * 0.001 * pre * post, -4.0, 4.0))
        elif method == "reward":
            if reward <= 0.0:
                return
            for index, (source, target, weight) in enumerate(list(self.edges)):
                pre = self.nodes[source].value if source in self.nodes else 0.0
                post = self.nodes[target].value if target in self.nodes else 0.0
                self.edges[index] = (source, target, clamp(weight + rate * 0.001 * reward * pre * post, -4.0, 4.0))
        self.learning_log.append({"method": method, "reward": round(reward, 4)})
        self.learning_log = self.learning_log[-32:]

    # ---------------------------------------------------------------- mutation
    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rng = rng or random
        events: List[Dict[str, Any]] = []
        operations = [
            self._mutate_add_component,
            self._mutate_remove_component,
            self._mutate_connect,
            self._mutate_disconnect,
            self._mutate_weights,
            self._mutate_processor,
            self._mutate_memory,
            self._mutate_decision,
            self._mutate_learning,
        ]
        attempts = 1 + sum(1 for _ in range(3) if rng.random() < clamp(mutation_rate, 0.0, 1.0))
        for _ in range(min(attempts, len(operations))):
            operation = rng.choice(operations)
            try:
                event = operation(rng)
            except (ArchitectureError, BudgetExceeded, SafeExpressionError) as exc:
                event = None
                self.mutation_log.append({"event": "rejected", "reason": str(exc)})
            if event:
                events.append(event)
        self.mutation_log = self.mutation_log[-32:]
        if events:
            self.arch_version += 1
        return {"changed": bool(events), "events": events, "arch_type": self.arch_type}

    def _mutate_add_component(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if len(self.nodes) >= self.limits.max_components:
            return None
        kind = rng.choice(["processor", "memory"])
        node_id = self._unique_id("n" if kind == "memory" else "p", rng)
        if kind == "memory":
            config = {"structure": self.memory_structure["kind"], "retention": round(rng.uniform(0.3, 0.95), 3)}
        else:
            operation = rng.choice([op for op in PROCESSOR_OPERATIONS if op != "expression"])
            config = {"operation": operation, "bias": round(rng.uniform(-0.5, 0.5), 3)}
            if operation == "threshold":
                config["threshold"] = round(rng.uniform(-2.0, 10.0), 3)
        self.add_component(node_id, kind, config)
        sources = [nid for nid, node in self.nodes.items() if node.node_type in ("sensor", "memory", "processor")]
        motors = [nid for nid, node in self.nodes.items() if node.node_type == "motor"]
        if sources:
            self.connect(rng.choice(sources), node_id, round(rng.uniform(-1.0, 1.0), 3))
        if motors:
            self.connect(node_id, rng.choice(motors), round(rng.uniform(-1.0, 1.0), 3))
        return {"event": "add_component", "component": node_id, "kind": kind}

    def _mutate_remove_component(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        candidates = [nid for nid, node in self.nodes.items() if node.node_type in ("memory", "processor")]
        candidates = candidates or [nid for nid, node in self.nodes.items() if node.node_type != "sensor"]
        if not candidates:
            return None
        node_id = rng.choice(candidates)
        if self.remove_component(node_id):
            return {"event": "remove_component", "component": node_id}
        return None

    def _mutate_connect(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if len(self.nodes) < 2:
            return None
        ids = list(self.nodes)
        source, target = rng.sample(ids, 2)
        if any(u == source and v == target for u, v, _w in self.edges):
            return None
        weight = round(rng.uniform(-1.5, 1.5), 3)
        if self.connect(source, target, weight):
            return {"event": "connect", "from": source, "to": target, "weight": weight}
        return None

    def _mutate_disconnect(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if not self.edges:
            return None
        source, target, _weight = rng.choice(self.edges)
        if self.disconnect(source, target):
            return {"event": "disconnect", "from": source, "to": target}
        return None

    def _mutate_weights(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if not self.edges:
            return None
        changed = 0
        for index, (source, target, weight) in enumerate(list(self.edges)):
            if rng.random() < 0.5:
                self.edges[index] = (source, target, clamp(weight + rng.uniform(-0.5, 0.5), -4.0, 4.0))
                changed += 1
        if changed:
            return {"event": "weight_jitter", "edges": changed}
        return None

    def _mutate_processor(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        processors = [node for node in self.nodes.values() if node.node_type == "processor"]
        if not processors:
            return None
        node = rng.choice(processors)
        operation = rng.choice([op for op in PROCESSOR_OPERATIONS if op != "expression"])
        node.config["operation"] = operation
        if operation == "threshold":
            node.config["threshold"] = round(rng.uniform(-2.0, 8.0), 3)
        return {"event": "change_processor_operation", "component": node.node_id, "operation": operation}

    def _mutate_memory(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        memories = [node for node in self.nodes.values() if node.node_type == "memory"]
        if not memories:
            return None
        kind = rng.choice(MEMORY_STRUCTURES)
        retention = round(rng.uniform(0.3, 0.95), 3)
        capacity = rng.randint(2, 16)
        self.set_memory_structure(kind, retention, capacity)
        return {"event": "change_memory_structure", "kind": kind, "retention": retention}

    def _mutate_decision(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        method = rng.choice(DECISION_METHODS)
        threshold = round(rng.uniform(0.1, 1.5), 3)
        self.set_decision_method(method, threshold)
        return {"event": "change_decision_method", "method": method, "threshold": threshold}

    def _mutate_learning(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        method = rng.choice(LEARNING_METHODS)
        rate = round(rng.uniform(0.01, 0.4), 3)
        self.set_learning_method(method, rate)
        return {"event": "change_learning_method", "method": method, "rate": rate}

    # ------------------------------------------------------------- evolution
    def signature_parts(self) -> Dict[str, Any]:
        components = []
        for node in self.nodes.values():
            detail = (
                node.config.get("operation")
                or node.config.get("target")
                or node.config.get("structure")
                or ""
            )
            components.append((node.node_type, str(detail)))
        return {
            "arch_type": self.arch_type,
            "components": sorted(components),
            "memory": self.memory_structure.get("kind"),
            "decision": self.decision.get("method"),
            "learning": self.learning.get("method"),
        }

    def io_profile(self) -> Dict[str, Any]:
        sensors = sorted(
            {
                str(node.config.get("target", "nearest_resource_dist"))
                for node in self.nodes.values()
                if node.node_type == "sensor"
            }
        )
        channels = sorted(
            {self._channel_for(node) for node in self.nodes.values() if node.node_type == "motor"}
        )
        return {
            "arch_type": self.arch_type,
            "sensors": sensors,
            "channels": channels,
            "required_sensors": sensors,
        }

    @staticmethod
    def _structural_key(node: CognitiveNode) -> Tuple[str, str]:
        return (node.node_type, json.dumps(node.config, sort_keys=True, default=str))

    def crossover_with(self, other, rng: Any = None) -> Optional["GraphArchitecture"]:
        """Structural crossover: inherit one parent's topology and splice a
        random half of the other parent's internal components into it."""
        if not isinstance(other, GraphArchitecture):
            return None
        rng = rng or random
        child = self.clone()
        donor = other.clone()

        base_keys = {self._structural_key(node): node_id for node_id, node in child.nodes.items()}
        base_motors = {
            child._channel_for(node): node_id
            for node_id, node in child.nodes.items()
            if node.node_type == "motor"
        }
        base_sensors = {
            str(node.config.get("target", "nearest_resource_dist")): node_id
            for node_id, node in child.nodes.items()
            if node.node_type == "sensor"
        }

        donor_map: Dict[str, str] = {}
        internals = [
            node_id for node_id, node in donor.nodes.items() if node.node_type in ("processor", "memory")
        ]
        rng.shuffle(internals)
        take = internals[: max(1, len(internals) // 2)] if internals else []
        for node_id in take:
            node = donor.nodes[node_id]
            key = self._structural_key(node)
            if key in base_keys:
                donor_map[node_id] = base_keys[key]
                continue
            if len(child.nodes) >= child.limits.max_components:
                break
            new_id = node_id if node_id not in child.nodes else child._unique_id("c", rng)
            try:
                child.add_component(new_id, node.node_type, node.config)
            except ArchitectureError:
                continue
            base_keys[key] = new_id
            donor_map[node_id] = new_id

        for node_id, node in donor.nodes.items():
            if node_id in donor_map:
                continue
            mapped = None
            if node.node_type == "motor":
                mapped = base_motors.get(donor._channel_for(node))
            elif node.node_type == "sensor":
                mapped = base_sensors.get(str(node.config.get("target", "nearest_resource_dist")))
            if mapped:
                donor_map[node_id] = mapped

        for source, target, weight in donor.edges:
            left = donor_map.get(source)
            right = donor_map.get(target)
            if not left or not right or left == right:
                continue
            existing = None
            for u, v, w in child.edges:
                if u == left and v == right:
                    existing = w
                    break
            new_weight = float(weight) if existing is None else (float(existing) + float(weight)) / 2.0
            try:
                child.connect(left, right, new_weight)
            except (ArchitectureError, BudgetExceeded):
                break

        if rng.random() < 0.5:
            try:
                child.set_memory_structure(
                    donor.memory_structure.get("kind", child.memory_structure["kind"]),
                    donor.memory_structure.get("retention"),
                    donor.memory_structure.get("capacity"),
                )
            except ArchitectureError:
                pass
            child.decision = dict(donor.decision)
            child.learning = dict(donor.learning)

        child.arch_version = max(self.arch_version, other.arch_version) + 1
        return child

    # ---------------------------------------------------------------- persist
    def component_count(self) -> int:
        return len(self.nodes)

    def connection_count(self) -> int:
        return len(self.edges)

    def describe(self) -> Dict[str, Any]:
        summary = super().describe()
        counts: Dict[str, int] = {}
        for node in self.nodes.values():
            counts[node.node_type] = counts.get(node.node_type, 0) + 1
        summary.update(
            {
                "component_types": counts,
                "memory_structure": dict(self.memory_structure),
                "decision": dict(self.decision),
                "learning": dict(self.learning),
            }
        )
        return summary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "nodes": {node_id: node.to_dict() for node_id, node in self.nodes.items()},
            "edges": [[source, target, float(weight)] for source, target, weight in self.edges],
            "memory_structure": dict(self.memory_structure),
            "decision": dict(self.decision),
            "learning": dict(self.learning),
            "mutation_log": self.mutation_log[-20:],
            "learning_log": self.learning_log[-20:],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "GraphArchitecture":
        data = data or {}
        architecture = cls(limits=limits, build_default=False)
        try:
            architecture.arch_version = int(data.get("arch_version", 0))
        except (TypeError, ValueError):
            architecture.arch_version = 0

        if "nodes" in data:
            nodes = data.get("nodes") or {}
            if isinstance(nodes, dict):
                for node_id, node_data in nodes.items():
                    node_data = dict(node_data or {})
                    node_data.setdefault("node_id", node_id)
                    try:
                        node = CognitiveNode.from_dict(node_data)
                    except ArchitectureError:
                        continue
                    architecture.nodes[node.node_id] = node
        else:
            architecture.build_default_architecture()

        for edge in data.get("edges") or []:
            try:
                source, target, weight = edge[0], edge[1], float(edge[2])
            except (TypeError, ValueError, IndexError):
                continue
            if source in architecture.nodes and target in architecture.nodes and source != target:
                architecture.edges.append((str(source), str(target), clamp(weight, -4.0, 4.0)))

        memory = data.get("memory_structure") or {}
        if isinstance(memory, dict):
            architecture.memory_structure.update(
                {
                    "kind": str(memory.get("kind", architecture.memory_structure["kind"])),
                    "retention": clamp(memory.get("retention", 0.8), 0.0, 0.999),
                    "capacity": max(1, int(memory.get("capacity", 8))),
                }
            )
            if architecture.memory_structure["kind"] not in MEMORY_STRUCTURES:
                architecture.memory_structure["kind"] = "exponential"

        decision = data.get("decision") or {}
        if isinstance(decision, dict):
            method = str(decision.get("method", "threshold"))
            architecture.decision = {
                "method": method if method in DECISION_METHODS else "threshold",
                "threshold": abs(clamp(decision.get("threshold", 0.5), 0.0, 1e6)),
            }

        learning = data.get("learning") or {}
        if isinstance(learning, dict):
            method = str(learning.get("method", "none"))
            architecture.learning = {
                "method": method if method in LEARNING_METHODS else "none",
                "rate": clamp(learning.get("rate", 0.05), 0.0, 1.0),
            }
        return architecture
