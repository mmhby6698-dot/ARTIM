"""Open-ended evolvable network (v0.11, «تکامل آزاد»).

A deliberately *goal-free* brain for the open evolution mode:

* The founder is a minimal, neutral, random network: no hidden nodes and two
  random connections from random sensors to random motor outputs with random
  weights. Nothing is wired "toward food" or toward any behaviour.
* Every mutation operator is chosen uniformly at random from the operators that
  are applicable to the current genome. No operator is weighted toward a
  desired outcome and no score is consulted.
* The network may grow (new connections, hidden nodes, recurrent memory nodes,
  duplicated nodes) or shrink, always inside the world's :class:`Limits`.
* v0.15: prediction-error sensors (mismatch physics), richer motor channels
  (push/mark/carry/share/teach) wired as raw outputs — world physics decides effects.
* v0.14: an evolvable **short-term / working-memory bank** (``stm_*`` slots) persists
  across ticks. Capacity, decay and wiring mutate; nothing tells the net *what*
  to store.
* Species are tracked by *compatibility distance*: every genome remembers the
  structure of its species' founder (``anchor``). When accumulated structural
  change exceeds ``species_threshold`` a new species tag is born whose parent
  is the old one, so the species tree always has a single root.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

from cognition.contract import Action, CognitiveArchitecture, Limits, clamp, step_from_value
from cognition.registry import register_architecture

__all__ = ["OpenNetArchitecture", "OPEN_INPUTS", "OPEN_OUTPUTS", "MUTATION_OPERATORS", "ROOT_SPECIES"]

# Raw world sensors, lightly normalised to comparable ranges. No sensor is
# combined with another or interpreted: the network decides what they mean.
OPEN_INPUTS = (
    "bias",
    "food_dx",
    "food_dy",
    "food_dist",
    "food_here",
    "food_near",
    "energy",
    "ate",
    "visits",
    "phase",
    "age",
    "x",
    "y",
    # v0.13 rich world
    "terrain_fertile",
    "terrain_barren",
    "terrain_hazard",
    "hazard",
    "day",
    "night",
    "storm",
    "near_food",
    "near_rich",
    "near_toxic",
    "kind_food",
    "kind_rich",
    "kind_toxic",
    "neighbor_energy",
    # v0.12 communication / social (raw channels; no interpretation)
    "near_count",
    "near_dx",
    "near_dy",
    "near_dist",
    "sig_value",
    "sig_strength",
    "sig_dx",
    "sig_dy",
    "sig_dist",
    "sig_here",
    "human_value",
    "human_strength",
    "human_dx",
    "human_dy",
    "human_dist",
    "human_broadcast",
    # v0.15 prediction mismatch + body / marks / teach (physics sensors)
    "pred_err_energy",
    "pred_err_food",
    "mark_value",
    "mark_strength",
    "mark_dx",
    "mark_dy",
    "mark_dist",
    "mark_here",
    "carrying",
    "teach_in",
)
OPEN_OUTPUTS = (
    "move_x", "move_y", "rest", "reproduce", "emit",
    # v0.15 richer body + prediction heads (world ignores unused channels)
    "push", "mark", "pickup", "drop", "share", "teach",
    "predict_energy", "predict_food",
)
ACTIVATIONS = ("tanh", "relu", "sigmoid", "sin", "identity", "step", "gauss", "abs")
MUTATION_OPERATORS = (
    "perturb_weights",
    "perturb_bias",
    "reset_weight",
    "add_connection",
    "remove_connection",
    "add_node",
    "remove_node",
    "add_memory",
    "change_activation",
    "duplicate_node",
    "grow_stm",
    "shrink_stm",
    "perturb_stm_decay",
)
ROOT_SPECIES = "S0"
LINEAGE_KEEP = 40
MAX_STM_SLOTS = 8


def _act(name: str, value: float) -> float:
    value = clamp(value, -60.0, 60.0)
    if name == "relu":
        return min(60.0, max(0.0, value))
    if name == "sigmoid":
        return 1.0 / (1.0 + math.exp(-value))
    if name == "sin":
        return math.sin(value)
    if name == "identity":
        return clamp(value, -10.0, 10.0)
    if name == "step":
        return 1.0 if value > 0 else 0.0
    if name == "gauss":
        return math.exp(-value * value)
    if name == "abs":
        return min(10.0, abs(value))
    return math.tanh(value)


def _inputs_from_sensors(sensors: Dict[str, float]) -> Dict[str, float]:
    def get(key: str, default: float = 0.0) -> float:
        return clamp(sensors.get(key, default), -1e6, 1e6)

    dist = get("nearest_resource_dist", 999.0)
    near_dist = get("nearest_organism_dist", 999.0)
    return {
        "i:bias": 1.0,
        "i:food_dx": get("nearest_dx"),
        "i:food_dy": get("nearest_dy"),
        "i:food_dist": 1.0 if dist >= 999.0 else clamp(dist / 10.0, 0.0, 1.0),
        "i:food_here": get("resource_here"),
        "i:food_near": clamp(get("nearby_resources") / 10.0, 0.0, 1.0),
        "i:energy": clamp(get("energy_ratio"), 0.0, 3.0),
        "i:ate": get("mem_last_ate"),
        "i:visits": clamp(get("mem_visits_here") / 10.0, 0.0, 1.0),
        "i:phase": get("time_phase"),
        "i:age": clamp(get("age") / 500.0, 0.0, 1.0),
        "i:x": clamp(get("x") / max(1.0, get("world_width", 50.0)), 0.0, 1.0),
        "i:y": clamp(get("y") / max(1.0, get("world_height", 50.0)), 0.0, 1.0),
        "i:terrain_fertile": get("terrain_fertile"),
        "i:terrain_barren": get("terrain_barren"),
        "i:terrain_hazard": get("terrain_hazard"),
        "i:hazard": clamp(get("hazard_here") / 5.0, 0.0, 1.0),
        "i:day": get("day_phase"),
        "i:night": get("night"),
        "i:storm": get("storm"),
        "i:near_food": clamp(get("food_near_food"), 0.0, 1.0),
        "i:near_rich": clamp(get("food_near_rich"), 0.0, 1.0),
        "i:near_toxic": clamp(get("food_near_toxic"), 0.0, 1.0),
        "i:kind_food": get("resource_kind_food"),
        "i:kind_rich": get("resource_kind_rich"),
        "i:kind_toxic": get("resource_kind_toxic"),
        "i:neighbor_energy": clamp(get("neighbor_energy_delta"), -3.0, 3.0),
        "i:near_count": clamp(get("nearby_organisms") / 10.0, 0.0, 1.0),
        "i:near_dx": get("nearest_organism_dx"),
        "i:near_dy": get("nearest_organism_dy"),
        "i:near_dist": 1.0 if near_dist >= 999.0 else clamp(near_dist / 10.0, 0.0, 1.0),
        "i:sig_value": get("signal_value"),
        "i:sig_strength": get("signal_strength"),
        "i:sig_dx": get("signal_dx"),
        "i:sig_dy": get("signal_dy"),
        "i:sig_dist": get("signal_dist", 1.0),
        "i:sig_here": get("signal_here"),
        "i:human_value": get("human_value"),
        "i:human_strength": get("human_strength"),
        "i:human_dx": get("human_dx"),
        "i:human_dy": get("human_dy"),
        "i:human_dist": get("human_dist", 1.0),
        "i:human_broadcast": get("human_broadcast"),
        "i:pred_err_energy": clamp(get("pred_err_energy"), -3.0, 3.0),
        "i:pred_err_food": clamp(get("pred_err_food"), -3.0, 3.0),
        "i:mark_value": get("mark_value"),
        "i:mark_strength": get("mark_strength"),
        "i:mark_dx": get("mark_dx"),
        "i:mark_dy": get("mark_dy"),
        "i:mark_dist": get("mark_dist", 1.0),
        "i:mark_here": get("mark_here"),
        "i:carrying": get("carrying"),
        "i:teach_in": clamp(get("teach_in"), -1.0, 1.0),
    }


INPUT_IDS = tuple("i:%s" % name for name in OPEN_INPUTS)
OUTPUT_IDS = tuple("o:%s" % name for name in OPEN_OUTPUTS)


class OpenNetArchitecture(CognitiveArchitecture):
    arch_type = "open"
    description = "Open-ended, goal-free evolvable network (founder is minimal and random)."

    def __init__(self, limits: Optional[Limits] = None) -> None:
        super().__init__(limits)
        # hidden / memory nodes: id -> {"kind", "act", "bias", "order", "decay"}
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.output_bias: Dict[str, float] = {oid: 0.0 for oid in OUTPUT_IDS}
        self.conns: Dict[Tuple[str, str], float] = {}
        self.next_id = 1
        self.species_tag = ROOT_SPECIES
        self.species_lineage: List[str] = [ROOT_SPECIES]
        self.root = ROOT_SPECIES
        self.anchor: Dict[str, Any] = {"conns": [], "hidden": 0, "memory": 0}
        self.species_threshold = 4.0
        self.mutations_total = 0
        self._state: Dict[str, float] = {}
        self._outputs: Dict[str, float] = {}
        # v0.14 short-term / working memory bank (genome + runtime)
        self.stm_size = 0
        self.stm_decay = 0.8  # default for newly grown slots
        self.stm_slots: Dict[str, Dict[str, Any]] = {}  # sid -> {decay, bias}
        self.stm_values: Dict[str, float] = {}
        self._stm_write_activity = 0.0
        # v0.15 prediction heads (cached; error is mismatch physics next tick)
        self._last_pred: Dict[str, float] = {}
        self._pred_errors: Dict[str, float] = {"energy": 0.0, "food": 0.0}
        self._pred_err_mean = 0.0
        # v0.16 observation-only instrumentation (never read by selection)
        self._prev_actual: Dict[str, float] = {}
        self._base_err_mean = 0.0
        self._pred_ready = False
        self.stm_reads_tick = 0
        self.stm_writes_tick = 0

    # ------------------------------------------------------------ creation
    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "OpenNetArchitecture":
        return cls.founder(random.Random(), limits)

    @classmethod
    def founder(cls, rng: Any, limits: Optional[Limits] = None, connections: int = 2,
                species_threshold: float = 4.0) -> "OpenNetArchitecture":
        """A minimal random brain: random sensor->motor links, random weights."""
        net = cls(limits)
        net.species_threshold = float(species_threshold)
        for oid in OUTPUT_IDS:
            net.output_bias[oid] = rng.uniform(-1.0, 1.0)
        attempts = 0
        while len(net.conns) < max(0, int(connections)) and attempts < 50:
            attempts += 1
            net.conns[(rng.choice(INPUT_IDS), rng.choice(OUTPUT_IDS))] = rng.uniform(-2.0, 2.0)
        net._set_anchor()
        return net

    # ----------------------------------------------------------- structure
    def hidden_count(self) -> int:
        return len(self.nodes)

    def memory_count(self) -> int:
        return sum(1 for node in self.nodes.values() if node.get("kind") == "memory")

    def stm_count(self) -> int:
        return int(self.stm_size)

    def component_count(self) -> int:
        # Sensors are the I/O interface, not structural components of the net.
        return len(self.nodes) + self.stm_count() + len(OUTPUT_IDS)

    def connection_count(self) -> int:
        return len(self.conns)

    def _max_hidden(self) -> int:
        return max(0, self.limits.max_components - len(OUTPUT_IDS) - self.stm_count())

    def _max_stm(self) -> int:
        room = self.limits.max_components - len(OUTPUT_IDS) - len(self.nodes)
        return max(0, min(MAX_STM_SLOTS, room))

    def _stm_ids(self) -> List[str]:
        return ["s%d" % i for i in range(self.stm_size)]

    def _order(self, node_id: str) -> float:
        if node_id.startswith("i:"):
            return 0.0
        if node_id.startswith("o:"):
            return 1.0
        if node_id.startswith("s") and node_id[1:].isdigit():
            return 0.35
        return float(self.nodes.get(node_id, {}).get("order", 0.5))

    def _sources(self) -> List[str]:
        return list(INPUT_IDS) + self._stm_ids() + sorted(self.nodes) + list(OUTPUT_IDS)

    def _targets(self) -> List[str]:
        return self._stm_ids() + sorted(self.nodes) + list(OUTPUT_IDS)

    def _new_id(self) -> str:
        node_id = "h%d" % self.next_id
        self.next_id += 1
        return node_id

    def _set_anchor(self) -> None:
        self.anchor = {
            "conns": sorted("%s>%s" % key for key in self.conns),
            "hidden": self.hidden_count(),
            "memory": self.memory_count(),
            "stm": self.stm_count(),
        }

    def compatibility_distance(self, anchor: Optional[Dict[str, Any]] = None) -> float:
        """Structural distance to a species anchor (disjoint links + node counts)."""
        anchor = anchor or self.anchor
        mine = set("%s>%s" % key for key in self.conns)
        theirs = set(anchor.get("conns") or [])
        return float(
            len(mine ^ theirs)
            + abs(self.hidden_count() - int(anchor.get("hidden", 0)))
            + abs(self.memory_count() - int(anchor.get("memory", 0)))
            + abs(self.stm_count() - int(anchor.get("stm", 0)))
        )

    # ----------------------------------------------------------- behaviour
    def observe(self, sensors: Dict[str, float]) -> None:
        sensors = dict(sensors or {})
        # prediction error = mismatch between last tick's predict_* heads and reality
        actual_e = clamp(sensors.get("energy_ratio", 0.0), 0.0, 3.0)
        actual_f = clamp(sensors.get("resource_here", 0.0), 0.0, 1.0)
        prev = getattr(self, "_prev_actual", None) or {}
        self._pred_ready = bool(self._last_pred) and bool(prev)
        if prev:
            # naive persistence baseline: "next tick looks like this tick"
            self._base_err_mean = 0.5 * (abs(prev.get("energy", 0.0) - actual_e) + abs(prev.get("food", 0.0) - actual_f))
        else:
            self._base_err_mean = 0.0
        self._prev_actual = {"energy": actual_e, "food": actual_f}
        if self._last_pred:
            err_e = float(self._last_pred.get("energy", 0.0)) - actual_e
            err_f = float(self._last_pred.get("food", 0.0)) - actual_f
            self._pred_errors = {"energy": err_e, "food": err_f}
            self._pred_err_mean = 0.5 * (abs(err_e) + abs(err_f))
        else:
            self._pred_errors = {"energy": 0.0, "food": 0.0}
            self._pred_err_mean = 0.0
        sensors["pred_err_energy"] = float(self._pred_errors["energy"])
        sensors["pred_err_food"] = float(self._pred_errors["food"])
        self._last_sensors = sensors

    def _evaluate(self) -> Dict[str, float]:
        self.work_units = 0  # the step budget is per tick
        values = _inputs_from_sensors(self._last_sensors)
        # inject previous STM activations so the net can read them this tick
        for sid in self._stm_ids():
            values[sid] = float(self.stm_values.get(sid, 0.0))
        incoming: Dict[str, List[Tuple[str, float]]] = {}
        for (src, dst), weight in self.conns.items():
            incoming.setdefault(dst, []).append((src, weight))
        prev = self._state
        new_state: Dict[str, float] = {}
        hidden = sorted(self.nodes, key=lambda nid: (self.nodes[nid].get("order", 0.5), nid))
        stm_ids = self._stm_ids()
        stm_set = set(stm_ids)
        reads = 0
        writes = 0
        write_activity = 0.0
        for node_id in hidden + stm_ids + list(OUTPUT_IDS):
            self.consume_step(1)
            if node_id.startswith("o:"):
                total, act, kind = self.output_bias.get(node_id, 0.0), "tanh", "output"
            elif node_id in self.stm_slots:
                slot = self.stm_slots[node_id]
                total = float(slot.get("bias", 0.0))
                act, kind = "tanh", "stm"
            else:
                node = self.nodes[node_id]
                total, act, kind = float(node.get("bias", 0.0)), node.get("act", "tanh"), node.get("kind")
            for src, weight in incoming.get(node_id, ()):
                if src in values:
                    source = values[src]
                elif src in self.stm_values:
                    source = self.stm_values[src]
                else:
                    source = prev.get(src, 0.0)
                term = weight * float(source or 0.0)
                if src in stm_set and abs(term) > 1e-3:
                    reads += 1
                total += term
            out = _act(act, total)
            if kind == "memory":
                decay = float(self.nodes[node_id].get("decay", 0.8))
                out = decay * prev.get(node_id, 0.0) + (1.0 - decay) * out
            elif kind == "stm":
                decay = float(self.stm_slots[node_id].get("decay", self.stm_decay))
                old = float(self.stm_values.get(node_id, 0.0))
                out = decay * old + (1.0 - decay) * out
                write_activity += abs(out - old)
                if abs(out - old) > 1e-3:
                    writes += 1
            values[node_id] = out
            new_state[node_id] = out
            if kind == "stm":
                self.stm_values[node_id] = out
        self._state = new_state
        self._stm_write_activity = write_activity
        self.stm_reads_tick = reads
        self.stm_writes_tick = writes
        return {oid[2:]: values.get(oid, 0.0) for oid in OUTPUT_IDS}

    def decide(self) -> Action:
        out = self._evaluate()
        self._outputs = out
        # cache prediction heads for next-tick mismatch sensors (not a fitness signal)
        self._last_pred = {
            "energy": float(out.get("predict_energy", 0.0) or 0.0),
            "food": float(out.get("predict_food", 0.0) or 0.0),
        }
        action = Action(
            (step_from_value(out.get("move_x", 0.0), 0.33), step_from_value(out.get("move_y", 0.0), 0.33)),
            rest=float(out.get("rest", 0.0)) > 0.5,
            channel_values=dict(out),  # includes emit/push/mark/...; world decides effects
        )
        self.last_action = action
        return action

    def prediction_stats(self) -> Dict[str, float]:
        return {
            "pred_err_energy": float(self._pred_errors.get("energy", 0.0)),
            "pred_err_food": float(self._pred_errors.get("food", 0.0)),
            "pred_err_mean": float(self._pred_err_mean),
            "base_err_mean": float(getattr(self, "_base_err_mean", 0.0)),
            "pred_ready": bool(getattr(self, "_pred_ready", False)),
            "pred_energy": float(self._last_pred.get("energy", 0.0)),
            "pred_food": float(self._last_pred.get("food", 0.0)),
        }

    def wants_reproduce(self) -> bool:
        return float(self._outputs.get("reproduce", 0.0)) > 0.0

    def emit_value(self) -> float:
        try:
            return float(self._outputs.get("emit", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def reset(self) -> None:
        super().reset()
        self._state = {}
        self._outputs = {}
        self.stm_values = {sid: 0.0 for sid in self._stm_ids()}
        self._stm_write_activity = 0.0
        self._last_pred = {}
        self._pred_errors = {"energy": 0.0, "food": 0.0}
        self._pred_err_mean = 0.0
        self._prev_actual = {}
        self._base_err_mean = 0.0
        self._pred_ready = False

    def stm_stats(self) -> Dict[str, Any]:
        """Observation-only snapshot of the working-memory bank."""
        values = [float(self.stm_values.get(sid, 0.0)) for sid in self._stm_ids()]
        activity = sum(abs(v) for v in values) / len(values) if values else 0.0
        return {
            "stm_size": self.stm_count(),
            "stm_decay": float(self.stm_decay),
            "stm_activity": round(activity, 4),
            "stm_write_activity": round(float(self._stm_write_activity), 4),
            "stm_values": [round(v, 4) for v in values],
        }

    # ------------------------------------------------------------ mutation
    def _applicable(self) -> List[str]:
        ops = []
        room_nodes = self.hidden_count() < self._max_hidden()
        room_conns = self.connection_count() < self.limits.max_connections
        if self.conns:
            ops += ["perturb_weights", "reset_weight", "remove_connection"]
        ops.append("perturb_bias")
        if room_conns:
            ops.append("add_connection")
        if self.conns and room_nodes and self.connection_count() + 1 < self.limits.max_connections:
            ops.append("add_node")
        if self.nodes:
            ops += ["remove_node", "change_activation"]
        if room_nodes and self.connection_count() + 2 <= self.limits.max_connections:
            ops.append("add_memory")
        if self.nodes and room_nodes:
            ops.append("duplicate_node")
        if self.stm_count() < self._max_stm() and self.connection_count() + 2 <= self.limits.max_connections:
            ops.append("grow_stm")
        if self.stm_count() > 0:
            ops += ["shrink_stm", "perturb_stm_decay"]
        return [op for op in MUTATION_OPERATORS if op in ops]

    def _apply(self, op: str, rng: Any) -> Optional[Dict[str, Any]]:
        if op == "perturb_weights":
            keys = sorted(self.conns)
            chosen = [key for key in keys if rng.random() < 0.3] or [rng.choice(keys)]
            for key in chosen:
                self.conns[key] = clamp(self.conns[key] + rng.gauss(0.0, 0.5), -8.0, 8.0)
            return {"op": op, "count": len(chosen)}
        if op == "reset_weight":
            key = rng.choice(sorted(self.conns))
            self.conns[key] = rng.uniform(-2.0, 2.0)
            return {"op": op, "link": "%s>%s" % key}
        if op == "perturb_bias":
            target = rng.choice(self._targets())
            if target.startswith("o:"):
                self.output_bias[target] = clamp(self.output_bias[target] + rng.gauss(0.0, 0.5), -8.0, 8.0)
            elif target in self.stm_slots:
                slot = self.stm_slots[target]
                slot["bias"] = clamp(float(slot.get("bias", 0.0)) + rng.gauss(0.0, 0.5), -8.0, 8.0)
            else:
                node = self.nodes[target]
                node["bias"] = clamp(float(node.get("bias", 0.0)) + rng.gauss(0.0, 0.5), -8.0, 8.0)
            return {"op": op, "node": target}
        if op == "add_connection":
            for _ in range(20):
                key = (rng.choice(self._sources()), rng.choice(self._targets()))
                if key not in self.conns:
                    self.conns[key] = rng.uniform(-2.0, 2.0)
                    return {"op": op, "link": "%s>%s" % key}
            return None
        if op == "remove_connection":
            key = rng.choice(sorted(self.conns))
            del self.conns[key]
            return {"op": op, "link": "%s>%s" % key}
        if op in ("add_node", "add_memory"):
            node_id = self._new_id()
            kind = "memory" if op == "add_memory" else "hidden"
            node = {"kind": kind, "act": rng.choice(ACTIVATIONS), "bias": 0.0, "order": rng.uniform(0.05, 0.95)}
            if kind == "memory":
                node["decay"] = rng.uniform(0.5, 0.95)
            if op == "add_node":
                # split an existing link: src -> new -> dst
                src, dst = rng.choice(sorted(self.conns))
                weight = self.conns.pop((src, dst))
                low, high = self._order(src), self._order(dst)
                if low < high:
                    node["order"] = rng.uniform(low, high)
                self.nodes[node_id] = node
                self.conns[(src, node_id)] = 1.0
                self.conns[(node_id, dst)] = weight
            else:
                self.nodes[node_id] = node
                self.conns[(rng.choice(self._sources()), node_id)] = rng.uniform(-2.0, 2.0)
                self.conns[(node_id, rng.choice(self._targets()))] = rng.uniform(-2.0, 2.0)
            return {"op": op, "node": node_id, "kind": kind}
        if op == "remove_node":
            node_id = rng.choice(sorted(self.nodes))
            del self.nodes[node_id]
            self.conns = {key: w for key, w in self.conns.items() if node_id not in key}
            self._state.pop(node_id, None)
            return {"op": op, "node": node_id}
        if op == "change_activation":
            node_id = rng.choice(sorted(self.nodes))
            self.nodes[node_id]["act"] = rng.choice(ACTIVATIONS)
            return {"op": op, "node": node_id}
        if op == "duplicate_node":
            source = rng.choice(sorted(self.nodes))
            node_id = self._new_id()
            copy = dict(self.nodes[source])
            copy["order"] = clamp(float(copy.get("order", 0.5)) + rng.uniform(-0.01, 0.01), 0.01, 0.99)
            self.nodes[node_id] = copy
            for (src, dst), weight in sorted(self.conns.items()):
                if self.connection_count() >= self.limits.max_connections:
                    break
                if dst == source and src != source:
                    self.conns[(src, node_id)] = weight
                elif src == source and dst != source:
                    # split the outgoing signal between the two copies
                    self.conns[(source, dst)] = weight / 2.0
                    self.conns[(node_id, dst)] = weight / 2.0
            return {"op": op, "node": node_id, "copy_of": source}
        if op == "grow_stm":
            if self.stm_count() >= self._max_stm():
                return None
            sid = "s%d" % self.stm_size
            self.stm_slots[sid] = {
                "decay": clamp(self.stm_decay + rng.uniform(-0.1, 0.1), 0.05, 0.99),
                "bias": 0.0,
            }
            self.stm_values[sid] = 0.0
            self.stm_size += 1
            # optional random read/write wiring so the slot is not inert
            if self.connection_count() + 2 <= self.limits.max_connections:
                self.conns[(rng.choice(self._sources()), sid)] = rng.uniform(-2.0, 2.0)
                targets = [t for t in self._targets() if t != sid]
                if targets:
                    self.conns[(sid, rng.choice(targets))] = rng.uniform(-2.0, 2.0)
            return {"op": op, "slot": sid, "stm_size": self.stm_size}
        if op == "shrink_stm":
            if self.stm_count() <= 0:
                return None
            sid = "s%d" % (self.stm_size - 1)
            self.stm_slots.pop(sid, None)
            self.stm_values.pop(sid, None)
            self.conns = {key: w for key, w in self.conns.items() if sid not in key}
            self.stm_size -= 1
            return {"op": op, "slot": sid, "stm_size": self.stm_size}
        if op == "perturb_stm_decay":
            if not self.stm_slots:
                return None
            sid = rng.choice(sorted(self.stm_slots))
            slot = self.stm_slots[sid]
            slot["decay"] = clamp(float(slot.get("decay", self.stm_decay)) + rng.gauss(0.0, 0.08), 0.05, 0.99)
            # keep the genome-level default near the mean of slots
            decays = [float(s.get("decay", self.stm_decay)) for s in self.stm_slots.values()]
            self.stm_decay = sum(decays) / len(decays)
            return {"op": op, "slot": sid, "decay": slot["decay"]}
        return None

    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Apply at least one random mutation (none only when ``mutation_rate <= 0``).

        The operator is drawn uniformly from the applicable ones; extra
        operators follow with probability ``mutation_rate`` each (max 5).
        """
        rng = rng or random
        events: List[Dict[str, Any]] = []
        try:
            rate = float(mutation_rate)
        except (TypeError, ValueError):
            rate = 0.2
        if rate <= 0.0:
            return {"changed": False, "events": [], "arch_type": self.arch_type}
        wanted = 1
        while wanted < 5 and rng.random() < min(0.95, rate):
            wanted += 1
        attempts = 0
        while len(events) < wanted and attempts < wanted * 6:
            attempts += 1
            ops = self._applicable()
            if not ops:
                break
            event = self._apply(rng.choice(ops), rng)
            if event:
                events.append(event)
        self.mutations_total += len(events)
        if events:
            self.arch_version += 1
        if self.compatibility_distance() > self.species_threshold:
            parent = self.species_tag
            self.species_tag = "S%06x" % rng.getrandbits(24)
            lineage = list(self.species_lineage) + [self.species_tag]
            if len(lineage) > LINEAGE_KEEP:
                lineage = lineage[:1] + lineage[-(LINEAGE_KEEP - 1):]
            self.species_lineage = lineage
            self._set_anchor()
            events.append({"op": "speciation", "parent_species": parent, "species": self.species_tag})
        return {"changed": bool(events), "events": events, "arch_type": self.arch_type}

    def jitter_weights(self, rng: Any, sigma: float = 0.05) -> None:
        """Tiny weight noise that keeps structure (and so species) unchanged."""
        for key in sorted(self.conns):
            self.conns[key] = clamp(self.conns[key] + rng.gauss(0.0, sigma), -8.0, 8.0)
        for oid in OUTPUT_IDS:
            self.output_bias[oid] = clamp(self.output_bias[oid] + rng.gauss(0.0, sigma), -8.0, 8.0)

    # --------------------------------------------------------- reporting
    def signature_parts(self) -> Dict[str, Any]:
        return {"arch_type": self.arch_type, "species": self.species_tag}

    def io_profile(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "sensors": ["nearest_resource_dist", "nearest_dx", "nearest_dy", "resource_here",
                        "nearby_resources", "energy_ratio", "mem_last_ate", "mem_visits_here",
                        "time_phase", "age", "x", "y",
                        "nearby_organisms", "nearest_organism_dist", "nearest_organism_dx",
                        "nearest_organism_dy", "signal_value", "signal_strength", "signal_dx",
                        "signal_dy", "signal_dist", "signal_here", "human_value", "human_strength",
                        "human_dx", "human_dy", "human_dist", "human_broadcast",
                        "terrain_fertile", "terrain_barren", "terrain_hazard", "hazard_here",
                        "day_phase", "night", "storm", "food_near_food", "food_near_rich",
                        "food_near_toxic", "resource_kind_food", "resource_kind_rich",
                        "resource_kind_toxic", "neighbor_energy_delta",
                        "pred_err_energy", "pred_err_food", "mark_value", "mark_strength",
                        "mark_dx", "mark_dy", "mark_dist", "mark_here", "carrying", "teach_in"],
            "channels": list(OPEN_OUTPUTS),
            "required_sensors": [],
        }

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({
            "hidden_nodes": self.hidden_count(),
            "memory_nodes": self.memory_count(),
            "stm_slots": self.stm_count(),
            "stm_activity": self.stm_stats()["stm_activity"],
            "species_tag": self.species_tag,
            "species_root": self.species_lineage[0] if self.species_lineage else self.root,
            "mutations_total": self.mutations_total,
        })
        return info

    # ----------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "nodes": {nid: dict(node) for nid, node in sorted(self.nodes.items())},
            "output_bias": dict(self.output_bias),
            "conns": [[src, dst, weight] for (src, dst), weight in sorted(self.conns.items())],
            "next_id": self.next_id,
            "species_tag": self.species_tag,
            "species_lineage": list(self.species_lineage),
            "root": self.root,
            "anchor": {"conns": list(self.anchor.get("conns") or []),
                       "hidden": int(self.anchor.get("hidden", 0)),
                       "memory": int(self.anchor.get("memory", 0)),
                       "stm": int(self.anchor.get("stm", 0))},
            "species_threshold": self.species_threshold,
            "mutations_total": self.mutations_total,
            "stm_size": self.stm_size,
            "stm_decay": self.stm_decay,
            "stm_slots": {sid: dict(slot) for sid, slot in sorted(self.stm_slots.items())},
            "stm_values": {sid: float(self.stm_values.get(sid, 0.0)) for sid in self._stm_ids()},
            "last_pred": dict(self._last_pred),
            "pred_errors": dict(self._pred_errors),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "OpenNetArchitecture":
        data = data or {}
        net = cls(limits)
        for nid, node in (data.get("nodes") or {}).items():
            if isinstance(node, dict) and str(nid).startswith("h"):
                kind = "memory" if node.get("kind") == "memory" else "hidden"
                net.nodes[str(nid)] = {
                    "kind": kind,
                    "act": node.get("act") if node.get("act") in ACTIVATIONS else "tanh",
                    "bias": clamp(node.get("bias", 0.0), -8.0, 8.0),
                    "order": clamp(node.get("order", 0.5), 0.0, 1.0),
                }
                if kind == "memory":
                    net.nodes[str(nid)]["decay"] = clamp(node.get("decay", 0.8), 0.0, 0.999)
        for oid, value in (data.get("output_bias") or {}).items():
            if oid in net.output_bias:
                net.output_bias[oid] = clamp(value, -8.0, 8.0)
        try:
            net.stm_size = max(0, min(MAX_STM_SLOTS, int(data.get("stm_size", 0) or 0)))
            net.stm_decay = clamp(data.get("stm_decay", 0.8), 0.05, 0.99)
        except (TypeError, ValueError):
            net.stm_size, net.stm_decay = 0, 0.8
        raw_slots = data.get("stm_slots") or {}
        net.stm_slots = {}
        for i in range(net.stm_size):
            sid = "s%d" % i
            slot = raw_slots.get(sid) if isinstance(raw_slots, dict) else None
            if not isinstance(slot, dict):
                slot = {"decay": net.stm_decay, "bias": 0.0}
            net.stm_slots[sid] = {
                "decay": clamp(slot.get("decay", net.stm_decay), 0.05, 0.99),
                "bias": clamp(slot.get("bias", 0.0), -8.0, 8.0),
            }
        raw_vals = data.get("stm_values") or {}
        net.stm_values = {}
        for sid in net._stm_ids():
            try:
                net.stm_values[sid] = float(raw_vals.get(sid, 0.0) if isinstance(raw_vals, dict) else 0.0)
            except (TypeError, ValueError):
                net.stm_values[sid] = 0.0
        valid_src = set(INPUT_IDS) | set(OUTPUT_IDS) | set(net.nodes) | set(net._stm_ids())
        valid_dst = set(OUTPUT_IDS) | set(net.nodes) | set(net._stm_ids())
        for item in data.get("conns") or []:
            try:
                src, dst, weight = str(item[0]), str(item[1]), float(item[2])
            except (TypeError, ValueError, IndexError):
                continue
            if src in valid_src and dst in valid_dst:
                net.conns[(src, dst)] = clamp(weight, -8.0, 8.0)
        try:
            net.next_id = max(1, int(data.get("next_id", 1)))
            net.species_threshold = float(data.get("species_threshold", 4.0))
            net.mutations_total = int(data.get("mutations_total", 0))
        except (TypeError, ValueError):
            pass
        net.species_tag = str(data.get("species_tag") or ROOT_SPECIES)
        lineage = data.get("species_lineage")
        net.species_lineage = [str(tag) for tag in lineage] if isinstance(lineage, list) and lineage else [net.species_tag]
        net.root = str(data.get("root") or net.species_lineage[0])
        anchor = data.get("anchor")
        if isinstance(anchor, dict):
            net.anchor = {"conns": [str(c) for c in anchor.get("conns") or []],
                          "hidden": int(anchor.get("hidden", 0) or 0),
                          "memory": int(anchor.get("memory", 0) or 0),
                          "stm": int(anchor.get("stm", 0) or 0)}
        else:
            net._set_anchor()
        pred = data.get("last_pred") or {}
        net._last_pred = {str(k): float(v) for k, v in pred.items()} if isinstance(pred, dict) else {}
        errs = data.get("pred_errors") or {}
        if isinstance(errs, dict) and errs:
            try:
                net._pred_errors = {
                    "energy": float(errs.get("energy", 0.0)),
                    "food": float(errs.get("food", 0.0)),
                }
                net._pred_err_mean = 0.5 * (abs(net._pred_errors["energy"]) + abs(net._pred_errors["food"]))
            except (TypeError, ValueError):
                pass
        return net


register_architecture(OpenNetArchitecture)
