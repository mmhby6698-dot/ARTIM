"""Non-graph cognitive architectures.

These exist to prove the contract in :mod:`cognition.contract` is not a graph
in disguise. None of them has nodes, edges or graph evaluation:

* ``rule_table``   - ordered condition -> action rules (production system)
* ``state_machine``- finite states with guarded transitions
* ``reflex``       - a parameter vector mapping sensors to motor channels

Any organism may use, replace, mutate or discard them. They are registered
through the same registry as the graph architecture, and the world engine has
no knowledge of which one an organism uses.
"""

from __future__ import annotations

import json
import random
from typing import Any, Callable, Dict, List, Optional

from cognition.contract import (
    Action,
    ArchitectureError,
    BudgetExceeded,
    CognitiveArchitecture,
    Limits,
    channels_to_action,
    clamp,
    sign,
)
from cognition.safe_expr import SafeExpression, SafeExpressionError

__all__ = [
    "RuleTableArchitecture",
    "StateMachineArchitecture",
    "ReflexArchitecture",
]

_SENSOR_NAMES = (
    "nearest_resource_dist",
    "energy",
    "energy_ratio",
    "nearest_dx",
    "nearest_dy",
    "resource_here",
    "nearby_resources",
    "age",
)
_CHANNELS = ("move_x", "move_y", "rest", "interact")
_CONDITION_SENSORS = ("nearest_resource_dist", "energy", "energy_ratio", "nearest_dx", "nearest_dy")


def _numeric_sensors(sensors: Dict[str, float]) -> Dict[str, float]:
    clean: Dict[str, float] = {}
    for key, value in (sensors or {}).items():
        try:
            clean[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return clean


def _channels(action: Dict[str, Any]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for key, value in (action or {}).items():
        if key not in _CHANNELS:
            continue
        if key == "interact":
            try:
                result[key] = 1.0 if float(value) > 0 else 0.0
            except (TypeError, ValueError):
                continue
        elif key == "rest":
            result[key] = 1.0 if bool(value) else 0.0
        else:
            try:
                result[key] = clamp(value, -1.0, 1.0)
            except (TypeError, ValueError):
                continue
    return result


def _compile_condition(source: str, limits: Limits) -> Optional[SafeExpression]:
    return SafeExpression.try_compile(
        str(source),
        max_length=limits.max_expression_length,
        max_depth=limits.max_expression_depth,
    )


class _EditableArchitecture(CognitiveArchitecture):
    """Shared plumbing for editable, declarative architectures."""

    def __init__(self, limits: Optional[Limits] = None) -> None:
        super().__init__(limits)
        self.decision: Dict[str, Any] = {"threshold": 0.5, "method": "threshold"}
        self.changes: List[Dict[str, Any]] = []

    def _note(self, event: str, **detail: Any) -> Dict[str, Any]:
        entry = {"event": event}
        entry.update(detail)
        self.changes.append(entry)
        self.changes = self.changes[-max(1, self.limits.max_history):]
        return entry

    def _make_action(self, channel_map: Dict[str, float]) -> Action:
        action = channels_to_action(
            channel_map,
            threshold=float(self.decision.get("threshold", 0.5)),
            method=str(self.decision.get("method", "threshold")),
        )
        self.last_action = action
        return action

    def _jitter(self, rng: random.Random, value: float, amount: float) -> float:
        return round(float(value) + rng.uniform(-amount, amount), 3)

    def describe(self) -> Dict[str, Any]:
        summary = super().describe()
        summary.update({"decision": dict(self.decision), "mutations": len(self.changes)})
        return summary


# ---------------------------------------------------------------------------
# Rule table
# ---------------------------------------------------------------------------
class RuleTableArchitecture(_EditableArchitecture):
    arch_type = "rule_table"
    description = "Ordered condition -> action production rules; no graph, no states."
    supports_crossover = True

    def __init__(
        self,
        limits: Optional[Limits] = None,
        rules: Optional[List[Dict[str, Any]]] = None,
        default_action: Optional[Dict[str, Any]] = None,
        combine: str = "first",
        build_starter: bool = False,
    ) -> None:
        super().__init__(limits)
        self.rules: List[Dict[str, Any]] = []
        self.default_action: Dict[str, Any] = dict(default_action or {"move_x": 0.0, "move_y": 0.0})
        self.combine = combine if combine in ("first", "vote") else "first"
        self.last_matched: Optional[int] = None
        self.learning = {"method": "reward", "rate": 0.1}
        if rules is None and build_starter:
            self._build_starter()
        for rule in rules or []:
            try:
                self.add_rule(
                    when=rule.get("when", "0"),
                    action=rule.get("action") or {},
                    weight=rule.get("weight", 1.0),
                    name=rule.get("name"),
                )
            except (ArchitectureError, BudgetExceeded):
                continue

    def _build_starter(self) -> None:
        starter_rules = [
            {"when": "nearest_resource_dist < 2", "action": {"move_x": 0, "move_y": 0}},
            {"when": "nearest_dx > 0.05", "action": {"move_x": 1, "move_y": 0}},
            {"when": "nearest_dx < -0.05", "action": {"move_x": -1, "move_y": 0}},
            {"when": "nearest_dy > 0.05", "action": {"move_x": 0, "move_y": 1}},
            {"when": "nearest_dy < -0.05", "action": {"move_x": 0, "move_y": -1}},
        ]
        for rule in starter_rules:
            self.add_rule(rule["when"], rule["action"])

    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "RuleTableArchitecture":
        return cls(limits=limits, build_starter=True)

    # ------------------------------------------------------------- structure
    def add_rule(
        self,
        when: str,
        action: Optional[Dict[str, Any]] = None,
        weight: float = 1.0,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        if len(self.rules) >= self.limits.max_components:
            raise BudgetExceeded("max_components (%d) reached for rules" % self.limits.max_components)
        condition = _compile_condition(when, self.limits)
        if condition is None:
            raise ArchitectureError("invalid rule condition %r" % (when,))
        rule = {
            "name": str(name or "r%d" % (len(self.rules) + 1)),
            "when": str(when),
            "action": dict(action or {}),
            "weight": clamp(weight, 0.05, 5.0),
            "_condition": condition,
        }
        self.rules.append(rule)
        return rule

    def remove_rule(self, index: int) -> bool:
        if 0 <= int(index) < len(self.rules):
            self.rules.pop(int(index))
            return True
        return False

    def set_combine(self, combine: str) -> None:
        if combine not in ("first", "vote"):
            raise ArchitectureError("unknown rule combination %r" % combine)
        self.combine = combine

    # ------------------------------------------------------------------- run
    def observe(self, sensors: Dict[str, float]) -> None:
        self._last_sensors = _numeric_sensors(sensors)

    def decide(self) -> Action:
        self.work_units = 0
        matched: List[tuple] = []
        for index, rule in enumerate(list(self.rules)):
            self.consume_step()
            condition = rule.get("_condition")
            if condition is None:
                continue
            if condition.evaluate(self._last_sensors) > 0.0:
                matched.append((index, rule))
                if self.combine == "first":
                    break

        self.last_matched = matched[0][0] if matched else None
        if not matched:
            return self._make_action(_channels(self.default_action))
        if self.combine == "first":
            return self._make_action(_channels(matched[0][1]["action"]))
        channels: Dict[str, float] = {}
        for _index, rule in matched:
            weight = float(rule.get("weight", 1.0))
            for key, value in _channels(rule.get("action")).items():
                channels[key] = channels.get(key, 0.0) + value * weight
        return self._make_action(channels)

    # --------------------------------------------------------------- learning
    def learn(self, experience: Dict[str, Any]) -> None:
        if self.last_matched is None or not (0 <= self.last_matched < len(self.rules)):
            return
        try:
            reward = float(experience.get("energy_delta", 0.0) or 0.0)
        except (TypeError, ValueError):
            return
        if reward == 0.0:
            return
        rate = clamp(self.learning.get("rate", 0.1), 0.0, 1.0)
        rule = self.rules[self.last_matched]
        rule["weight"] = clamp(float(rule.get("weight", 1.0)) + rate * 0.1 * reward, 0.05, 5.0)

    # --------------------------------------------------------------- mutation
    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rng = rng or random
        events: List[Dict[str, Any]] = []
        operations = [
            self._mutate_add_rule,
            self._mutate_remove_rule,
            self._mutate_weight,
            self._mutate_action,
            self._mutate_combine,
        ]
        for _ in range(1 + sum(1 for _ in range(3) if rng.random() < clamp(mutation_rate, 0.0, 1.0))):
            operation = rng.choice(operations)
            try:
                event = operation(rng)
            except (ArchitectureError, BudgetExceeded):
                event = None
            if event:
                events.append(event)
        if events:
            self.arch_version += 1
        return {"changed": bool(events), "events": events, "arch_type": self.arch_type}

    def _random_rule(self, rng: random.Random) -> Dict[str, Any]:
        sensor = rng.choice(_CONDITION_SENSORS)
        threshold = rng.choice([0, 1, 2, 3, 5, 10, 20, 30, 50, 0.5])
        operator = rng.choice(["<", ">", "<=", ">="])
        action = {"move_x": rng.choice([-1, 0, 1]), "move_y": rng.choice([-1, 0, 1])}
        if rng.random() < 0.15:
            action = {"move_x": 0, "move_y": 0}
        rule = self.add_rule("%s %s %s" % (sensor, operator, threshold), action)
        rule["name"] = "mut_%d" % rng.randint(1000, 9999)
        return rule

    def _mutate_add_rule(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        rule = self._random_rule(rng)
        return self._note("add_rule", rule=rule["name"], when=rule["when"])

    def _mutate_remove_rule(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if len(self.rules) <= 1:
            return None
        index = rng.randrange(len(self.rules))
        name = self.rules[index]["name"]
        if self.remove_rule(index):
            return self._note("remove_rule", rule=name)
        return None

    def _mutate_weight(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if not self.rules:
            return None
        rule = rng.choice(self.rules)
        rule["weight"] = clamp(self._jitter(rng, rule["weight"], 0.4), 0.05, 5.0)
        return self._note("retune_rule_weight", rule=rule["name"], weight=rule["weight"])

    def _mutate_action(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if not self.rules:
            return None
        rule = rng.choice(self.rules)
        channel = rng.choice(("move_x", "move_y"))
        rule["action"] = dict(rule.get("action") or {})
        rule["action"][channel] = rng.choice([-1, 0, 1])
        return self._note("change_rule_action", rule=rule["name"], action=rule["action"])

    def _mutate_combine(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        self.set_combine("vote" if self.combine == "first" else "first")
        return self._note("change_combination", combine=self.combine)

    # ------------------------------------------------------------- evolution
    def io_profile(self) -> Dict[str, Any]:
        sensors = set()
        for rule in self.rules:
            condition = rule.get("_condition")
            if condition is not None:
                sensors |= set(condition.names)
        channels = set(self.default_action or {})
        for rule in self.rules:
            channels |= set(rule.get("action") or {})
        return {
            "arch_type": self.arch_type,
            "sensors": sorted(sensors),
            "channels": sorted(channels),
            "required_sensors": sorted(sensors),
        }

    def signature_parts(self) -> Dict[str, Any]:
        sensors = set()
        for rule in self.rules:
            condition = rule.get("_condition")
            if condition is not None:
                sensors |= set(condition.names)
        return {
            "arch_type": self.arch_type,
            "combine": self.combine,
            "rules": len(self.rules),
            "conditions": sorted(sensors),
        }

    def crossover_with(self, other, rng: Any = None) -> Optional["RuleTableArchitecture"]:
        if not isinstance(other, RuleTableArchitecture):
            return None
        rng = rng or random
        child = RuleTableArchitecture(
            limits=self.limits,
            default_action=dict(rng.choice([self.default_action, other.default_action])),
            combine=rng.choice([self.combine, other.combine]),
        )
        seen = set()
        for source in (self, other):
            for rule in source.rules:
                key = (
                    rule.get("when"),
                    json.dumps(rule.get("action") or {}, sort_keys=True, default=str),
                )
                if key in seen:
                    continue
                seen.add(key)
                if len(child.rules) >= child.limits.max_components:
                    continue
                try:
                    child.add_rule(rule.get("when", "0"), rule.get("action"), rule.get("weight", 1.0))
                except (ArchitectureError, BudgetExceeded):
                    continue
        if not child.rules:
            child = self.clone()
        child.arch_version = max(self.arch_version, other.arch_version) + 1
        return child

    # ---------------------------------------------------------------- persist
    def component_count(self) -> int:
        return len(self.rules)

    def describe(self) -> Dict[str, Any]:
        summary = super().describe()
        summary.update({"combine": self.combine, "rules": len(self.rules)})
        return summary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "rules": [
                {"name": rule.get("name"), "when": rule.get("when"), "action": dict(rule.get("action") or {}), "weight": rule.get("weight", 1.0)}
                for rule in self.rules
            ],
            "default_action": dict(self.default_action),
            "combine": self.combine,
            "decision": dict(self.decision),
            "learning": dict(self.learning),
            "changes": self.changes[-20:],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "RuleTableArchitecture":
        data = data or {}
        if "rules" not in data:
            return cls.starter(limits)
        architecture = cls(
            limits=limits,
            rules=None,
            default_action=data.get("default_action") or {},
            combine=str(data.get("combine", "first")),
        )
        for rule in data.get("rules") or []:
            try:
                architecture.add_rule(
                    when=rule.get("when", "0"),
                    action=rule.get("action") or {},
                    weight=rule.get("weight", 1.0),
                    name=rule.get("name"),
                )
            except (ArchitectureError, BudgetExceeded):
                continue
        decision = data.get("decision") or {}
        if isinstance(decision, dict):
            architecture.decision["threshold"] = abs(clamp(decision.get("threshold", 0.5), 0.0, 1e6))
            method = str(decision.get("method", "threshold"))
            architecture.decision["method"] = method if method in ("threshold", "sign") else "threshold"
        try:
            architecture.arch_version = int(data.get("arch_version", 0))
        except (TypeError, ValueError):
            architecture.arch_version = 0
        return architecture


# ---------------------------------------------------------------------------
# Finite state machine
# ---------------------------------------------------------------------------
class StateMachineArchitecture(_EditableArchitecture):
    arch_type = "state_machine"
    description = "Finite states with guarded transitions; no graph evaluation."
    supports_crossover = True

    def __init__(
        self,
        limits: Optional[Limits] = None,
        states: Optional[Dict[str, Dict[str, Any]]] = None,
        transitions: Optional[List[Dict[str, Any]]] = None,
        initial: str = "s0",
        build_starter: bool = False,
    ) -> None:
        super().__init__(limits)
        self.states: Dict[str, Dict[str, Any]] = {}
        self.transitions: List[Dict[str, Any]] = []
        self.initial = str(initial)
        self.current = self.initial
        self.fired_transition: Optional[int] = None
        self.learning = {"method": "reward", "rate": 0.1}
        if build_starter:
            self._build_starter()
        for state_id, state in (states or {}).items():
            self.states[str(state_id)] = {"action": dict((state or {}).get("action") or {})}
        for transition in transitions or []:
            try:
                self.add_transition(
                    transition.get("from", self.initial),
                    transition.get("when", "0"),
                    transition.get("to", self.initial),
                )
            except (ArchitectureError, BudgetExceeded):
                continue
        if self.states and self.initial not in self.states:
            self.initial = next(iter(self.states))
        self.current = self.initial

    def _build_starter(self) -> None:
        self.states["s0"] = {"action": {"move_x": 1, "move_y": 0}}
        self.states["s1"] = {"action": {"move_x": 0, "move_y": 1}}
        self.states["s2"] = {"action": {"move_x": 0, "move_y": 0}}
        self.initial = "s0"
        self.add_transition("s0", "nearest_resource_dist < 3", "s2")
        self.add_transition("s2", "nearest_resource_dist > 6", "s0")
        self.add_transition("s0", "energy < 20", "s1")
        self.add_transition("s1", "energy > 60", "s0")

    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "StateMachineArchitecture":
        return cls(limits=limits, build_starter=True)

    # ------------------------------------------------------------- structure
    def add_state(self, state_id: str, action: Optional[Dict[str, Any]] = None) -> None:
        state_id = str(state_id)
        if state_id in self.states:
            raise ArchitectureError("state %r already exists" % state_id)
        if len(self.states) >= self.limits.max_components:
            raise BudgetExceeded("max_components (%d) reached for states" % self.limits.max_components)
        self.states[state_id] = {"action": dict(action or {})}

    def remove_state(self, state_id: str) -> bool:
        state_id = str(state_id)
        if state_id not in self.states or len(self.states) <= 1:
            return False
        del self.states[state_id]
        self.transitions = [tr for tr in self.transitions if tr["from"] != state_id and tr["to"] != state_id]
        if self.initial == state_id:
            self.initial = next(iter(self.states))
        if self.current == state_id:
            self.current = self.initial
        return True

    def add_transition(self, from_state: str, when: str, to_state: str) -> Dict[str, Any]:
        from_state, to_state = str(from_state), str(to_state)
        if from_state not in self.states or to_state not in self.states:
            raise ArchitectureError("transition endpoints must be existing states")
        if len(self.transitions) >= self.limits.max_connections:
            raise BudgetExceeded("max_connections (%d) reached for transitions" % self.limits.max_connections)
        condition = _compile_condition(when, self.limits)
        if condition is None:
            raise ArchitectureError("invalid transition condition %r" % (when,))
        transition = {"from": from_state, "when": str(when), "to": to_state, "_condition": condition}
        self.transitions.append(transition)
        return transition

    def remove_transition(self, index: int) -> bool:
        if 0 <= int(index) < len(self.transitions):
            self.transitions.pop(int(index))
            return True
        return False

    # ------------------------------------------------------------------- run
    def observe(self, sensors: Dict[str, float]) -> None:
        self._last_sensors = _numeric_sensors(sensors)

    def decide(self) -> Action:
        self.work_units = 0
        self.fired_transition = None
        for _ in range(8):
            fired = False
            for index, transition in enumerate(list(self.transitions)):
                if transition["from"] != self.current:
                    continue
                self.consume_step()
                condition = transition.get("_condition")
                if condition is None:
                    continue
                if condition.evaluate(self._last_sensors) > 0.0 and transition["to"] in self.states:
                    self.current = transition["to"]
                    self.fired_transition = index
                    fired = True
                    break
            if not fired:
                break
        state = self.states.get(self.current) or {"action": {}}
        return self._make_action(_channels(state.get("action")))

    def reset(self) -> None:
        super().reset()
        self.current = self.initial

    # --------------------------------------------------------------- learning
    def learn(self, experience: Dict[str, Any]) -> None:
        if self.fired_transition is None or not (0 <= self.fired_transition < len(self.transitions)):
            return
        try:
            reward = float(experience.get("energy_delta", 0.0) or 0.0)
        except (TypeError, ValueError):
            return
        if reward == 0.0:
            return
        index = self.fired_transition
        if reward > 0 and index > 0 and self.transitions[index]["from"] == self.transitions[index - 1]["from"]:
            self.transitions[index - 1], self.transitions[index] = self.transitions[index], self.transitions[index - 1]
        elif reward < 0 and index < len(self.transitions) - 1:
            self.transitions[index], self.transitions[index + 1] = self.transitions[index + 1], self.transitions[index]

    # --------------------------------------------------------------- mutation
    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rng = rng or random
        events: List[Dict[str, Any]] = []
        operations = [
            self._mutate_add_state,
            self._mutate_add_transition,
            self._mutate_remove_transition,
            self._mutate_state_action,
            self._mutate_initial,
        ]
        for _ in range(1 + sum(1 for _ in range(3) if rng.random() < clamp(mutation_rate, 0.0, 1.0))):
            operation = rng.choice(operations)
            try:
                event = operation(rng)
            except (ArchitectureError, BudgetExceeded):
                event = None
            if event:
                events.append(event)
        if events:
            self.arch_version += 1
        return {"changed": bool(events), "events": events, "arch_type": self.arch_type}

    def _random_condition(self, rng: random.Random) -> str:
        sensor = rng.choice(_CONDITION_SENSORS)
        return "%s %s %s" % (sensor, rng.choice(["<", ">", "<=", ">="]), rng.choice([0, 1, 2, 3, 5, 10, 20, 0.5]))

    def _mutate_add_state(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        state_id = "s%d" % rng.randint(100, 999)
        for _ in range(50):
            if state_id not in self.states:
                break
            state_id = "s%d" % rng.randint(100, 999)
        if state_id in self.states:
            return None
        action = {"move_x": rng.choice([-1, 0, 1]), "move_y": rng.choice([-1, 0, 1])}
        self.add_state(state_id, action)
        return self._note("add_state", state=state_id, action=action)

    def _mutate_add_transition(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if len(self.states) < 2:
            return None
        from_state, to_state = rng.sample(list(self.states), 2)
        when = self._random_condition(rng)
        self.add_transition(from_state, when, to_state)
        return self._note("add_transition", **{"from": from_state, "to": to_state, "when": when})

    def _mutate_remove_transition(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if not self.transitions:
            return None
        index = rng.randrange(len(self.transitions))
        transition = self.transitions[index]
        if self.remove_transition(index):
            return self._note("remove_transition", **{"from": transition["from"], "to": transition["to"]})
        return None

    def _mutate_state_action(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        state_id = rng.choice(list(self.states))
        channel = rng.choice(("move_x", "move_y"))
        self.states[state_id]["action"] = dict(self.states[state_id].get("action") or {})
        self.states[state_id]["action"][channel] = rng.choice([-1, 0, 1])
        return self._note("change_state_action", state=state_id, action=self.states[state_id]["action"])

    def _mutate_initial(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        state_id = rng.choice(list(self.states))
        self.initial = state_id
        return self._note("change_initial_state", state=state_id)

    # ------------------------------------------------------------- evolution
    def io_profile(self) -> Dict[str, Any]:
        sensors = set()
        for transition in self.transitions:
            condition = transition.get("_condition")
            if condition is not None:
                sensors |= set(condition.names)
        channels = set()
        for state in self.states.values():
            channels |= set(state.get("action") or {})
        return {
            "arch_type": self.arch_type,
            "sensors": sorted(sensors),
            "channels": sorted(channels),
            "required_sensors": sorted(sensors),
        }

    def signature_parts(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "states": len(self.states),
            "transitions": len(self.transitions),
            "initial": self.initial,
        }

    def crossover_with(self, other, rng: Any = None) -> Optional["StateMachineArchitecture"]:
        if not isinstance(other, StateMachineArchitecture):
            return None
        rng = rng or random
        states: Dict[str, Dict[str, Any]] = {
            state_id: {"action": dict(state.get("action") or {})} for state_id, state in self.states.items()
        }
        mapping: Dict[str, str] = {}
        for state_id, state in other.states.items():
            mapped = state_id
            if mapped in states:
                if states[mapped].get("action") == state.get("action"):
                    mapping[state_id] = mapped
                    continue
                mapped = "%s_%d" % (state_id, rng.randint(100, 999))
                while mapped in states:
                    mapped = "%s_%d" % (state_id, rng.randint(100, 999))
            states[mapped] = {"action": dict(state.get("action") or {})}
            mapping[state_id] = mapped

        transitions = []
        for transition in self.transitions:
            transitions.append(
                {"from": transition["from"], "when": transition["when"], "to": transition["to"]}
            )
        for transition in other.transitions:
            transitions.append(
                {
                    "from": mapping.get(transition["from"], transition["from"]),
                    "when": transition["when"],
                    "to": mapping.get(transition["to"], transition["to"]),
                }
            )
        initial = self.initial if rng.random() < 0.5 else mapping.get(other.initial, other.initial)
        if initial not in states:
            initial = next(iter(states))
        limits = self.limits
        child = StateMachineArchitecture(
            limits=limits,
            states=dict(list(states.items())[: limits.max_components]),
            initial=initial,
        )
        for transition in transitions:
            if len(child.transitions) >= limits.max_connections:
                break
            try:
                child.add_transition(transition["from"], transition["when"], transition["to"])
            except (ArchitectureError, BudgetExceeded):
                continue
        if not child.transitions:
            child = self.clone()
        child.arch_version = max(self.arch_version, other.arch_version) + 1
        return child

    # ---------------------------------------------------------------- persist
    def component_count(self) -> int:
        return len(self.states)

    def connection_count(self) -> int:
        return len(self.transitions)

    def describe(self) -> Dict[str, Any]:
        summary = super().describe()
        summary.update({"states": len(self.states), "current_state": self.current, "initial_state": self.initial})
        return summary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "states": {state_id: {"action": dict(state.get("action") or {})} for state_id, state in self.states.items()},
            "transitions": [
                {"from": tr["from"], "when": tr["when"], "to": tr["to"]} for tr in self.transitions
            ],
            "initial": self.initial,
            "decision": dict(self.decision),
            "learning": dict(self.learning),
            "changes": self.changes[-20:],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "StateMachineArchitecture":
        data = data or {}
        if "states" not in data:
            return cls.starter(limits)
        architecture = cls(
            limits=limits,
            states=data.get("states") or {},
            initial=str(data.get("initial", "s0")),
        )
        for transition in data.get("transitions") or []:
            try:
                architecture.add_transition(
                    transition.get("from", architecture.initial),
                    transition.get("when", "0"),
                    transition.get("to", architecture.initial),
                )
            except (ArchitectureError, BudgetExceeded):
                continue
        try:
            architecture.arch_version = int(data.get("arch_version", 0))
        except (TypeError, ValueError):
            architecture.arch_version = 0
        return architecture


# ---------------------------------------------------------------------------
# Reflex parameter vector
# ---------------------------------------------------------------------------
class ReflexArchitecture(_EditableArchitecture):
    arch_type = "reflex"
    description = "Parameter only sensor -> motor mapping; no nodes, rules or states."
    supports_crossover = True

    def __init__(
        self,
        limits: Optional[Limits] = None,
        weights: Optional[Dict[str, Dict[str, float]]] = None,
        thresholds: Optional[Dict[str, float]] = None,
        build_starter: bool = False,
    ) -> None:
        super().__init__(limits)
        self.weights: Dict[str, Dict[str, float]] = {}
        self.biases: Dict[str, float] = {channel: 0.0 for channel in _CHANNELS}
        self.thresholds: Dict[str, float] = {channel: 0.5 for channel in _CHANNELS}
        self.learning = {"method": "reward", "rate": 0.05}
        if build_starter:
            weights = {
                "move_x": {"nearest_dx": 4.0},
                "move_y": {"nearest_dy": 4.0},
            }
        for channel, links in (weights or {}).items():
            if channel not in _CHANNELS:
                continue
            self.weights[channel] = {}
            for sensor, weight in (links or {}).items():
                self.weights[channel][str(sensor)] = clamp(weight, -4.0, 4.0)
        for channel, threshold in (thresholds or {}).items():
            if channel in _CHANNELS:
                self.thresholds[channel] = abs(clamp(threshold, 0.0, 1e6))

    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "ReflexArchitecture":
        return cls(limits=limits, build_starter=True)

    def set_threshold(self, channel: str, threshold: float) -> None:
        if channel not in _CHANNELS:
            raise ArchitectureError("unknown channel %r" % channel)
        self.thresholds[channel] = abs(float(threshold))

    # ------------------------------------------------------------------- run
    def observe(self, sensors: Dict[str, float]) -> None:
        self._last_sensors = _numeric_sensors(sensors)

    def decide(self) -> Action:
        self.work_units = 0
        channels: Dict[str, float] = {}
        for channel, links in self.weights.items():
            value = float(self.biases.get(channel, 0.0))
            for sensor, weight in links.items():
                self.consume_step()
                value += float(weight) * float(self._last_sensors.get(sensor, 0.0))
            channels[channel] = value
        if "rest" in channels and channels["rest"] < self.thresholds.get("rest", 0.5):
            channels.pop("rest", None)
        action = channels_to_action(
            channels,
            threshold=float(self.decision.get("threshold", 0.5)),
            method=str(self.decision.get("method", "threshold")),
        )
        self.last_action = action
        return action

    # --------------------------------------------------------------- learning
    def learn(self, experience: Dict[str, Any]) -> None:
        try:
            reward = float(experience.get("energy_delta", 0.0) or 0.0)
        except (TypeError, ValueError):
            return
        if reward == 0.0 or self.last_action is None:
            return
        rate = clamp(self.learning.get("rate", 0.05), 0.0, 1.0)
        step = rate * 0.01 * reward
        for channel, value in self.last_action.channel_values.items():
            if channel not in self.weights or value == 0.0:
                continue
            for sensor, weight in list(self.weights[channel].items()):
                activation = float(self._last_sensors.get(sensor, 0.0))
                self.weights[channel][sensor] = clamp(weight + step * activation * sign(value), -4.0, 4.0)

    # --------------------------------------------------------------- mutation
    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rng = rng or random
        events: List[Dict[str, Any]] = []
        operations = [
            self._mutate_jitter_link,
            self._mutate_add_link,
            self._mutate_remove_link,
            self._mutate_bias,
            self._mutate_threshold,
        ]
        for _ in range(1 + sum(1 for _ in range(3) if rng.random() < clamp(mutation_rate, 0.0, 1.0))):
            operation = rng.choice(operations)
            try:
                event = operation(rng)
            except (ArchitectureError, BudgetExceeded):
                event = None
            if event:
                events.append(event)
        if events:
            self.arch_version += 1
        return {"changed": bool(events), "events": events, "arch_type": self.arch_type}

    def _mutate_jitter_link(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        links = [(channel, sensor) for channel, mapping in self.weights.items() for sensor in mapping]
        if not links:
            return None
        channel, sensor = rng.choice(links)
        self.weights[channel][sensor] = clamp(self._jitter(rng, self.weights[channel][sensor], 0.5), -4.0, 4.0)
        return self._note("jitter_link", channel=channel, sensor=sensor, weight=self.weights[channel][sensor])

    def _mutate_add_link(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if self.connection_count() >= self.limits.max_connections:
            return None
        channel = rng.choice(("move_x", "move_y", "rest"))
        sensor = rng.choice(_SENSOR_NAMES)
        self.weights.setdefault(channel, {})
        self.weights[channel][sensor] = round(rng.uniform(-2.0, 2.0), 3)
        return self._note("add_link", channel=channel, sensor=sensor)

    def _mutate_remove_link(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        links = [(channel, sensor) for channel, mapping in self.weights.items() for sensor in mapping]
        if len(links) <= 1:
            return None
        channel, sensor = rng.choice(links)
        del self.weights[channel][sensor]
        return self._note("remove_link", channel=channel, sensor=sensor)

    def _mutate_bias(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        channel = rng.choice(list(self.biases))
        self.biases[channel] = clamp(self._jitter(rng, self.biases[channel], 0.5), -4.0, 4.0)
        return self._note("jitter_bias", channel=channel, bias=self.biases[channel])

    def _mutate_threshold(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        channel = rng.choice(list(self.thresholds))
        self.thresholds[channel] = abs(round(rng.uniform(0.1, 2.0), 3))
        return self._note("change_threshold", channel=channel, threshold=self.thresholds[channel])

    # ------------------------------------------------------------- evolution
    def io_profile(self) -> Dict[str, Any]:
        sensors = sorted({sensor for links in self.weights.values() for sensor in links})
        return {
            "arch_type": self.arch_type,
            "sensors": sensors,
            "channels": sorted(self.weights),
            "required_sensors": sensors,
        }

    def signature_parts(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "channels": sorted(self.weights),
            "links": sorted((channel, sensor) for channel, links in self.weights.items() for sensor in links),
        }

    def crossover_with(self, other, rng: Any = None) -> Optional["ReflexArchitecture"]:
        if not isinstance(other, ReflexArchitecture):
            return None
        rng = rng or random
        weights: Dict[str, Dict[str, float]] = {}
        for channel in set(self.weights) | set(other.weights):
            merged: Dict[str, float] = {}
            for sensor in set(self.weights.get(channel, {})) | set(other.weights.get(channel, {})):
                first = self.weights.get(channel, {}).get(sensor)
                second = other.weights.get(channel, {}).get(sensor)
                if first is not None and second is not None:
                    merged[sensor] = (float(first) + float(second)) / 2.0
                else:
                    merged[sensor] = float(first if first is not None else second)
            weights[channel] = merged
        thresholds = {
            channel: rng.choice([self.thresholds.get(channel, 0.5), other.thresholds.get(channel, 0.5)])
            for channel in set(self.thresholds) | set(other.thresholds)
        }
        child = ReflexArchitecture(limits=self.limits, weights=weights, thresholds=thresholds)
        for channel in set(self.biases) | set(other.biases):
            child.biases[channel] = (self.biases.get(channel, 0.0) + other.biases.get(channel, 0.0)) / 2.0
        child.arch_version = max(self.arch_version, other.arch_version) + 1
        return child

    # ---------------------------------------------------------------- persist
    def component_count(self) -> int:
        return len(self.weights)

    def connection_count(self) -> int:
        return sum(len(links) for links in self.weights.values())

    def describe(self) -> Dict[str, Any]:
        summary = super().describe()
        summary.update(
            {
                "channels": len(self.weights),
                "links": self.connection_count(),
                "thresholds": dict(self.thresholds),
            }
        )
        return summary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "weights": {channel: dict(links) for channel, links in self.weights.items()},
            "biases": dict(self.biases),
            "thresholds": dict(self.thresholds),
            "decision": dict(self.decision),
            "learning": dict(self.learning),
            "changes": self.changes[-20:],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "ReflexArchitecture":
        data = data or {}
        if "weights" not in data:
            return cls.starter(limits)
        architecture = cls(
            limits=limits,
            weights=data.get("weights") or {},
            thresholds=data.get("thresholds") or {},
        )
        for channel, bias in (data.get("biases") or {}).items():
            if channel in _CHANNELS:
                architecture.biases[channel] = clamp(bias, -4.0, 4.0)
        try:
            architecture.arch_version = int(data.get("arch_version", 0))
        except (TypeError, ValueError):
            architecture.arch_version = 0
        return architecture
