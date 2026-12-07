"""Recombination of cognitive architectures.

Two strategies exist, chosen only after a compatibility check:

* ``crossover``     - same type, structural gene mixing (implemented per type)
* ``composite``     - different types, run in parallel behind an arbiter that
                      reconciles their actions; each sub-architecture keeps its
                      own internal language, so nothing incompatible is glued

Recombination is *evaluated before acceptance*: the candidate and both parents
run in the same small, seeded world, and a candidate that cannot survive or
feed at a comparable rate is rejected. A rejection costs no energy and creates
no child.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from cognition.compatibility import (
    CompatibilityReport,
    IncompatibleArchitectures,
    check_compatibility,
)
from cognition.contract import (
    Action,
    ArchitectureError,
    BudgetExceeded,
    CognitiveArchitecture,
    Limits,
    clamp,
)
from cognition.declarative import ReflexArchitecture
from cognition.graph import GraphArchitecture

__all__ = [
    "ARBITERS",
    "CompositeArchitecture",
    "RecombinationResult",
    "AcceptancePolicy",
    "recombine",
    "evaluate_recombination",
]

ARBITERS = ("weighted", "majority", "priority")


# ---------------------------------------------------------------------------
# Cross-type composition
# ---------------------------------------------------------------------------
class CompositeArchitecture(CognitiveArchitecture):
    """Several architectures observe the same world and act through an arbiter.

    This is how two *different* cognitive languages are made to cooperate
    without pretending their internal components are interchangeable. Each sub
    architecture remains independently editable, mutable and serialisable.
    """

    arch_type = "composite"
    description = "Two or more architectures run in parallel and an arbiter reconciles their actions."
    supports_crossover = True
    MAX_SUBS = 4

    def __init__(self, limits: Optional[Limits] = None, subs: Optional[List[Any]] = None, arbiter: str = "weighted") -> None:
        super().__init__(limits)
        self.subs: List[Dict[str, Any]] = []
        self.arbiter = arbiter if arbiter in ARBITERS else "weighted"
        self.errors: List[Dict[str, Any]] = []
        self._last_votes: List[tuple] = []
        for entry in subs or []:
            if isinstance(entry, dict):
                self.add_sub(entry.get("architecture"), entry.get("weight", 1.0), entry.get("label"))
            else:
                self.add_sub(entry)
        self._check_budget()

    # ------------------------------------------------------------- structure
    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "CompositeArchitecture":
        return cls(
            limits=limits,
            subs=[
                {"architecture": GraphArchitecture.starter(limits), "weight": 1.0, "label": "graph"},
                {"architecture": ReflexArchitecture.starter(limits), "weight": 1.0, "label": "reflex"},
            ],
            arbiter="weighted",
        )

    def _check_budget(self) -> None:
        components = self.component_count()
        if components > self.limits.max_components:
            raise BudgetExceeded(
                "composite has %d components (limit %d)" % (components, self.limits.max_components)
            )

    def add_sub(self, architecture, weight: float = 1.0, label: Optional[str] = None) -> None:
        if architecture is None:
            raise ArchitectureError("composite sub-architecture is missing")
        if architecture.arch_type == self.arch_type:
            # flatten nesting instead of stacking arbiters on arbiters
            for entry in architecture.subs:
                self.add_sub(entry["architecture"], entry["weight"], entry.get("label"))
            return
        if len(self.subs) >= self.MAX_SUBS:
            raise BudgetExceeded("composite supports at most %d sub-architectures" % self.MAX_SUBS)
        architecture.bind_limits(self.limits)
        self.subs.append(
            {
                "architecture": architecture,
                "weight": clamp(weight, 0.05, 5.0),
                "label": str(label or architecture.arch_type),
            }
        )

    def remove_sub(self, index: int) -> bool:
        if 0 <= int(index) < len(self.subs) and len(self.subs) > 1:
            self.subs.pop(int(index))
            return True
        return False

    def set_arbiter(self, arbiter: str) -> None:
        if arbiter not in ARBITERS:
            raise ArchitectureError("unknown arbiter %r" % (arbiter,))
        self.arbiter = arbiter

    # ------------------------------------------------------------------- run
    def observe(self, sensors: Dict[str, float]) -> None:
        self._last_sensors = dict(sensors or {})
        for entry in self.subs:
            try:
                entry["architecture"].observe(self._last_sensors)
            except Exception as exc:  # noqa: BLE001 - one broken sub must not stop the composite
                self._note_error(entry, exc)

    def _note_error(self, entry: Dict[str, Any], exc: Exception) -> None:
        self.errors.append({"sub": entry.get("label"), "error": "%s: %s" % (type(exc).__name__, exc)})
        self.errors = self.errors[-8:]

    def decide(self) -> Action:
        self.work_units = 0
        votes: List[tuple] = []
        for index, entry in enumerate(self.subs):
            try:
                action = entry["architecture"].decide()
            except Exception as exc:  # noqa: BLE001
                self._note_error(entry, exc)
                continue
            if isinstance(action, Action):
                votes.append((index, action))
        self._last_votes = votes

        if not votes:
            action = Action.idle()
        elif self.arbiter == "priority":
            action = next((vote for _index, vote in votes if vote.move != (0, 0)), votes[0][1])
        elif self.arbiter == "majority":
            horizontal = 0.0
            vertical = 0.0
            for index, vote in votes:
                weight = float(self.subs[index]["weight"])
                horizontal += weight * vote.move[0]
                vertical += weight * vote.move[1]
            action = Action(
                (
                    1 if horizontal > 0 else (-1 if horizontal < 0 else 0),
                    1 if vertical > 0 else (-1 if vertical < 0 else 0),
                )
            )
        else:  # weighted channel sum
            channels: Dict[str, float] = {}
            for index, vote in votes:
                weight = float(self.subs[index]["weight"])
                source = vote.channel_values or {
                    "move_x": float(vote.move[0]),
                    "move_y": float(vote.move[1]),
                }
                for key, value in source.items():
                    try:
                        channels[str(key)] = channels.get(str(key), 0.0) + weight * float(value)
                    except (TypeError, ValueError):
                        continue
            from cognition.contract import channels_to_action

            action = channels_to_action(channels)

        self.last_action = action
        return action

    # --------------------------------------------------------------- learning
    def learn(self, experience: Dict[str, Any]) -> None:
        try:
            reward = float(experience.get("energy_delta", 0.0) or 0.0)
        except (TypeError, ValueError):
            reward = 0.0
        final = self.last_action
        for index, vote in self._last_votes:
            entry = self.subs[index]
            try:
                entry["architecture"].learn(experience)
            except Exception as exc:  # noqa: BLE001
                self._note_error(entry, exc)
            if final is None or reward == 0.0:
                continue
            aligned = vote.move == final.move and final.move != (0, 0)
            step = 0.02
            if aligned:
                entry["weight"] = clamp(
                    float(entry["weight"]) + (step if reward > 0 else -step), 0.05, 5.0
                )
            elif reward < 0:
                entry["weight"] = clamp(float(entry["weight"]) + step * 0.5, 0.05, 5.0)

    # --------------------------------------------------------------- mutation
    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rng = rng or random
        events: List[Dict[str, Any]] = []
        operations = [
            self._mutate_sub,
            self._mutate_weight,
            self._mutate_arbiter,
            self._mutate_remove_sub,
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

    def _mutate_sub(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if not self.subs:
            return None
        entry = rng.choice(self.subs)
        report = entry["architecture"].mutate(0.2, rng, {"composite": True})
        return {
            "event": "mutate_sub",
            "sub": entry.get("label"),
            "changed": bool((report or {}).get("changed")),
        }

    def _mutate_weight(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if not self.subs:
            return None
        entry = rng.choice(self.subs)
        entry["weight"] = clamp(float(entry["weight"]) + rng.uniform(-0.5, 0.5), 0.05, 5.0)
        return {"event": "arbiter_weight", "sub": entry.get("label"), "weight": entry["weight"]}

    def _mutate_arbiter(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        options = [name for name in ARBITERS if name != self.arbiter]
        self.arbiter = rng.choice(options)
        return {"event": "change_arbiter", "arbiter": self.arbiter}

    def _mutate_remove_sub(self, rng: random.Random) -> Optional[Dict[str, Any]]:
        if len(self.subs) <= 1:
            return None
        index = rng.randrange(len(self.subs))
        label = self.subs[index].get("label")
        if self.remove_sub(index):
            return {"event": "remove_sub", "sub": label}
        return None

    # ---------------------------------------------------------------- exhibit
    def io_profile(self) -> Dict[str, Any]:
        sensors = set()
        channels = set()
        required = set()
        for entry in self.subs:
            profile = entry["architecture"].io_profile()
            sensors |= set(profile.get("sensors") or [])
            channels |= set(profile.get("channels") or [])
            required |= set(profile.get("required_sensors") or [])
        return {
            "arch_type": self.arch_type,
            "sensors": sorted(sensors),
            "channels": sorted(channels),
            "required_sensors": sorted(required),
        }

    def signature_parts(self) -> Dict[str, Any]:
        subs = []
        for entry in self.subs:
            subs.append(json.dumps(entry["architecture"].signature_parts(), sort_keys=True, default=str))
        return {"arch_type": self.arch_type, "arbiter": self.arbiter, "subs": sorted(subs)}

    def component_count(self) -> int:
        return len(self.subs) + sum(entry["architecture"].component_count() for entry in self.subs)

    def connection_count(self) -> int:
        return sum(entry["architecture"].connection_count() for entry in self.subs)

    def describe(self) -> Dict[str, Any]:
        summary = super().describe()
        summary.update(
            {
                "arbiter": self.arbiter,
                "subs": [
                    {
                        "label": entry.get("label"),
                        "arch_type": entry["architecture"].arch_type,
                        "weight": round(float(entry["weight"]), 3),
                    }
                    for entry in self.subs
                ],
                "errors": len(self.errors),
            }
        )
        return summary

    def crossover_with(self, other, rng: Any = None) -> Optional["CompositeArchitecture"]:
        if not isinstance(other, CompositeArchitecture):
            return None
        rng = rng or random
        child = CompositeArchitecture(limits=self.limits, arbiter=rng.choice([self.arbiter, other.arbiter]))
        seen = set()
        for source in (self, other):
            for entry in source.subs:
                key = json.dumps(entry["architecture"].signature_parts(), sort_keys=True, default=str)
                if key in seen:
                    continue
                seen.add(key)
                if len(child.subs) >= child.MAX_SUBS:
                    break
                try:
                    child.add_sub(entry["architecture"].clone(), entry["weight"], entry.get("label"))
                except (ArchitectureError, BudgetExceeded):
                    continue
        child.arch_version = max(self.arch_version, other.arch_version) + 1
        return child

    # ---------------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "arbiter": self.arbiter,
            "subs": [
                {
                    "label": entry.get("label"),
                    "weight": float(entry["weight"]),
                    "architecture": entry["architecture"].to_dict(),
                }
                for entry in self.subs
            ],
            "errors": self.errors[-8:],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "CompositeArchitecture":
        from cognition.registry import architecture_from_dict

        data = data or {}
        composite = cls(limits=limits, arbiter=str(data.get("arbiter", "weighted")))
        for entry in data.get("subs") or []:
            try:
                architecture = architecture_from_dict(entry.get("architecture") or {}, limits=limits)
                composite.add_sub(architecture, entry.get("weight", 1.0), entry.get("label"))
            except (ArchitectureError, BudgetExceeded, KeyError):
                continue
        if not composite.subs:
            raise ArchitectureError("composite architecture has no loadable sub-architecture")
        try:
            composite.arch_version = int(data.get("arch_version", 0))
        except (TypeError, ValueError):
            composite.arch_version = 0
        return composite


# ---------------------------------------------------------------------------
# Recombination pipeline
# ---------------------------------------------------------------------------
@dataclass
class RecombinationResult:
    architecture: CognitiveArchitecture
    report: CompatibilityReport
    method: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "compatibility": self.report.to_dict(),
            "arch_type": self.architecture.arch_type,
        }


@dataclass(frozen=True)
class AcceptancePolicy:
    ticks: int = 20
    seed: int = 0
    min_survival_ratio: float = 0.5
    min_resource_ratio: float = 0.5
    width: int = 20
    height: int = 20
    resources: int = 24

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticks": self.ticks,
            "seed": self.seed,
            "min_survival_ratio": self.min_survival_ratio,
            "min_resource_ratio": self.min_resource_ratio,
        }


def recombine(
    first: CognitiveArchitecture,
    second: CognitiveArchitecture,
    rng: Any = None,
    limits: Optional[Limits] = None,
    available_sensors: Optional[Sequence[str]] = None,
) -> RecombinationResult:
    """Combine two architectures, refusing incompatible pairs."""
    rng = rng or random
    report = check_compatibility(first, second, available_sensors, limits)
    if not report.compatible:
        raise IncompatibleArchitectures(report)

    if report.level == "structural":
        child = first.crossover_with(second, rng)
        if child is not None:
            child.bind_limits(limits or first.limits)
            return RecombinationResult(child, report, "crossover")

    child = CompositeArchitecture(
        limits=limits or first.limits,
        subs=[
            {"architecture": first.clone(), "weight": 1.0, "label": first.arch_type},
            {"architecture": second.clone(), "weight": 1.0, "label": second.arch_type},
        ],
        arbiter=rng.choice(ARBITERS),
    )
    return RecombinationResult(child, report, "composite")


def evaluate_recombination(
    result: RecombinationResult,
    parents: Sequence[CognitiveArchitecture],
    policy: Optional[AcceptancePolicy] = None,
) -> Dict[str, Any]:
    """Run candidate and parents in an identical seeded world before acceptance."""
    from cognition.lab import run_architecture

    policy = policy or AcceptancePolicy()

    def measure(architecture: CognitiveArchitecture) -> Dict[str, Any]:
        return run_architecture(
            lambda: architecture.clone(),
            ticks=policy.ticks,
            seed=policy.seed,
            width=policy.width,
            height=policy.height,
            resources=policy.resources,
        )

    hybrid_metrics = measure(result.architecture)
    parent_metrics = [measure(parent) for parent in parents if parent is not None]
    best_survival = max((metrics["survival_ticks"] for metrics in parent_metrics), default=0)
    best_resources = max((metrics["consumed_resources"] for metrics in parent_metrics), default=0.0)

    survival_ok = hybrid_metrics["survival_ticks"] >= max(1.0, best_survival * policy.min_survival_ratio)
    resources_ok = (
        best_resources <= 0.0
        or hybrid_metrics["consumed_resources"] >= best_resources * policy.min_resource_ratio
    )
    accepted = bool(survival_ok and resources_ok)
    if accepted:
        reason = "accepted"
    elif not survival_ok:
        reason = "candidate survival below %.0f%% of the best parent" % (policy.min_survival_ratio * 100)
    else:
        reason = "candidate resource intake below %.0f%% of the best parent" % (policy.min_resource_ratio * 100)

    return {
        "accepted": accepted,
        "reason": reason,
        "method": result.method,
        "compatibility": result.report.to_dict(),
        "hybrid": hybrid_metrics,
        "parents": parent_metrics,
        "policy": policy.to_dict(),
    }
