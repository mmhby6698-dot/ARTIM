"""BazoSho v0.2 - the minimal, implementation-independent cognitive contract.

The world engine, the execution engine and the god mode panel may depend on
this module and on nothing else about cognition. It defines exactly four
things and deliberately refuses to define a fifth:

* how an organism RECEIVES an observation  -> ``observe(sensors)``
* how an organism PRESENTS an action       -> ``decide() -> Action``
* how an organism REPORTS resource usage   -> ``resource_usage()``
* how an organism is serialised            -> ``to_dict`` / ``from_dict``

It does *not* define nodes, edges, rules, states, weights, a learning
algorithm or a decision procedure. Those live in concrete architectures
(``cognition.graph``, ``cognition.declarative``, or anything a future
organism/plugin registers). A cognitively empty organism is legal: its
architecture simply always returns an idle ``Action``.
"""

from __future__ import annotations

import abc
import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

__all__ = [
    "Limits",
    "Action",
    "ArchitectureError",
    "BudgetExceeded",
    "CognitiveArchitecture",
    "clamp",
    "sign",
    "step_from_value",
    "channels_to_action",
]


class ArchitectureError(Exception):
    """Base error for anything an architecture may raise."""


class BudgetExceeded(ArchitectureError):
    """Raised when an architecture exceeds its structural or step budget."""


def clamp(value: Any, low: float, high: float) -> float:
    """Clamp ``value`` into ``[low, high]`` without trusting it."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(low)
    if number != number:  # NaN
        return float(low)
    return float(max(low, min(high, number)))


def sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def step_from_value(value: float, threshold: float = 0.5, method: str = "threshold") -> int:
    """Turn a continuous channel value into a discrete movement step.

    ``threshold`` reproduces the v0.1 comparison exactly (strictly greater /
    strictly smaller), which keeps inherited behaviour unchanged.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0
    threshold = abs(float(threshold))
    if method == "sign":
        return 1 if value >= threshold else (-1 if value <= -threshold else 0)
    return 1 if value > threshold else (-1 if value < -threshold else 0)


def channels_to_action(
    channels: Dict[str, float],
    threshold: float = 0.5,
    method: str = "threshold",
) -> Action:
    """Convert motor channel values into the contract ``Action``."""
    safe = {str(k): clamp(v, -1e9, 1e9) for k, v in (channels or {}).items()}
    dx = step_from_value(safe.get("move_x", 0.0), threshold, method)
    dy = step_from_value(safe.get("move_y", 0.0), threshold, method)
    rest = safe.get("rest", 0.0) > threshold
    interact = "eat" if safe.get("interact", 0.0) > threshold else None
    return Action((dx, dy), interact=interact, rest=rest, channel_values=safe)


@dataclass(frozen=True)
class Limits:
    """Hard resource budgets enforced by the simulation, not by the organism."""

    max_components: int = 64
    max_connections: int = 256
    max_steps: int = 256
    max_memory_capacity: int = 256
    max_expression_length: int = 500
    max_expression_depth: int = 32
    max_history: int = 64

    @classmethod
    def from_config(cls, config: Optional[Dict[str, Any]] = None) -> "Limits":
        cfg = config or {}

        def as_int(key: str, default: int, minimum: int = 1) -> int:
            try:
                return max(minimum, int(cfg.get(key, default)))
            except (TypeError, ValueError):
                return default

        return cls(
            max_components=as_int("max_components", 64),
            max_connections=as_int("max_connections", 256),
            max_steps=as_int("max_steps_per_tick", 256),
            max_memory_capacity=as_int("max_memory_capacity", 256),
            max_expression_length=as_int("max_expression_length", 500, 8),
            max_expression_depth=as_int("max_expression_depth", 32, 1),
            max_history=as_int("architecture_history_limit", 64),
        )

    def to_dict(self) -> Dict[str, int]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Action:
    """What an organism presents to the world. The world decides what it means."""

    move: Tuple[int, int] = (0, 0)
    interact: Optional[str] = None
    rest: bool = False
    channel_values: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            mx, my = int(self.move[0]), int(self.move[1])
        except (TypeError, ValueError, IndexError):
            mx, my = 0, 0
        object.__setattr__(self, "move", (max(-1, min(1, mx)), max(-1, min(1, my))))
        object.__setattr__(self, "channel_values", dict(self.channel_values or {}))

    @classmethod
    def idle(cls) -> "Action":
        return cls((0, 0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "move": list(self.move),
            "interact": self.interact,
            "rest": bool(self.rest),
            "channels": {str(k): float(v) for k, v in self.channel_values.items()},
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Action":
        data = data or {}
        move = data.get("move") or (0, 0)
        try:
            move = (int(move[0]), int(move[1]))
        except (TypeError, ValueError, IndexError):
            move = (0, 0)
        return cls(
            move=move,
            interact=data.get("interact"),
            rest=bool(data.get("rest", False)),
            channel_values=data.get("channels") or {},
        )


class CognitiveArchitecture(abc.ABC):
    """The only cognitive interface the world may rely on.

    Subclasses must implement ``observe``, ``decide``, ``describe``,
    ``to_dict`` and ``from_dict``. Everything else has a safe default so an
    extremely simple architecture only needs a handful of lines.
    """

    arch_type: str = "abstract"
    description: str = ""
    supports_crossover: bool = False

    def __init__(self, limits: Optional[Limits] = None) -> None:
        self.limits = limits or Limits()
        self.arch_version = 0
        self.work_units = 0
        self.last_action: Optional[Action] = None
        self._last_sensors: Dict[str, float] = {}

    # ------------------------------------------------------------------ core
    @abc.abstractmethod
    def observe(self, sensors: Dict[str, float]) -> None:
        """Receive the current numeric observation from the world."""

    @abc.abstractmethod
    def decide(self) -> Action:
        """Present an action, possibly using the last observation."""

    # -------------------------------------------------------------- optional
    def learn(self, experience: Dict[str, Any]) -> None:
        """Optional learning hook. Architectures without learning ignore it."""

    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Return a mutation report. Stateless architectures never change."""
        return {"changed": False, "events": [], "arch_type": self.arch_type}

    def reset(self) -> None:
        """Clear internal activation state, keeping structure and parameters."""
        self._last_sensors = {}
        self.last_action = None
        self.work_units = 0

    # ------------------------------------------------------------- resources
    def bind_limits(self, limits: Optional[Limits]) -> None:
        if limits is not None:
            self.limits = limits

    def consume_step(self, amount: int = 1) -> None:
        self.work_units += int(amount)
        if self.work_units > self.limits.max_steps:
            raise BudgetExceeded(
                "architecture exceeded max_steps (%d) in one tick" % self.limits.max_steps
            )

    def component_count(self) -> int:
        return 0

    def connection_count(self) -> int:
        return 0

    def resource_usage(self) -> Dict[str, Any]:
        try:
            serialized = len(json.dumps(self.to_dict(), ensure_ascii=False).encode("utf-8"))
        except (TypeError, ValueError):
            serialized = -1
        return {
            "components": self.component_count(),
            "connections": self.connection_count(),
            "serialized_bytes": serialized,
            "work_units": self.work_units,
        }

    # ------------------------------------------------------------ structure
    def describe(self) -> Dict[str, Any]:
        usage = self.resource_usage()
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "components": usage["components"],
            "connections": usage["connections"],
            "serialized_bytes": usage["serialized_bytes"],
            "limits": self.limits.to_dict(),
        }

    @abc.abstractmethod
    def to_dict(self) -> Dict[str, Any]:
        """Serialise the *whole* architecture, never a shared reference."""

    @classmethod
    @abc.abstractmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "CognitiveArchitecture":
        """Rebuild an architecture from its own serialised form."""

    # ---------------------------------------------------------------- helper
    # ------------------------------------------------------------- evolution
    def io_profile(self) -> Dict[str, Any]:
        """Declare sensors consumed and motor channels produced.

        ``None`` means "not declared" and is treated permissively by the
        compatibility checker. Declaring an empty channel list is a real
        statement: this architecture cannot act.
        """
        return {
            "arch_type": self.arch_type,
            "sensors": None,
            "channels": None,
            "required_sensors": [],
        }

    def signature_parts(self) -> Dict[str, Any]:
        """Coarse structural identity used for species tracking.

        Implementations should describe *structure and mechanism*, not the
        precise weight values, so that descendants of one design stay in the
        same species until the design itself changes.
        """
        return {"arch_type": self.arch_type}

    def crossover_with(self, other, rng=None):
        """Return a child of two same-type parents, or ``None`` if unsupported."""
        return None

    def clone(self) -> "CognitiveArchitecture":
        clone = type(self).from_dict(self.to_dict(), limits=self.limits)
        clone.arch_version = self.arch_version
        return clone

    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "CognitiveArchitecture":
        """A usable starting point for a brand new organism of this type."""
        return cls(limits=limits)
