"""Registry of cognitive architecture *types*.

The world never imports a concrete architecture. It asks this registry for
"whatever the organism says it is". New architectures (including ones written
by a future organism/plugin) become available by calling
``register_architecture``; no engine change is required.
"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Type

from cognition.contract import ArchitectureError, CognitiveArchitecture, Limits

__all__ = [
    "UnknownArchitecture",
    "register_architecture",
    "architecture_types",
    "available_architectures",
    "create_architecture",
    "create_default",
    "architecture_from_dict",
]


class UnknownArchitecture(ArchitectureError):
    """The requested architecture type was never registered."""

    def __init__(self, arch_type: str, available: Optional[List[str]] = None) -> None:
        self.arch_type = arch_type
        self.available = available or []
        super().__init__(
            "unknown architecture type %r (available: %s)" % (arch_type, ", ".join(self.available) or "none")
        )


_REGISTRY: Dict[str, Type[CognitiveArchitecture]] = {}


def register_architecture(cls: Type[CognitiveArchitecture]) -> Type[CognitiveArchitecture]:
    """Register an architecture class under its ``arch_type``."""
    if not inspect.isclass(cls) or not issubclass(cls, CognitiveArchitecture):
        raise TypeError("register_architecture expects a CognitiveArchitecture subclass")
    arch_type = getattr(cls, "arch_type", "")
    if not arch_type or arch_type == "abstract":
        raise ValueError("architecture class must define a concrete arch_type")
    _REGISTRY[str(arch_type)] = cls
    return cls


def architecture_types() -> List[str]:
    return sorted(_REGISTRY)


def available_architectures() -> Dict[str, Dict[str, str]]:
    return {
        name: {
            "description": (cls.description or "").strip(),
            "module": cls.__module__,
            "class": cls.__name__,
        }
        for name, cls in sorted(_REGISTRY.items())
    }


def create_architecture(arch_type: str = "graph", limits: Optional[Limits] = None, **kwargs: Any) -> CognitiveArchitecture:
    """Create a new organism architecture of ``arch_type``.

    Without extra arguments the type's ``starter`` is used, so the result is a
    usable starting point rather than an empty shell.
    """
    cls = _REGISTRY.get(str(arch_type))
    if cls is None:
        raise UnknownArchitecture(str(arch_type), architecture_types())
    if kwargs:
        return cls(limits=limits, **kwargs)
    return cls.starter(limits=limits)


def create_default(limits: Optional[Limits] = None) -> CognitiveArchitecture:
    """The inherited v0.1 architecture, preserved for compatibility."""
    return create_architecture("graph", limits=limits)


def architecture_from_dict(data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> CognitiveArchitecture:
    """Deserialize an architecture using the type recorded in its own data.

    v0.1 saves contain no ``arch_type`` at all; they are graph architectures and
    load without migration.
    """
    if not data:
        return create_default(limits=limits)
    if not isinstance(data, dict):
        raise ArchitectureError("architecture data must be a mapping")
    arch_type = str(data.get("arch_type") or data.get("type") or "graph")
    cls = _REGISTRY.get(arch_type)
    if cls is None:
        raise UnknownArchitecture(arch_type, architecture_types())
    return cls.from_dict(data, limits=limits)


# Built-in architectures register themselves here. Importing custom plugin
# modules that call ``register_architecture`` is enough to extend the system.
from cognition.graph import GraphArchitecture  # noqa: E402
from cognition.declarative import (  # noqa: E402
    ReflexArchitecture,
    RuleTableArchitecture,
    StateMachineArchitecture,
)
from cognition.hybrid import CompositeArchitecture  # noqa: E402
from cognition.planning import PlanningArchitecture  # noqa: E402,F401 - registers itself
from cognition.rule_learning import AdaptiveArchitecture  # noqa: E402,F401 - registers itself

register_architecture(GraphArchitecture)
register_architecture(RuleTableArchitecture)
register_architecture(StateMachineArchitecture)
register_architecture(ReflexArchitecture)
register_architecture(CompositeArchitecture)
from cognition.open_net import OpenNetArchitecture  # noqa: E402,F401 - registers itself (v0.11)
