"""Compatibility detection before combining cognitive architectures.

v0.3 forbids random gluing of incompatible parts. Two architectures may only be
combined when:

* they can both produce world actions (declared channels are not empty), and
* every sensor they declare as required exists in the world's sensor set, and
* the resulting composite stays inside the structural budget.

Same-type parents with crossover support are recombined structurally; different
types are adapted through a composite arbiter (see ``cognition.hybrid``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from cognition.contract import ArchitectureError, Limits

__all__ = [
    "CompatibilityReport",
    "IncompatibleArchitectures",
    "check_compatibility",
    "paired_summary",
]


@dataclass(frozen=True)
class CompatibilityReport:
    compatible: bool
    level: str  # "structural" | "compositional" | "incompatible"
    reasons: Tuple[str, ...] = ()
    shared_sensors: Tuple[str, ...] = ()
    shared_channels: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compatible": self.compatible,
            "level": self.level,
            "reasons": list(self.reasons),
            "shared_sensors": list(self.shared_sensors),
            "shared_channels": list(self.shared_channels),
        }

    def summary(self) -> str:
        if self.compatible:
            return "%s (%s)" % (self.level, ", ".join(self.shared_channels) or "no shared channels")
        return "incompatible: " + "; ".join(self.reasons)


class IncompatibleArchitectures(ArchitectureError):
    def __init__(self, report: CompatibilityReport) -> None:
        self.report = report
        super().__init__(report.summary())


def _declared(value: Optional[Iterable[str]]) -> Optional[set]:
    if value is None:
        return None
    return {str(item) for item in value}


def check_compatibility(
    first: Any,
    second: Any,
    available_sensors: Optional[Sequence[str]] = None,
    limits: Optional[Limits] = None,
) -> CompatibilityReport:
    """Decide whether two architectures may be combined, and how."""
    limits = limits or Limits()
    reasons = []
    if first is None or second is None:
        reasons.append("one parent has no architecture")

    first_profile = first.io_profile() if first is not None else {}
    second_profile = second.io_profile() if second is not None else {}

    channels_first = _declared(first_profile.get("channels"))
    channels_second = _declared(second_profile.get("channels"))
    if channels_first is not None and not channels_first:
        reasons.append("first architecture declares no motor channel")
    if channels_second is not None and not channels_second:
        reasons.append("second architecture declares no motor channel")

    required = (_declared(first_profile.get("required_sensors")) or set()) | (
        _declared(second_profile.get("required_sensors")) or set()
    )
    if available_sensors is not None:
        missing = sorted(required - {str(item) for item in available_sensors})
        if missing:
            reasons.append("required sensors unavailable: %s" % ", ".join(missing))

    same_type = first is not None and second is not None and first.arch_type == second.arch_type
    structural_possible = same_type and bool(getattr(first, "supports_crossover", False))

    if reasons:
        level = "incompatible"
    elif structural_possible:
        level = "structural"
    else:
        level = "compositional"
        total_components = first.component_count() + second.component_count()
        if total_components > limits.max_components:
            reasons.append(
                "combined components (%d) exceed the budget (%d)"
                % (total_components, limits.max_components)
            )
            level = "incompatible"

    sensors_first = _declared(first_profile.get("sensors")) or set()
    sensors_second = _declared(second_profile.get("sensors")) or set()
    return CompatibilityReport(
        compatible=level != "incompatible",
        level=level,
        reasons=tuple(reasons),
        shared_sensors=tuple(sorted(sensors_first & sensors_second)),
        shared_channels=tuple(sorted((channels_first or set()) & (channels_second or set()))),
    )


def paired_summary(first: Any, second: Any) -> str:
    return "%s × %s" % (getattr(first, "arch_type", "?"), getattr(second, "arch_type", "?"))
