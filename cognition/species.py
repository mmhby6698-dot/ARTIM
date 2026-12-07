"""Species tracking for cognitive architectures (v0.3).

A species is a coarse structural identity, not a precise weight vector: small
weight drift stays inside a species, while changing components, memory
structure, decision/learning mechanism or rule topology creates a new one.
Extinct species keep a sample architecture so they can be restored later.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Optional

__all__ = ["species_signature", "SpeciesRegistry"]


def species_signature(architecture: Any) -> str:
    """Stable short signature for an architecture's design."""
    try:
        parts = architecture.signature_parts()
    except (AttributeError, TypeError, ValueError):
        parts = {"arch_type": getattr(architecture, "arch_type", "unknown")}
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]
    return "%s:%s" % (getattr(architecture, "arch_type", "unknown"), digest)


class SpeciesRegistry:
    def __init__(self, limit: int = 200) -> None:
        self.limit = max(1, int(limit))
        self.species: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------ update
    def observe(self, architecture: Any, tick: int = 0) -> str:
        signature = species_signature(architecture)
        record = self.species.get(signature)
        if record is None:
            record = {
                "signature": signature,
                "arch_type": getattr(architecture, "arch_type", "unknown"),
                "first_seen": int(tick),
                "last_seen": int(tick),
                "peak": 0,
                "population": 0,
                "extinct": False,
                "label": "%s-%d" % (getattr(architecture, "arch_type", "unknown"), len(self.species) + 1),
                "sample": architecture.to_dict(),
            }
            self.species[signature] = record
            self._enforce_limit()
        else:
            record["last_seen"] = int(tick)
        return signature

    def refresh(self, organisms: Iterable[Any], tick: int = 0) -> List[str]:
        """Recount live populations; return signatures that just went extinct."""
        counts: Dict[str, int] = {}
        samples: Dict[str, Any] = {}
        for organism in organisms:
            if not getattr(organism, "alive", False):
                continue
            try:
                signature = self.observe(organism.cognition, tick)
            except (AttributeError, TypeError, ValueError):
                continue
            counts[signature] = counts.get(signature, 0) + 1
            samples[signature] = organism.cognition

        newly_extinct: List[str] = []
        for signature, record in self.species.items():
            population = counts.get(signature, 0)
            record["population"] = population
            if population > 0:
                record["extinct"] = False
                record["peak"] = max(int(record.get("peak", 0)), population)
                if signature in samples and len(record.get("sample") or {}) == 0:
                    record["sample"] = samples[signature].to_dict()
            elif not record.get("extinct", False):
                record["extinct"] = True
                newly_extinct.append(signature)
        return newly_extinct

    def _enforce_limit(self) -> None:
        if len(self.species) <= self.limit:
            return
        # drop the oldest extinct records first; their disk archive keeps history
        extinct = sorted(
            (record for record in self.species.values() if record.get("extinct")),
            key=lambda record: record.get("last_seen", 0),
        )
        for record in extinct:
            if len(self.species) <= self.limit:
                break
            self.species.pop(record["signature"], None)

    # ----------------------------------------------------------------- queries
    def alive(self) -> List[Dict[str, Any]]:
        return [record for record in self.species.values() if record.get("population", 0) > 0]

    def extinct(self) -> List[Dict[str, Any]]:
        return [record for record in self.species.values() if record.get("extinct") and record.get("sample")]

    def get(self, signature: str) -> Optional[Dict[str, Any]]:
        return self.species.get(signature)

    def diversity(self) -> float:
        """Normalised Shannon index over live species (0 = one species)."""
        counts = [int(record.get("population", 0)) for record in self.species.values() if record.get("population", 0) > 0]
        total = sum(counts)
        if total <= 0 or len(counts) <= 1:
            return 0.0
        entropy = -sum((count / total) * math.log(count / total) for count in counts)
        return round(entropy / math.log(len(counts)), 4)

    def sample(self, signature: str, limits=None):
        """Return a fresh architecture instance from a stored species sample."""
        from cognition.registry import architecture_from_dict

        record = self.species.get(signature)
        if not record or not record.get("sample"):
            raise KeyError("species %r has no stored sample" % signature)
        return architecture_from_dict(record["sample"], limits=limits)

    # ---------------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {"limit": self.limit, "species": self.species}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SpeciesRegistry":
        data = data or {}
        registry = cls(limit=data.get("limit", 200))
        species = data.get("species")
        if isinstance(species, dict):
            for signature, record in species.items():
                if isinstance(record, dict) and "signature" in record:
                    registry.species[signature] = record
        return registry
