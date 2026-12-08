"""Selection helpers for evolution v0.9.

* ``adapt_mutation_rate`` - self-adaptive, heritable mutation rate (log-normal
  step, as in evolution strategies): ``rate' = rate * exp(tau * N(0, 1))``,
  clamped to ``[low, high]``.
* ``fitness_of`` - a survival-independent fitness: lifetime energy gained from
  food plus a bonus per offspring. Two organisms that both die can still be
  told apart, which is what gives selection a gradient in a harsh world.
* ``HallOfFame`` - bounded elite archive, at most one entry per species
  (niche protection: one strong species cannot evict every other niche), with
  tournament selection over the entries.

Everything takes an explicit ``random.Random`` so runs are reproducible.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

__all__ = ["adapt_mutation_rate", "fitness_of", "HallOfFame", "tournament"]


def adapt_mutation_rate(rate: float, rng, tau: float = 0.2, low: float = 0.02, high: float = 0.8) -> float:
    low = max(0.0, float(low))
    high = max(low, float(high))
    rate = min(high, max(low, float(rate)))
    if tau <= 0:
        return rate
    return round(min(high, max(low, rate * math.exp(float(tau) * rng.gauss(0.0, 1.0)))), 5)


def fitness_of(organism: Any, offspring_bonus: float = 50.0) -> float:
    gained = float(getattr(organism, "energy_gained", 0.0) or 0.0)
    offspring = int(getattr(organism, "offspring", 0) or 0)
    return round(gained + float(offspring_bonus) * offspring, 3)


def tournament(items: List[Any], rng, size: int, key) -> Optional[Any]:
    """Pick ``size`` random items (with replacement) and return the best by ``key``."""
    if not items:
        return None
    size = max(1, int(size))
    contenders = [items[rng.randrange(len(items))] for _ in range(size)]
    return max(contenders, key=key)


class HallOfFame:
    """Best individual ever seen per species, bounded to ``limit`` species."""

    def __init__(self, limit: int = 30) -> None:
        self.limit = max(1, int(limit))
        self.entries: Dict[str, Dict[str, Any]] = {}

    def consider(self, organism: Any, fitness: float, tick: int = 0) -> bool:
        signature = organism.species_signature
        current = self.entries.get(signature)
        if current is not None and current["fitness"] >= fitness:
            return False
        if current is None and len(self.entries) >= self.limit:
            worst = min(self.entries.values(), key=lambda entry: entry["fitness"])
            if worst["fitness"] >= fitness:
                return False
            self.entries.pop(worst["signature"], None)
        self.entries[signature] = {
            "signature": signature,
            "arch_type": organism.arch_type,
            "fitness": float(fitness),
            "generation": int(getattr(organism, "generation", 1)),
            "mutation_rate": getattr(organism, "mutation_rate", None),
            "organism_id": organism.id,
            "tick": int(tick),
            "architecture": organism.cognition.to_dict(),
        }
        return True

    def get(self, signature: str) -> Optional[Dict[str, Any]]:
        return self.entries.get(signature)

    def best(self) -> Optional[Dict[str, Any]]:
        if not self.entries:
            return None
        return max(self.entries.values(), key=lambda entry: entry["fitness"])

    def ranked(self) -> List[Dict[str, Any]]:
        return sorted(self.entries.values(), key=lambda entry: entry["fitness"], reverse=True)

    def __len__(self) -> int:
        return len(self.entries)

    def summary(self, limit: int = 5) -> List[Dict[str, Any]]:
        return [
            {key: entry[key] for key in ("signature", "arch_type", "fitness", "generation", "mutation_rate")}
            for entry in self.ranked()[:limit]
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {"limit": self.limit, "entries": self.entries}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limit: Optional[int] = None) -> "HallOfFame":
        data = data or {}
        hof = cls(limit=limit or data.get("limit", 30))
        entries = data.get("entries")
        if isinstance(entries, dict):
            for signature, entry in entries.items():
                if isinstance(entry, dict) and "architecture" in entry and "fitness" in entry:
                    hof.entries[signature] = entry
        return hof
