"""Richer world physics (v0.13) — terrain, resource kinds, day cycle, contact.

Everything here is *physics*: energy moves, drains, or appears according to
local rules. Nothing scores an organism as "good" or "bad". Open-mode brains
may sense these channels; evolution is free to ignore them.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "TERRAIN_PLAIN",
    "TERRAIN_FERTILE",
    "TERRAIN_BARREN",
    "TERRAIN_HAZARD",
    "TERRAIN_NAMES",
    "RESOURCE_KINDS",
    "DEFAULT_RESOURCE_TABLE",
    "generate_terrain",
    "terrain_at",
    "pick_resource_kind",
    "day_phase",
    "night_factor",
    "contact_transfer",
]

TERRAIN_PLAIN = 0
TERRAIN_FERTILE = 1
TERRAIN_BARREN = 2
TERRAIN_HAZARD = 3
TERRAIN_NAMES = ("plain", "fertile", "barren", "hazard")

# energy_per_unit is added to the eater *per unit collected* (toxic is negative).
DEFAULT_RESOURCE_TABLE: Dict[str, Dict[str, Any]] = {
    "food": {"energy_per_unit": 3.0, "weight": 0.65, "color": "#2ecc71"},
    "rich": {"energy_per_unit": 9.0, "weight": 0.20, "color": "#f1c40f"},
    "toxic": {"energy_per_unit": -5.0, "weight": 0.15, "color": "#9b59b6"},
}
RESOURCE_KINDS = tuple(DEFAULT_RESOURCE_TABLE)


def generate_terrain(width: int, height: int, rng, blob_count: int = 8) -> List[List[int]]:
    """Soft random blobs of fertile / barren / hazard on a plain background."""
    width = max(1, int(width))
    height = max(1, int(height))
    grid = [[TERRAIN_PLAIN for _ in range(width)] for _ in range(height)]
    kinds = (TERRAIN_FERTILE, TERRAIN_FERTILE, TERRAIN_BARREN, TERRAIN_HAZARD)
    for _ in range(max(0, int(blob_count))):
        kind = rng.choice(kinds)
        cx = rng.randint(0, width - 1)
        cy = rng.randint(0, height - 1)
        radius = rng.randint(3, max(3, min(width, height) // 5))
        for y in range(max(0, cy - radius), min(height, cy + radius + 1)):
            for x in range(max(0, cx - radius), min(width, cx + radius + 1)):
                if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= radius * radius:
                    grid[y][x] = kind
    return grid


def terrain_at(grid: Optional[Sequence[Sequence[int]]], x: int, y: int) -> int:
    if not grid:
        return TERRAIN_PLAIN
    try:
        return int(grid[int(y)][int(x)])
    except (IndexError, TypeError, ValueError):
        return TERRAIN_PLAIN


def pick_resource_kind(rng, table: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
    table = table or DEFAULT_RESOURCE_TABLE
    names = list(table)
    weights = [max(0.0, float(table[name].get("weight", 1.0))) for name in names]
    total = sum(weights) or 1.0
    pick = rng.random() * total
    running = 0.0
    for name, weight in zip(names, weights):
        running += weight
        if pick <= running:
            return name
    return names[-1]


def day_phase(tick: int, day_length: int) -> float:
    length = max(1, int(day_length))
    return (int(tick) % length) / float(length)


def night_factor(phase: float) -> float:
    """0 at noon-ish, 1 at midnight-ish (phase 0 = dawn)."""
    # phase 0..1 → night strongest around 0.0/1.0, day around 0.5
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * float(phase))


def contact_transfer(energy_a: float, energy_b: float, ratio: float = 1.25, steal: float = 4.0,
                     fraction: float = 0.08) -> Tuple[float, float]:
    """Symmetric contact rule: the clearly stronger side takes a little energy.

    Returns (delta_a, delta_b) to apply. No-op when energies are close.
    """
    try:
        ea, eb = float(energy_a), float(energy_b)
    except (TypeError, ValueError):
        return 0.0, 0.0
    ratio = max(1.01, float(ratio))
    steal = max(0.0, float(steal))
    fraction = max(0.0, float(fraction))
    if ea >= eb * ratio and ea > eb:
        amount = min(steal, fraction * (ea - eb), max(0.0, eb - 1.0))
        return amount, -amount
    if eb >= ea * ratio and eb > ea:
        amount = min(steal, fraction * (eb - ea), max(0.0, ea - 1.0))
        return -amount, amount
    return 0.0, 0.0
