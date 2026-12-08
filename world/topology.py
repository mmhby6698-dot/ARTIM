"""World topology (v0.16): torus | bounded | reflective.

Pure geometry. A torus has no edges: leaving the right side re-enters on the
left and every distance uses the minimum image. ``bounded`` is the old clamp
(v0.15 and earlier). ``reflective`` bounces a step that would leave the grid.
Nothing here knows about organisms, scores or behaviour.
"""

from __future__ import annotations

import math
from typing import Dict, Iterator, List, Tuple

__all__ = ["TOPOLOGIES", "Topology", "normalize_topology"]

TOPOLOGIES = ("torus", "bounded", "reflective")


def normalize_topology(mode) -> str:
    text = str(mode or "torus").strip().lower()
    aliases = {"toroidal": "torus", "wrap": "torus", "clamp": "bounded", "closed": "bounded",
               "reflect": "reflective", "bounce": "reflective"}
    text = aliases.get(text, text)
    return text if text in TOPOLOGIES else "torus"


_OFFSET_CACHE: Dict[float, List[Tuple[int, int, float]]] = {}


def _offsets(radius: float) -> List[Tuple[int, int, float]]:
    key = round(float(radius), 6)
    cached = _OFFSET_CACHE.get(key)
    if cached is None:
        r = int(math.floor(max(0.0, float(radius))))
        cached = []
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                dist = math.hypot(dx, dy)
                if dist <= radius + 1e-9:
                    cached.append((dx, dy, dist))
        cached.sort(key=lambda item: (item[2], item[0], item[1]))
        _OFFSET_CACHE[key] = cached
    return cached


class Topology:
    """Geometry of a ``width`` x ``height`` integer grid."""

    __slots__ = ("width", "height", "mode", "wraps")

    def __init__(self, width: int = 50, height: int = 50, mode: str = "torus") -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.mode = normalize_topology(mode)
        self.wraps = self.mode == "torus"

    # ----------------------------------------------------------- positions
    def normalize(self, x, y) -> Tuple[int, int]:
        x, y = int(x), int(y)
        if self.wraps:
            return x % self.width, y % self.height
        return max(0, min(x, self.width - 1)), max(0, min(y, self.height - 1))

    def normalize_pos(self, pos) -> Tuple[int, int]:
        return self.normalize(pos[0], pos[1])

    def step(self, x, y, dx, dy) -> Tuple[int, int, bool]:
        """Move one step. Returns (x, y, touched_edge)."""
        tx, ty = int(x) + int(dx), int(y) + int(dy)
        if self.wraps:
            return tx % self.width, ty % self.height, False
        if self.mode == "reflective":
            hit = False
            if tx < 0:
                tx, hit = -tx, True
            elif tx > self.width - 1:
                tx, hit = 2 * (self.width - 1) - tx, True
            if ty < 0:
                ty, hit = -ty, True
            elif ty > self.height - 1:
                ty, hit = 2 * (self.height - 1) - ty, True
            cx, cy = max(0, min(tx, self.width - 1)), max(0, min(ty, self.height - 1))
            return cx, cy, hit
        cx, cy = max(0, min(tx, self.width - 1)), max(0, min(ty, self.height - 1))
        return cx, cy, (cx, cy) != (tx, ty)

    # ------------------------------------------------------------ geometry
    def delta(self, ax, ay, bx, by) -> Tuple[float, float]:
        """Vector from a to b (minimum image on a torus)."""
        dx, dy = bx - ax, by - ay
        if self.wraps:
            w, h = self.width, self.height
            if dx > w / 2.0:
                dx -= w
            elif dx < -w / 2.0:
                dx += w
            if dy > h / 2.0:
                dy -= h
            elif dy < -h / 2.0:
                dy += h
        return dx, dy

    def distance(self, a, b) -> float:
        dx, dy = self.delta(a[0], a[1], b[0], b[1])
        return math.hypot(dx, dy)

    def manhattan(self, a, b) -> float:
        dx, dy = self.delta(a[0], a[1], b[0], b[1])
        return abs(dx) + abs(dy)

    def direction(self, ax, ay, bx, by) -> Tuple[float, float]:
        """Unit-sign direction (-1/0/1 per axis) from a toward b."""
        dx, dy = self.delta(ax, ay, bx, by)
        return (0.0 if dx == 0 else (1.0 if dx > 0 else -1.0), 0.0 if dy == 0 else (1.0 if dy > 0 else -1.0))

    def cells_within(self, x, y, radius) -> Iterator[Tuple[Tuple[int, int], float]]:
        """Distinct cells within ``radius`` of (x, y), nearest first."""
        x, y = int(x), int(y)
        w, h = self.width, self.height
        small = self.wraps and (2 * int(radius) + 1 > min(w, h))
        seen = set() if small else None
        for ox, oy, dist in _offsets(radius):
            cx, cy = x + ox, y + oy
            if self.wraps:
                cx %= w
                cy %= h
                if seen is not None:
                    if (cx, cy) in seen:
                        continue
                    seen.add((cx, cy))
            elif cx < 0 or cy < 0 or cx >= w or cy >= h:
                continue
            yield (cx, cy), dist

    def edge_distance(self, x, y) -> int:
        """Cells to the nearest *former* border (a torus has none; observation only)."""
        return int(min(x, self.width - 1 - x, y, self.height - 1 - y))

    def to_dict(self) -> Dict[str, object]:
        return {"width": self.width, "height": self.height, "mode": self.mode}
