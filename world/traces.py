"""Ground marks / pheromone-like traces (v0.15).

Pure physics: a cell can hold a decaying numeric mark that nearby organisms
sense. Leaving a mark may cost energy (configured by the engine). Nothing here
scores accuracy, novelty or fitness.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from world.physics import Physics
from world.topology import Topology

__all__ = ["TraceField"]


class TraceField:
    """Sparse decaying marks on the grid."""

    def __init__(
        self,
        sense_radius: float = 5.0,
        default_duration: int = 40,
        decay: float = 0.97,
        log_limit: int = 200,
    ) -> None:
        self.sense_radius = max(0.0, float(sense_radius))
        self.default_duration = max(1, int(default_duration))
        self.decay = min(1.0, max(0.0, float(decay)))
        self.log_limit = max(10, int(log_limit))
        # (x, y) -> {value, strength, expires, source_id, born}
        self.marks: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.log: List[Dict[str, Any]] = []
        # v0.16: world geometry (attached by the engine; None = legacy plane)
        self.topology: Optional[Topology] = None

    def deposit(
        self,
        x: int,
        y: int,
        value: float,
        tick: int,
        source_id: Optional[str] = None,
        duration: Optional[int] = None,
    ) -> Dict[str, Any]:
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        value = max(-1.0, min(1.0, value))
        duration = self.default_duration if duration is None else max(1, int(duration))
        key = (int(x), int(y))
        prev = self.marks.get(key)
        strength = abs(value)
        if prev is not None:
            # blend with residual mark (physics of overlapping scent)
            old = float(prev.get("value", 0.0) or 0.0)
            value = max(-1.0, min(1.0, 0.55 * old + 0.45 * value))
            strength = abs(value)
        mark = {
            "x": key[0],
            "y": key[1],
            "value": value,
            "strength": strength,
            "born": int(tick),
            "expires": int(tick) + duration,
            "source_id": source_id,
        }
        self.marks[key] = mark
        entry = dict(mark)
        entry["tick"] = int(tick)
        self.log.append(entry)
        if len(self.log) > self.log_limit:
            del self.log[: len(self.log) - self.log_limit]
        return mark

    def tick(self, current_tick: int) -> None:
        current = int(current_tick)
        alive = {}
        for key, mark in self.marks.items():
            if int(mark.get("expires", 0)) <= current:
                continue
            value = float(mark.get("value", 0.0) or 0.0) * self.decay
            if abs(value) < 1e-4:
                continue
            mark = dict(mark)
            mark["value"] = value
            mark["strength"] = abs(value)
            alive[key] = mark
        self.marks = alive

    def sense_at(self, x: int, y: int, radius: Optional[float] = None) -> Dict[str, float]:
        radius = self.sense_radius if radius is None else max(0.0, float(radius))
        nearest = None
        nearest_dist = 1e9
        here_value = 0.0
        here_strength = 0.0
        topo = self.topology
        if topo is not None:
            marks = self.marks
            candidates = []
            for cell, dist in topo.cells_within(x, y, radius):
                mark = marks.get(cell)
                if mark is not None:
                    candidates.append((cell, mark, dist))
        else:
            candidates = [
                ((mx, my), mark, Physics.distance((x, y), (mx, my))) for (mx, my), mark in self.marks.items()
            ]
        for (mx, my), mark, dist in candidates:
            if dist > radius:
                continue
            strength = float(mark.get("strength", 0.0) or 0.0)
            rank = dist - 0.01 * strength
            if rank < nearest_dist:
                nearest_dist = dist
                nearest = mark
            if dist < 0.5:
                here_value = float(mark.get("value", 0.0) or 0.0)
                here_strength = strength
        if nearest is None:
            return {
                "mark_value": 0.0,
                "mark_strength": 0.0,
                "mark_dx": 0.0,
                "mark_dy": 0.0,
                "mark_dist": 1.0,
                "mark_here": 0.0,
                "mark_here_value": 0.0,
            }
        mx, my = int(nearest["x"]), int(nearest["y"])
        if topo is not None:
            dx, dy = topo.direction(x, y, mx, my)
        else:
            dx = 0.0 if mx == x else (1.0 if mx > x else -1.0)
            dy = 0.0 if my == y else (1.0 if my > y else -1.0)
        return {
            "mark_value": float(nearest.get("value", 0.0) or 0.0),
            "mark_strength": float(nearest.get("strength", 0.0) or 0.0),
            "mark_dx": dx,
            "mark_dy": dy,
            "mark_dist": 0.0 if nearest_dist >= 1e8 else min(1.0, float(nearest_dist) / max(1.0, radius or 1.0)),
            "mark_here": here_strength,
            "mark_here_value": here_value,
        }

    def recent(self, limit: int = 40) -> List[Dict[str, Any]]:
        return list(self.log[-max(1, int(limit)) :])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sense_radius": self.sense_radius,
            "default_duration": self.default_duration,
            "decay": self.decay,
            "marks": {"%s,%s" % (k[0], k[1]): dict(v) for k, v in self.marks.items()},
            "log": list(self.log[-self.log_limit :]),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TraceField":
        data = data or {}
        field = cls(
            sense_radius=data.get("sense_radius", 5.0),
            default_duration=data.get("default_duration", 40),
            decay=data.get("decay", 0.97),
        )
        marks = {}
        for key, value in (data.get("marks") or {}).items():
            if not isinstance(value, dict):
                continue
            parts = str(key).split(",")
            if len(parts) != 2:
                continue
            marks[(int(parts[0]), int(parts[1]))] = dict(value)
        field.marks = marks
        field.log = [dict(item) for item in data.get("log") or [] if isinstance(item, dict)][-field.log_limit :]
        return field
