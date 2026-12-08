"""Local, decaying signal field (v0.12 communication physics).

This is pure world physics: a pulse occupies a place for a few ticks and can be
sensed by anyone nearby. Emitting may cost energy (configured by the engine).
Nothing here scores, rewards or shapes behaviour — a silent organism and a
chatty one are treated the same by the field.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from world.physics import Physics
from world.topology import Topology

__all__ = ["SignalField"]


class SignalField:
    """Finite list of short-lived pulses in the world."""

    def __init__(self, sense_radius: float = 5.0, default_duration: int = 5, log_limit: int = 200) -> None:
        self.sense_radius = max(0.0, float(sense_radius))
        self.default_duration = max(1, int(default_duration))
        self.log_limit = max(10, int(log_limit))
        self.pulses: List[Dict[str, Any]] = []
        self.log: List[Dict[str, Any]] = []
        # v0.16: world geometry (attached by the engine; None = legacy plane)
        self.topology: Optional[Topology] = None
        # A broadcast that every organism hears regardless of position.
        self.broadcast: Optional[Dict[str, Any]] = None

    # ---------------------------------------------------------------- emit
    def emit(
        self,
        x: int,
        y: int,
        value: float,
        tick: int,
        source_id: Optional[str] = None,
        kind: str = "organism",
        duration: Optional[int] = None,
        color: Optional[str] = None,
        species: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        # clamp to a readable channel range; physics only
        if value > 1.0:
            value = 1.0
        elif value < -1.0:
            value = -1.0
        duration = self.default_duration if duration is None else max(1, int(duration))
        pulse = {
            "x": int(x),
            "y": int(y),
            "value": value,
            "strength": abs(value),
            "born": int(tick),
            "expires": int(tick) + duration,
            "source_id": source_id,
            "kind": str(kind or "organism"),
            "color": color,
            "species": species,
        }
        self.pulses.append(pulse)
        entry = dict(pulse)
        entry["tick"] = int(tick)
        self.log.append(entry)
        if len(self.log) > self.log_limit:
            del self.log[: len(self.log) - self.log_limit]
        return pulse

    def broadcast_human(self, value: float, tick: int, duration: Optional[int] = None) -> Dict[str, Any]:
        """A world-wide human pulse every organism can sense (no position)."""
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        value = max(-1.0, min(1.0, value))
        duration = self.default_duration if duration is None else max(1, int(duration))
        pulse = {
            "x": None,
            "y": None,
            "value": value,
            "strength": abs(value),
            "born": int(tick),
            "expires": int(tick) + duration,
            "source_id": "human",
            "kind": "human_broadcast",
            "color": None,
            "species": None,
        }
        self.broadcast = pulse
        entry = dict(pulse)
        entry["tick"] = int(tick)
        self.log.append(entry)
        if len(self.log) > self.log_limit:
            del self.log[: len(self.log) - self.log_limit]
        return pulse

    # ---------------------------------------------------------------- tick
    def tick(self, current_tick: int) -> None:
        current = int(current_tick)
        self.pulses = [pulse for pulse in self.pulses if int(pulse.get("expires", 0)) > current]
        if self.broadcast is not None and int(self.broadcast.get("expires", 0)) <= current:
            self.broadcast = None

    # ---------------------------------------------------------------- sense
    def sense_at(self, x: int, y: int, radius: Optional[float] = None) -> Dict[str, float]:
        """Numeric observation of the local field and any human broadcast."""
        radius = self.sense_radius if radius is None else max(0.0, float(radius))
        nearest = None
        nearest_dist = 1e9
        nearest_human = None
        nearest_human_dist = 1e9
        here_value = 0.0
        here_strength = 0.0
        topo = self.topology
        for pulse in self.pulses:
            px, py = pulse.get("x"), pulse.get("y")
            if px is None or py is None:
                continue
            if topo is not None:
                dist = topo.distance((x, y), (px, py))
            else:
                dist = Physics.distance((x, y), (px, py))
            if dist > radius:
                continue
            strength = float(pulse.get("strength", 0.0) or 0.0)
            # closer and stronger dominate
            rank = dist - 0.01 * strength
            if rank < nearest_dist:
                nearest_dist = dist
                nearest = pulse
            if pulse.get("kind") in ("human", "human_broadcast") and rank < nearest_human_dist:
                nearest_human_dist = dist
                nearest_human = pulse
            if dist < 0.5:
                here_value = float(pulse.get("value", 0.0) or 0.0)
                here_strength = strength

        def pack(prefix: str, pulse: Optional[Dict[str, Any]], dist: float) -> Dict[str, float]:
            if pulse is None:
                return {
                    "%s_value" % prefix: 0.0,
                    "%s_strength" % prefix: 0.0,
                    "%s_dx" % prefix: 0.0,
                    "%s_dy" % prefix: 0.0,
                    "%s_dist" % prefix: 1.0,
                }
            px, py = pulse.get("x"), pulse.get("y")
            if px is None or py is None:
                dx = dy = 0.0
            elif topo is not None:
                dx, dy = topo.direction(x, y, px, py)
            else:
                dx = 0.0 if px == x else (1.0 if px > x else -1.0)
                dy = 0.0 if py == y else (1.0 if py > y else -1.0)
            return {
                "%s_value" % prefix: float(pulse.get("value", 0.0) or 0.0),
                "%s_strength" % prefix: float(pulse.get("strength", 0.0) or 0.0),
                "%s_dx" % prefix: dx,
                "%s_dy" % prefix: dy,
                "%s_dist" % prefix: 0.0 if dist >= 1e8 else min(1.0, float(dist) / max(1.0, radius or 1.0)),
            }

        sensors = {}
        sensors.update(pack("signal", nearest, nearest_dist))
        sensors["signal_here"] = here_strength
        sensors["signal_here_value"] = here_value
        # dedicated human channel: local human pulse, else active broadcast
        human = nearest_human
        human_dist = nearest_human_dist
        if human is None and self.broadcast is not None:
            human = self.broadcast
            human_dist = 0.0
        sensors.update(pack("human", human, human_dist))
        if self.broadcast is not None:
            sensors["human_broadcast"] = float(self.broadcast.get("value", 0.0) or 0.0)
            sensors["human_broadcast_strength"] = float(self.broadcast.get("strength", 0.0) or 0.0)
        else:
            sensors["human_broadcast"] = 0.0
            sensors["human_broadcast_strength"] = 0.0
        return sensors

    def recent(self, limit: int = 40) -> List[Dict[str, Any]]:
        return list(self.log[-max(1, int(limit)) :])

    # ------------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "sense_radius": self.sense_radius,
            "default_duration": self.default_duration,
            "pulses": list(self.pulses),
            "broadcast": self.broadcast,
            "log": list(self.log[-self.log_limit :]),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SignalField":
        data = data or {}
        field = cls(
            sense_radius=data.get("sense_radius", 5.0),
            default_duration=data.get("default_duration", 5),
        )
        field.pulses = [dict(item) for item in data.get("pulses") or [] if isinstance(item, dict)]
        broadcast = data.get("broadcast")
        field.broadcast = dict(broadcast) if isinstance(broadcast, dict) else None
        field.log = [dict(item) for item in data.get("log") or [] if isinstance(item, dict)][-field.log_limit :]
        return field
