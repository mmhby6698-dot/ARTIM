"""Memory system for organisms (v0.8).

Memory is a *body capability*, not a cognitive method: every architecture can
use the memory-derived sensors and outcomes, and no architecture is forced to
use them. The system provides:

* working memory (a short, recent buffer)
* episodic memory (bounded experiences with salience-based forgetting)
* an archive of forgotten episodes (bounded)
* structural/semantic statistics (result -> outcome aggregates)
* prediction of the next energy change from similar past episodes
* tile-visit counts (a tiny spatial memory)

Everything is serialisable and bounded, so thousands of organisms stay within
the 2GB target.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

__all__ = ["MemorySystem"]

_SENSOR_KEYS = (
    "nearest_resource_dist",
    "energy",
    "energy_ratio",
    "nearest_dx",
    "nearest_dy",
    "resource_here",
    "nearby_resources",
    "mem_visits_here",
)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class MemorySystem:
    def __init__(
        self,
        working_capacity: int = 8,
        episodic_capacity: int = 64,
        archive_capacity: int = 32,
        max_visits: int = 256,
        prediction_neighbours: int = 5,
    ) -> None:
        self.working_capacity = max(1, int(working_capacity))
        self.episodic_capacity = max(1, int(episodic_capacity))
        self.archive_capacity = max(0, int(archive_capacity))
        self.max_visits = max(1, int(max_visits))
        self.prediction_neighbours = max(1, int(prediction_neighbours))

        self.working: Deque[Dict[str, Any]] = deque(maxlen=self.working_capacity)
        self.episodes: List[Dict[str, Any]] = []
        self.archive: List[Dict[str, Any]] = []
        self.structural: Dict[str, Dict[str, float]] = {}
        self.visits: Dict[str, int] = {}
        self.last_result: Optional[str] = None
        self.last_prediction: Dict[str, Any] = {
            "expected_energy_delta": 0.0,
            "expected_result": None,
            "confidence": 0.0,
        }

    # ------------------------------------------------------------------ write
    def record_visit(self, x: int, y: int) -> int:
        key = "%d,%d" % (int(x), int(y))
        count = self.visits.get(key, 0) + 1
        self.visits[key] = count
        if len(self.visits) > self.max_visits:
            oldest = next(iter(self.visits))
            self.visits.pop(oldest, None)
        return count

    def visit_count(self, x: int, y: int) -> int:
        return int(self.visits.get("%d,%d" % (int(x), int(y)), 0))

    def remember(
        self,
        sensors: Dict[str, float],
        action: Any,
        result: str,
        energy_delta: float,
        prediction_error: float = 0.0,
        tick: int = 0,
    ) -> Dict[str, Any]:
        compact = {key: _as_float(sensors.get(key)) for key in _SENSOR_KEYS if key in (sensors or {})}
        delta = _as_float(energy_delta)
        salience = abs(delta) + (2.0 if result in ("ate", "died") else 0.0) + 0.5 * abs(_as_float(prediction_error))
        episode = {
            "tick": int(tick),
            "sensors": compact,
            "action": list(getattr(action, "move", (0, 0))),
            "result": str(result),
            "energy_delta": delta,
            "prediction_error": _as_float(prediction_error),
            "salience": round(salience, 4),
        }
        self.working.append(episode)
        self.episodes.append(episode)
        if len(self.episodes) > self.episodic_capacity:
            self.forget(len(self.episodes) - self.episodic_capacity)

        stats = self.structural.setdefault(
            str(result), {"count": 0.0, "energy_sum": 0.0, "error_sum": 0.0}
        )
        stats["count"] += 1.0
        stats["energy_sum"] += delta
        stats["error_sum"] += abs(_as_float(prediction_error))
        self.last_result = str(result)
        return episode

    def forget(self, count: int = 1) -> int:
        """Selective forgetting: drop the least salient episodes first."""
        forgotten = 0
        for _ in range(max(0, int(count))):
            if not self.episodes:
                break
            weakest_index = min(
                range(len(self.episodes)),
                key=lambda index: (self.episodes[index].get("salience", 0.0), -index),
            )
            episode = self.episodes.pop(weakest_index)
            if self.archive_capacity > 0:
                self.archive.append(episode)
                if len(self.archive) > self.archive_capacity:
                    del self.archive[: len(self.archive) - self.archive_capacity]
            forgotten += 1
        return forgotten

    # ------------------------------------------------------------------- read
    def _distance(self, sensors: Dict[str, float], episode: Dict[str, Any]) -> float:
        stored = episode.get("sensors") or {}
        total = 0.0
        count = 0
        for key, value in stored.items():
            current = _as_float((sensors or {}).get(key))
            scale = 20.0 if key == "nearest_resource_dist" else (100.0 if key == "energy" else 1.0)
            total += ((current - _as_float(value)) / scale) ** 2
            count += 1
        return math.sqrt(total / count) if count else 1.0

    def recall(self, sensors: Dict[str, float], k: int = 5) -> List[Dict[str, Any]]:
        if not self.episodes:
            return []
        ranked = sorted(self.episodes, key=lambda episode: self._distance(sensors, episode))
        return ranked[: max(1, int(k))]

    def recall_archived(self, limit: int = 10) -> List[Dict[str, Any]]:
        return list(self.archive[-max(1, int(limit)):])

    def predict(self, sensors: Dict[str, float]) -> Dict[str, Any]:
        neighbours = self.recall(sensors, self.prediction_neighbours)
        if not neighbours:
            self.last_prediction = {"expected_energy_delta": 0.0, "expected_result": None, "confidence": 0.0}
            return dict(self.last_prediction)

        weighted_delta = 0.0
        weight_total = 0.0
        result_votes: Dict[str, float] = {}
        for episode in neighbours:
            weight = 1.0 / (0.05 + self._distance(sensors, episode))
            weighted_delta += weight * _as_float(episode.get("energy_delta"))
            weight_total += weight
            result_votes[episode.get("result", "moved")] = result_votes.get(episode.get("result", "moved"), 0.0) + weight

        mean_distance = sum(self._distance(sensors, episode) for episode in neighbours) / len(neighbours)
        prediction = {
            "expected_energy_delta": round(weighted_delta / weight_total, 4) if weight_total else 0.0,
            "expected_result": max(result_votes, key=result_votes.get),
            "confidence": round(1.0 / (1.0 + mean_distance), 4),
        }
        self.last_prediction = prediction
        return dict(prediction)

    def structural_summary(self) -> Dict[str, Dict[str, float]]:
        summary = {}
        for result, stats in self.structural.items():
            count = max(1.0, stats.get("count", 0.0))
            summary[result] = {
                "count": stats.get("count", 0.0),
                "mean_energy_delta": round(stats.get("energy_sum", 0.0) / count, 4),
                "mean_abs_error": round(stats.get("error_sum", 0.0) / count, 4),
            }
        return summary

    def stats(self) -> Dict[str, Any]:
        return {
            "working": len(self.working),
            "episodic": len(self.episodes),
            "archived": len(self.archive),
            "visits": len(self.visits),
            "results": sorted(self.structural),
        }

    # ---------------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "working_capacity": self.working_capacity,
            "episodic_capacity": self.episodic_capacity,
            "archive_capacity": self.archive_capacity,
            "max_visits": self.max_visits,
            "working": list(self.working),
            "episodes": self.episodes,
            "archive": self.archive,
            "structural": self.structural,
            "visits": self.visits,
            "last_result": self.last_result,
            "last_prediction": dict(self.last_prediction),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "MemorySystem":
        data = data or {}
        memory = cls(
            working_capacity=data.get("working_capacity", 8),
            episodic_capacity=data.get("episodic_capacity", 64),
            archive_capacity=data.get("archive_capacity", 32),
            max_visits=data.get("max_visits", 256),
        )
        working = data.get("working")
        if isinstance(working, list):
            memory.working = deque(
                [entry for entry in working if isinstance(entry, dict)][-memory.working_capacity:],
                maxlen=memory.working_capacity,
            )
        episodes = data.get("episodes")
        if isinstance(episodes, list):
            memory.episodes = [entry for entry in episodes if isinstance(entry, dict)][-memory.episodic_capacity:]
        archive = data.get("archive")
        if isinstance(archive, list):
            memory.archive = [entry for entry in archive if isinstance(entry, dict)][-max(0, memory.archive_capacity):] if memory.archive_capacity else []
        structural = data.get("structural")
        if isinstance(structural, dict):
            memory.structural = {
                str(key): value for key, value in structural.items() if isinstance(value, dict)
            }
        visits = data.get("visits")
        if isinstance(visits, dict):
            memory.visits = {str(key): int(value) for key, value in list(visits.items())[-memory.max_visits:]}
        memory.last_result = data.get("last_result")
        last_prediction = data.get("last_prediction")
        if isinstance(last_prediction, dict):
            memory.last_prediction = last_prediction
        return memory
