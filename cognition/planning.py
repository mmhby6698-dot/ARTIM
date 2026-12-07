"""Multi-step planning and an internal world model (v0.4).

The planner is a real architecture, not a privileged engine feature: it lives
behind the same contract as every other architecture. It keeps a goal, a path
through a local grid model, remembered blocked tiles and executes one step per
tick. When a step is blocked it replans instead of repeating the failure.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from cognition.contract import Action, CognitiveArchitecture, Limits
from cognition.registry import register_architecture

__all__ = ["WorldModel", "PlanningArchitecture"]

Position = Tuple[int, int]


class WorldModel:
    def __init__(self, max_path: int = 64) -> None:
        self.position: Position = (0, 0)
        self.goal: Optional[Position] = None
        self.path: List[Position] = []
        self.blocked: set = set()
        self.max_path = max(1, int(max_path))
        self.updates = 0

    @staticmethod
    def _sign(value: int) -> int:
        return 1 if value > 0 else (-1 if value < 0 else 0)

    def update(self, sensors: Dict[str, float]) -> None:
        self.updates += 1
        self.position = (int(round(sensors.get("x", 0))), int(round(sensors.get("y", 0))))
        if sensors.get("resource_here", 0) > 0:
            self.goal = None
            self.path = []
            return
        if self.goal is None and sensors.get("nearby_resources", 0) > 0:
            distance = max(1, int(round(sensors.get("nearest_resource_dist", 1))))
            dx = self._sign(int(round(sensors.get("nearest_dx", 0))))
            dy = self._sign(int(round(sensors.get("nearest_dy", 0))))
            if dx or dy:
                self.goal = (self.position[0] + dx * distance, self.position[1] + dy * distance)
                self.path = self.plan(self.position, self.goal)
        if self.goal is not None and not self.path and self.position == self.goal:
            self.goal = None

    def plan(self, start: Position, goal: Position) -> List[Position]:
        if start == goal:
            return []
        low_x = min(start[0], goal[0]) - 1
        high_x = max(start[0], goal[0]) + 1
        low_y = min(start[1], goal[1]) - 1
        high_y = max(start[1], goal[1]) + 1
        queue = deque([start])
        previous = {start: None}
        while queue and len(previous) <= self.max_path * 4:
            current = queue.popleft()
            if current == goal:
                break
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbour = (current[0] + dx, current[1] + dy)
                if neighbour in previous or neighbour in self.blocked:
                    continue
                if not (low_x <= neighbour[0] <= high_x and low_y <= neighbour[1] <= high_y):
                    continue
                previous[neighbour] = current
                queue.append(neighbour)
        if goal not in previous:
            return []
        path = []
        node = goal
        while node is not None and node != start:
            path.append(node)
            node = previous[node]
        path.reverse()
        return path[: self.max_path]

    def next_step(self) -> Optional[Position]:
        if not self.path:
            if self.goal is not None and self.position != self.goal:
                self.path = self.plan(self.position, self.goal)
        while self.path and self.path[0] == self.position:
            self.path.pop(0)
        if not self.path:
            return None
        return self.path[0]

    def mark_blocked(self, position: Position) -> None:
        self.blocked.add((int(position[0]), int(position[1])))
        self.path = []
        if self.goal is not None:
            self.path = self.plan(self.position, self.goal)

    def clear_goal(self) -> None:
        self.goal = None
        self.path = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "position": list(self.position),
            "goal": list(self.goal) if self.goal else None,
            "path": [list(item) for item in self.path],
            "blocked": [list(item) for item in sorted(self.blocked)],
            "updates": self.updates,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "WorldModel":
        data = data or {}
        model = cls()
        position = data.get("position") or [0, 0]
        model.position = (int(position[0]), int(position[1]))
        goal = data.get("goal")
        model.goal = (int(goal[0]), int(goal[1])) if isinstance(goal, (list, tuple)) and len(goal) == 2 else None
        model.path = [
            (int(item[0]), int(item[1]))
            for item in (data.get("path") or [])
            if isinstance(item, (list, tuple)) and len(item) == 2
        ]
        model.blocked = {
            (int(item[0]), int(item[1]))
            for item in (data.get("blocked") or [])
            if isinstance(item, (list, tuple)) and len(item) == 2
        }
        model.updates = int(data.get("updates", 0))
        return model


@register_architecture
class PlanningArchitecture(CognitiveArchitecture):
    arch_type = "planner"
    description = "goal/path planner over an internal grid model; replans on blocked steps"
    supports_crossover = False

    def __init__(self, limits: Optional[Limits] = None, model: Optional[WorldModel] = None) -> None:
        super().__init__(limits)
        self.model = model or WorldModel()
        self.last_sensors: Dict[str, float] = {}
        self.last_move = (0, 0)

    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "PlanningArchitecture":
        return cls(limits=limits)

    def observe(self, sensors: Dict[str, float]) -> None:
        self.last_sensors = dict(sensors or {})
        self.model.update(self.last_sensors)

    def decide(self) -> Action:
        step = self.model.next_step()
        if step is not None:
            dx = WorldModel._sign(step[0] - self.model.position[0])
            dy = WorldModel._sign(step[1] - self.model.position[1])
            action = Action((dx, dy))
        else:
            # Explore deterministically when nothing is visible.
            phase = int(round(self.last_sensors.get("time_phase", 0))) % 4
            action = Action(((1, 0), (0, 1), (-1, 0), (0, -1))[phase])
        self.last_move = action.move
        self.last_action = action
        return action

    def learn(self, experience: Dict[str, Any]) -> None:
        result = str(experience.get("result", ""))
        if result == "blocked":
            self.model.mark_blocked((self.model.position[0] + self.last_move[0], self.model.position[1] + self.last_move[1]))
        elif result == "ate":
            self.model.clear_goal()

    def component_count(self) -> int:
        return 1

    def connection_count(self) -> int:
        return 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "model": self.model.to_dict(),
            "last_move": list(self.last_move),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "PlanningArchitecture":
        data = data or {}
        architecture = cls(limits=limits, model=WorldModel.from_dict(data.get("model")))
        architecture.arch_version = int(data.get("arch_version", 0))
        move = data.get("last_move") or (0, 0)
        try:
            architecture.last_move = (int(move[0]), int(move[1]))
        except (TypeError, ValueError, IndexError):
            architecture.last_move = (0, 0)
        return architecture
