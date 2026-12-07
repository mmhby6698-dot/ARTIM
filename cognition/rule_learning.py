"""Adaptive rule learning (v0.6).

A small associative learner maps a context cue to a movement action and updates
it from reward. It is a real architecture and can be executed by the engine; the
rule-discovery benchmark uses it to measure whether an architecture *learns* a
hidden cue->action rule rather than merely reacting to the nearest resource.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from cognition.contract import Action, CognitiveArchitecture, Limits
from cognition.registry import register_architecture

__all__ = ["AdaptiveArchitecture"]

_MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))


@register_architecture
class AdaptiveArchitecture(CognitiveArchitecture):
    arch_type = "adaptive"
    description = "epsilon-greedy context->action learner; discovers cue/action rules from reward"
    supports_crossover = False

    def __init__(
        self,
        limits: Optional[Limits] = None,
        epsilon: float = 0.2,
        seed: int = 0,
    ) -> None:
        super().__init__(limits)
        self.epsilon = max(0.0, min(1.0, float(epsilon)))
        self.rng = random.Random(int(seed))
        self.table: Dict[int, List[float]] = {}
        self.context = 0
        self.last_choice: Optional[int] = None
        self.last_reward = 0.0
        self.decisions = 0

    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "AdaptiveArchitecture":
        return cls(limits=limits)

    def _row(self, context: int) -> List[float]:
        return self.table.setdefault(int(context), [0.0] * len(_MOVES))

    def observe(self, sensors: Dict[str, float]) -> None:
        cue = sensors.get("cue", sensors.get("time_phase", 0.0))
        try:
            self.context = int(round(float(cue))) % 16
        except (TypeError, ValueError):
            self.context = 0

    def decide(self) -> Action:
        row = self._row(self.context)
        if self.rng.random() < self.epsilon or max(row) <= 0.0:
            index = self.rng.randrange(len(_MOVES))
        else:
            index = max(range(len(_MOVES)), key=lambda item: (row[item], -item))
        self.last_choice = index
        self.decisions += 1
        action = Action(_MOVES[index])
        self.last_action = action
        return action

    def learn(self, experience: Dict[str, Any]) -> None:
        if self.last_choice is None:
            return
        reward = experience.get("reward")
        if reward is None:
            reward = experience.get("energy_delta", 0.0)
        try:
            reward = float(reward)
        except (TypeError, ValueError):
            reward = 0.0
        self.last_reward = reward
        row = self._row(self.context)
        row[self.last_choice] += reward

    def component_count(self) -> int:
        return 1

    def connection_count(self) -> int:
        return len(self.table)

    def describe(self) -> Dict[str, Any]:
        summary = super().describe()
        summary["contexts"] = len(self.table)
        summary["decisions"] = self.decisions
        return summary

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type,
            "arch_version": self.arch_version,
            "epsilon": self.epsilon,
            "table": {str(key): list(value) for key, value in self.table.items()},
            "decisions": self.decisions,
            "last_reward": self.last_reward,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "AdaptiveArchitecture":
        data = data or {}
        architecture = cls(limits=limits, epsilon=float(data.get("epsilon", 0.2)))
        architecture.arch_version = int(data.get("arch_version", 0))
        for key, row in (data.get("table") or {}).items():
            try:
                context = int(key)
                architecture.table[context] = [float(value) for value in row][: len(_MOVES)]
            except (TypeError, ValueError):
                continue
        architecture.decisions = int(data.get("decisions", 0))
        architecture.last_reward = float(data.get("last_reward", 0.0))
        return architecture
