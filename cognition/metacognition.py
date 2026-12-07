"""Metacognition (v0.7).

An organism (or the creator) can propose a change to the *base mechanism* of
cognition - not just a parameter: the architecture may be replaced by another
type or mutated structurally. The proposal is first executed in a cloned world;
the real world is never advanced by the experiment. A candidate is accepted only
when it beats the unchanged architecture by a margin. Applying a change is a
transaction: if anything fails, the exact previous architecture is restored.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Callable, Dict, List, Optional

from cognition.contract import ArchitectureError
from cognition.registry import architecture_from_dict, create_architecture

__all__ = ["MetacognitiveController"]

Evaluator = Callable[[Any, str, Optional[Any], int], Dict[str, Any]]


class MetacognitiveController:
    def __init__(
        self,
        engine,
        experiment_ticks: int = 30,
        margin: float = 0.05,
        history_limit: int = 64,
        evaluator: Optional[Evaluator] = None,
    ) -> None:
        self.engine = engine
        self.experiment_ticks = max(1, int(experiment_ticks))
        self.margin = max(0.0, float(margin))
        self.history_limit = max(1, int(history_limit))
        self.evaluator = evaluator
        self.log: List[Dict[str, Any]] = []
        self._rollback: Dict[str, List[Dict[str, Any]]] = {}

    # ------------------------------------------------------------- experiment
    def _clone(self):
        from core.engine import SimulationEngine
        from storage.archive import ArchiveStore

        clone = SimulationEngine(
            config_path=self.engine.config_path,
            seed=12345,
            archive=ArchiveStore(enabled=False),
        )
        clone.from_dict(copy.deepcopy(self.engine.to_dict()))
        return clone

    def _score(self, engine, organism_id: str, ticks: int) -> Dict[str, Any]:
        organism = engine.get_organism(organism_id)
        alive = organism is not None and organism.alive
        energy = float(organism.energy) if organism is not None else 0.0
        population = len([item for item in engine.organisms if item.alive])
        score = energy + (50.0 if alive else 0.0) + 0.5 * population
        return {
            "alive": bool(alive),
            "energy": round(energy, 3),
            "population": population,
            "tick": engine.tick_count,
            "score": round(score, 3),
            "ticks": ticks,
        }

    def _measure(self, organism_id: str, architecture: Optional[Any], ticks: int, evaluator=None) -> Dict[str, Any]:
        clone = self._clone()
        func = evaluator or self.evaluator
        if func is not None:
            return dict(func(clone, organism_id, architecture, ticks))
        organism = clone.get_organism(organism_id)
        if organism is None:
            raise ArchitectureError("organism %r does not exist in the experiment clone" % organism_id)
        if architecture is not None:
            trial = architecture_from_dict(architecture.to_dict(), limits=organism.limits)
            organism.replace_architecture(trial, reason="metacognition_experiment")
        for _ in range(ticks):
            if clone.get_organism(organism_id) is None:
                break
            clone.step()
        return self._score(clone, organism_id, ticks)

    # ---------------------------------------------------------------- propose
    def propose(
        self,
        organism_id: str,
        architecture: Any,
        reason: str = "self-modification",
        ticks: Optional[int] = None,
        evaluator: Optional[Evaluator] = None,
    ) -> Dict[str, Any]:
        organism = self.engine.get_organism(organism_id)
        if organism is None:
            return self._reject(organism_id, reason, "organism does not exist", None, None)
        ticks = max(1, int(ticks or self.experiment_ticks))
        before = copy.deepcopy(organism.cognition.to_dict())
        candidate_type = getattr(architecture, "arch_type", "unknown")
        try:
            baseline = self._measure(organism_id, None, ticks, evaluator)
            trial = self._measure(organism_id, architecture, ticks, evaluator)
        except Exception as exc:  # noqa: BLE001 - a failed experiment must reject, not crash
            return self._reject(
                organism_id,
                reason,
                "experiment failed: %s" % exc,
                candidate_type,
                before,
            )

        threshold = float(baseline.get("score", 0.0)) + max(
            1.0, abs(float(baseline.get("score", 0.0))) * self.margin
        )
        accepted = bool(trial.get("alive")) and float(trial.get("score", 0.0)) >= threshold
        entry = {
            "time": time.time(),
            "organism_id": organism_id,
            "reason": str(reason),
            "before_type": organism.arch_type,
            "candidate_type": candidate_type,
            "baseline": baseline,
            "experiment": trial,
            "threshold": round(threshold, 3),
            "accepted": accepted,
            "rolled_back": False,
            "error": None,
            "ticks": ticks,
        }
        if not accepted:
            entry["explanation"] = "candidate did not beat the unchanged base mechanism by the margin"
            self._log(entry)
            return entry

        try:
            organism.replace_architecture(architecture, reason="metacognition:%s" % reason)
            if organism.cognition.to_dict() != architecture.to_dict():
                raise ArchitectureError("architecture did not serialise back identically")
        except Exception as exc:  # noqa: BLE001 - never leave a half-applied change
            restored = self._restore(organism, before)
            entry.update(
                {
                    "accepted": False,
                    "rolled_back": True,
                    "error": "apply failed: %s" % exc,
                    "restored": restored,
                }
            )
            self._log(entry)
            return entry

        self._rollback.setdefault(organism_id, []).append(before)
        if len(self._rollback[organism_id]) > 16:
            del self._rollback[organism_id][: len(self._rollback[organism_id]) - 16]
        entry["after_type"] = organism.arch_type
        self._log(entry)
        return entry

    def propose_replacement(
        self,
        organism_id: str,
        arch_type: str,
        reason: str = "base-mechanism-change",
        ticks: Optional[int] = None,
        evaluator: Optional[Evaluator] = None,
    ) -> Dict[str, Any]:
        organism = self.engine.get_organism(organism_id)
        if organism is None:
            return self._reject(organism_id, reason, "organism does not exist", arch_type, None)
        candidate = create_architecture(arch_type, limits=organism.limits)
        return self.propose(organism_id, candidate, reason=reason, ticks=ticks, evaluator=evaluator)

    def propose_variant(
        self,
        organism_id: str,
        reason: str = "structural-variant",
        ticks: Optional[int] = None,
        evaluator: Optional[Evaluator] = None,
    ) -> Dict[str, Any]:
        organism = self.engine.get_organism(organism_id)
        if organism is None:
            return self._reject(organism_id, reason, "organism does not exist", None, None)
        candidate = copy.deepcopy(organism.cognition)
        candidate.mutate(mutation_rate=0.25, rng=self.engine.rng, context={"origin": "metacognition"})
        return self.propose(organism_id, candidate, reason=reason, ticks=ticks, evaluator=evaluator)

    # --------------------------------------------------------------- rollback
    def rollback(self, organism_id: str) -> Dict[str, Any]:
        organism = self.engine.get_organism(organism_id)
        stack = self._rollback.get(organism_id) or []
        if organism is None or not stack:
            return {
                "organism_id": organism_id,
                "rolled_back": False,
                "error": "no accepted metacognitive change to roll back",
            }
        snapshot = stack.pop()
        before_type = organism.arch_type
        restored = self._restore(organism, snapshot)
        entry = {
            "time": time.time(),
            "organism_id": organism_id,
            "reason": "full-rollback",
            "before_type": before_type,
            "after_type": organism.arch_type,
            "restored": restored,
            "rolled_back": restored,
            "accepted": False,
        }
        self._log(entry)
        return entry

    def _restore(self, organism, snapshot: Dict[str, Any]) -> bool:
        try:
            architecture = architecture_from_dict(snapshot, limits=organism.limits)
            organism.replace_architecture(architecture, reason="metacognition_rollback")
            return organism.cognition.to_dict() == snapshot
        except Exception:  # noqa: BLE001 - surface a failed rollback honestly
            return False

    # ------------------------------------------------------------------ audit
    def _reject(
        self,
        organism_id: str,
        reason: str,
        error: str,
        candidate_type,
        before,
    ) -> Dict[str, Any]:
        entry = {
            "time": time.time(),
            "organism_id": organism_id,
            "reason": str(reason),
            "candidate_type": candidate_type,
            "accepted": False,
            "rolled_back": False,
            "error": str(error),
        }
        self._log(entry)
        return entry

    def _log(self, entry: Dict[str, Any]) -> None:
        self.log.append(entry)
        self.log = self.log[-self.history_limit:]

    def history(self, limit: int = 20) -> List[Dict[str, Any]]:
        return [dict(entry) for entry in self.log[-max(1, int(limit)):]]
