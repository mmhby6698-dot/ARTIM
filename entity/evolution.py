"""Evolution: one-parent mutation (v0.1) and multi-parent recombination (v0.3).

Asexual reproduction is preserved exactly as before. Sexual reproduction checks
compatibility first, recombines through ``cognition.hybrid`` and evaluates the
candidate before accepting it; a rejected candidate costs no energy.
"""

import copy
import random

from cognition.compatibility import IncompatibleArchitectures
from cognition.hybrid import evaluate_recombination, recombine
from core.sandbox import Sandbox
from entity.organism import Organism
from entity.selection import adapt_mutation_rate


def _child_mutation_rate(parent_rates, default_rate, rng, adaptation):
    """Return the child's heritable rate, or ``None`` when self-adaptation is off."""
    if not adaptation:
        return None
    rates = [rate for rate in parent_rates if rate is not None]
    base = sum(rates) / len(rates) if rates else float(default_rate)
    return adapt_mutation_rate(
        base,
        rng,
        tau=adaptation.get("tau", 0.2),
        low=adaptation.get("low", 0.02),
        high=adaptation.get("high", 0.8),
    )


class EvolutionSystem:
    @staticmethod
    def can_reproduce(organism, threshold=None):
        if not organism.alive:
            return False
        if threshold is None:
            threshold = 150  # v0.1 default; the engine passes the world law explicitly
        return organism.energy >= threshold

    # ------------------------------------------------------------- one parent
    @staticmethod
    def reproduce(
        organism,
        mutation_rate=0.2,
        limits=None,
        rng=None,
        threshold=None,
        energy_cost=75,
        child_energy=75,
        tick=0,
        adaptation=None,
    ):
        if not EvolutionSystem.can_reproduce(organism, threshold):
            return None

        rng = rng or random
        organism.energy -= energy_cost

        child_x = organism.x + rng.choice([-1, 0, 1])
        child_y = organism.y + rng.choice([-1, 0, 1])
        child = Organism(
            x=child_x,
            y=child_y,
            energy=child_energy,
            generation=organism.generation + 1,
            parent_id=organism.id,
            parents=[organism.id],
            arch_origin={"origin": "mutation", "parents": [organism.id], "tick": int(tick)},
            tick=tick,
            architecture=organism.cognition.clone(),
            limits=limits or organism.limits,
            metabolic_cost=organism.metabolic_cost,
            energy_per_resource=organism.energy_per_resource,
            architecture_history_limit=organism.arch_history.limit,
        )

        child.mutation_rate = _child_mutation_rate([organism.mutation_rate], mutation_rate, rng, adaptation)
        effective_rate = mutation_rate if child.mutation_rate is None else child.mutation_rate
        mutation, error = Sandbox.execute_safely(
            child.cognition.mutate, effective_rate, rng, {"generation": child.generation}
        )
        if error:
            mutation = {"changed": False, "events": [], "error": str(error[0])}
            child.last_learning_error = Sandbox.summarise_error(error)
        mutation = mutation or {"changed": False, "events": []}
        organism.offspring += 1

        # The child's own architecture history starts from the inherited,
        # already-mutated architecture; the parent's history is not merged.
        child.arch_history.record(
            child.cognition,
            reason="birth_mutation",
            generation=child.generation,
            events=mutation.get("events", []),
        )
        child.mutation_log.append(
            {
                "parent_id": organism.id,
                "generation": child.generation,
                "inherited_arch_type": organism.cognition.arch_type,
                "changed": bool(mutation.get("changed")),
                "events": mutation.get("events", []),
            }
        )

        child.memory_store = copy.deepcopy(organism.memory_store)
        return child

    # ------------------------------------------------------------ many parents
    @staticmethod
    def combine(
        parent_a,
        parent_b,
        mutation_rate=0.2,
        limits=None,
        rng=None,
        threshold=None,
        energy_cost=40,
        child_energy=80,
        tick=0,
        available_sensors=None,
        policy=None,
        adaptation=None,
    ):
        """Recombine two fertile parents. Returns an outcome dict, never raises."""
        rng = rng or random
        if not (
            EvolutionSystem.can_reproduce(parent_a, threshold)
            and EvolutionSystem.can_reproduce(parent_b, threshold)
        ):
            return {"accepted": False, "reason": "parents are not fertile", "child": None}

        try:
            result = recombine(
                parent_a.cognition,
                parent_b.cognition,
                rng=rng,
                limits=limits or parent_a.limits,
                available_sensors=available_sensors,
            )
        except IncompatibleArchitectures as exc:
            return {
                "accepted": False,
                "reason": "incompatible architectures",
                "child": None,
                "compatibility": exc.report.to_dict(),
            }

        child = Organism(
            x=(parent_a.x + parent_b.x) // 2,
            y=(parent_a.y + parent_b.y) // 2,
            energy=child_energy,
            generation=max(parent_a.generation, parent_b.generation) + 1,
            parent_id=parent_a.id,
            parents=[parent_a.id, parent_b.id],
            arch_origin={
                "origin": result.method,
                "parents": [parent_a.id, parent_b.id],
                "tick": int(tick),
                "compatibility": result.report.level,
            },
            tick=tick,
            architecture=result.architecture,
            limits=limits or parent_a.limits,
            metabolic_cost=parent_a.metabolic_cost,
            energy_per_resource=parent_a.energy_per_resource,
            architecture_history_limit=max(parent_a.arch_history.limit, parent_b.arch_history.limit),
        )

        child.mutation_rate = _child_mutation_rate(
            [parent_a.mutation_rate, parent_b.mutation_rate], mutation_rate, rng, adaptation
        )
        effective_rate = mutation_rate if child.mutation_rate is None else child.mutation_rate
        mutation, error = Sandbox.execute_safely(
            child.cognition.mutate, effective_rate, rng, {"generation": child.generation}
        )
        if error:
            mutation = {"changed": False, "events": [], "error": str(error[0])}
            child.last_learning_error = Sandbox.summarise_error(error)
        mutation = mutation or {"changed": False, "events": []}

        evaluation = None
        if policy is not None:
            evaluation = evaluate_recombination(result, [parent_a.cognition, parent_b.cognition], policy)
            if not evaluation.get("accepted"):
                return {
                    "accepted": False,
                    "reason": evaluation.get("reason", "evaluation rejected the candidate"),
                    "child": None,
                    "compatibility": result.report.to_dict(),
                    "evaluation": evaluation,
                    "method": result.method,
                }

        parent_a.energy -= energy_cost
        parent_b.energy -= energy_cost
        parent_a.offspring += 1
        parent_b.offspring += 1

        child.arch_history.record(
            child.cognition,
            reason="recombination_%s" % result.method,
            generation=child.generation,
            events=mutation.get("events", []),
        )
        child.mutation_log.append(
            {
                "parents": [parent_a.id, parent_b.id],
                "generation": child.generation,
                "method": result.method,
                "compatibility": result.report.to_dict(),
                "changed": bool(mutation.get("changed")),
                "events": mutation.get("events", []),
            }
        )
        merged_memory = {}
        merged_memory.update(parent_a.memory_store or {})
        merged_memory.update(parent_b.memory_store or {})
        child.memory_store = dict(list(merged_memory.items())[-200:])

        return {
            "accepted": True,
            "reason": "accepted",
            "child": child,
            "method": result.method,
            "compatibility": result.report.to_dict(),
            "evaluation": evaluation,
        }
