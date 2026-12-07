"""Architecture laboratory: fair, repeatable comparison of cognitive designs.

v0.2 requirement 10 asks for the ability to *test different architectures*.
The full scientific evaluation engine is v0.6 work; this lab is the small,
honest predecessor: same world, same seed, same energy rules, one organism,
measurable outcome and measured cost.

It is used by the god mode panel and by the test suite.
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from cognition.contract import Limits
from cognition.registry import create_architecture
from entity.organism import Organism
from world.environment import Environment

__all__ = ["run_architecture", "run_arch_type", "compare_architectures"]


def _build_environment(width: int, height: int, resources: int, rng: random.Random) -> Environment:
    environment = Environment(width=width, height=height)
    for _ in range(int(resources)):
        position = (rng.randrange(width), rng.randrange(height))
        environment.add_resource(position, rng.randint(10, 30))
    return environment


def run_architecture(
    factory: Callable[[], Any],
    ticks: int = 150,
    seed: int = 0,
    width: int = 24,
    height: int = 24,
    resources: int = 30,
) -> Dict[str, Any]:
    """Run one architecture in a reproducible world and report outcome + cost."""
    rng = random.Random(seed)
    environment = _build_environment(width, height, resources, rng)
    initial_resources = sum(environment.resources.values())

    architecture = factory() if callable(factory) else factory
    organism = Organism(
        x=width // 2,
        y=height // 2,
        energy=100,
        architecture=architecture,
        limits=getattr(architecture, "limits", None),
    )

    survival = 0
    distance = 0.0
    started = time.perf_counter()
    while survival < int(ticks) and organism.alive:
        previous = (organism.x, organism.y)
        organism.perceive_and_act(environment)
        distance += abs(organism.x - previous[0]) + abs(organism.y - previous[1])
        survival += 1
    wall_ms = (time.perf_counter() - started) * 1000.0

    remaining_resources = sum(environment.resources.values())
    usage = organism.cognition.resource_usage()
    return {
        "arch_type": organism.cognition.arch_type,
        "seed": int(seed),
        "survival_ticks": survival,
        "alive": bool(organism.alive),
        "final_energy": round(float(organism.energy), 3),
        "energy_delta": round(float(organism.energy) - 100.0, 3),
        "distance": round(distance, 3),
        "consumed_resources": round(float(initial_resources - remaining_resources), 3),
        "components": usage["components"],
        "connections": usage["connections"],
        "serialized_bytes": usage["serialized_bytes"],
        "work_units": usage["work_units"],
        "wall_ms": round(wall_ms, 3),
    }


def run_arch_type(
    arch_type: str,
    ticks: int = 150,
    seed: int = 0,
    limits: Optional[Limits] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    def factory():
        return create_architecture(arch_type, limits=limits)

    return run_architecture(factory, ticks=ticks, seed=seed, **kwargs)


def compare_architectures(
    arch_types: Sequence[str],
    ticks: int = 150,
    seeds: Sequence[int] = (0, 1, 2),
    limits: Optional[Limits] = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    """Average metrics for each architecture over identical seeds and worlds."""
    results: List[Dict[str, Any]] = []
    for arch_type in arch_types:
        runs = [
            run_arch_type(arch_type, ticks=ticks, seed=seed, limits=limits, **kwargs)
            for seed in seeds
        ]
        if not runs:
            continue
        results.append(
            {
                "arch_type": arch_type,
                "runs": len(runs),
                "avg_energy_delta": round(sum(run["energy_delta"] for run in runs) / len(runs), 3),
                "avg_survival_ticks": round(sum(run["survival_ticks"] for run in runs) / len(runs), 2),
                "avg_consumed_resources": round(sum(run["consumed_resources"] for run in runs) / len(runs), 3),
                "avg_components": round(sum(run["components"] for run in runs) / len(runs), 2),
                "avg_serialized_bytes": round(sum(run["serialized_bytes"] for run in runs) / len(runs), 1),
                "avg_work_units": round(sum(run["work_units"] for run in runs) / len(runs), 1),
                "avg_wall_ms": round(sum(run["wall_ms"] for run in runs) / len(runs), 3),
                "per_seed": runs,
            }
        )
    return results
