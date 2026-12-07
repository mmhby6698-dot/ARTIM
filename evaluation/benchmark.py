"""Reproducible cognitive evaluation (v0.8).

Every architecture faces identical worlds (same task, same seed, same resource
layout) and is measured on outcome *and* cost: success, energy, ticks, CPU time,
wall time, architecture size and memory size.

Implemented task families: perception, multi-step foraging, scarce resources,
changing environment, delayed/memory-dependent return, and generalisation to an
unseen world size. Rule-discovery/causal and social tasks are not implemented
yet and are not claimed.
"""

from __future__ import annotations

import json
import math
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

from cognition.contract import Limits
from cognition.registry import create_architecture
from entity.organism import Organism
from world.environment import Environment

__all__ = ["TASK_SPECS", "run_task", "evaluate_architecture", "compare_architectures"]

TASK_SPECS = {
    "perception": {
        "description": "reach nearby food and eat",
        "width": 16,
        "height": 16,
        "resources": 24,
        "ticks": 80,
        "success_eaten": 2,
    },
    "multi_step": {
        "description": "collect four resources in sequence",
        "width": 20,
        "height": 20,
        "resources": 30,
        "ticks": 110,
        "success_eaten": 4,
    },
    "scarce": {
        "description": "survive and eat in a resource-poor world",
        "width": 24,
        "height": 24,
        "resources": 4,
        "ticks": 80,
        "success_eaten": 1,
        "require_alive": True,
    },
    "shifting": {
        "description": "environment changes: food moves to the other half at tick 40",
        "width": 20,
        "height": 20,
        "resources": 16,
        "ticks": 100,
        "shift_tick": 40,
        "success_after_shift": 1,
    },
    "memory_return": {
        "description": "food disappears and returns to the same place later",
        "width": 20,
        "height": 20,
        "resources": 12,
        "ticks": 120,
        "clear_tick": 15,
        "return_tick": 60,
        "success_after_return": 1,
    },
    "generalization": {
        "description": "unseen larger, sparser world",
        "width": 30,
        "height": 30,
        "resources": 10,
        "ticks": 90,
        "success_eaten": 2,
    },
    "rule_discovery": {
        "description": "discover a hidden cue -> action rule from reward",
        "ticks": 160,
    },
    "social": {
        "description": "two organisms share a scarce world; measure survival and resource split",
        "width": 18,
        "height": 18,
        "resources": 18,
        "ticks": 100,
    },
}


def _build(task: str, seed: int):
    if task not in TASK_SPECS:
        raise ValueError("unknown evaluation task %r" % task)
    spec = TASK_SPECS[task]
    rng = random.Random(seed)
    width, height = spec["width"], spec["height"]
    environment = Environment(width=width, height=height)
    layout = []
    for _ in range(int(spec["resources"])):
        position = (rng.randrange(width), rng.randrange(height))
        amount = rng.randint(10, 30)
        environment.add_resource(position, amount)
        layout.append((position, amount))
    return spec, environment, layout, rng


def _apply_event(task: str, spec: Dict[str, Any], environment: Environment, layout, tick: int, rng) -> None:
    if task == "shifting" and tick == int(spec.get("shift_tick", 0)):
        environment.resources.clear()
        half = environment.width // 2
        for _ in range(int(spec["resources"])):
            position = (rng.randrange(half, environment.width), rng.randrange(environment.height))
            environment.add_resource(position, rng.randint(10, 30))
    if task == "memory_return":
        if tick == int(spec.get("clear_tick", 0)):
            environment.resources.clear()
        if tick == int(spec.get("return_tick", 0)):
            for position, amount in layout[: max(1, len(layout) // 2)]:
                environment.add_resource(position, amount)


def run_task(
    arch_type: str,
    task: str = "perception",
    seed: int = 0,
    limits: Optional[Limits] = None,
    world: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if task == "rule_discovery":
        return run_rule_discovery(arch_type, seed=seed, limits=limits)
    if task == "social":
        return run_social_task(arch_type, seed=seed, limits=limits)
    spec, environment, layout, rng = _build(task, seed)
    if world:
        environment.width = int(world.get("width", environment.width))
        environment.height = int(world.get("height", environment.height))

    architecture = create_architecture(arch_type, limits=limits)
    organism = Organism(
        x=environment.width // 2,
        y=environment.height // 2,
        energy=100,
        architecture=architecture,
        limits=limits,
    )

    eaten = 0
    eaten_after = 0
    marker = int(spec.get("shift_tick") or spec.get("return_tick") or 0)
    started_cpu = time.process_time()
    started_wall = time.perf_counter()
    survival = 0
    for tick in range(1, int(spec["ticks"]) + 1):
        _apply_event(task, spec, environment, layout, tick, rng)
        result = organism.perceive_and_act(environment)
        survival = tick
        if result == "ate":
            eaten += 1
            if marker and tick > marker:
                eaten_after += 1
        if not organism.alive:
            break
    cpu_ms = (time.process_time() - started_cpu) * 1000.0
    wall_ms = (time.perf_counter() - started_wall) * 1000.0

    if "success_after_shift" in spec:
        success = eaten_after >= int(spec["success_after_shift"])
    elif "success_after_return" in spec:
        success = eaten_after >= int(spec["success_after_return"])
    else:
        success = eaten >= int(spec.get("success_eaten", 1))
        if spec.get("require_alive"):
            success = success and organism.alive

    try:
        memory_bytes = len(json.dumps(organism.memory.to_dict(), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        memory_bytes = -1
    usage = architecture.resource_usage()

    return {
        "arch_type": arch_type,
        "task": task,
        "seed": int(seed),
        "success": bool(success),
        "eaten": eaten,
        "eaten_after_event": eaten_after,
        "survival_ticks": survival,
        "alive": bool(organism.alive),
        "final_energy": round(float(organism.energy), 3),
        "energy_delta": round(float(organism.energy) - 100.0, 3),
        "cpu_ms": round(cpu_ms, 3),
        "wall_ms": round(wall_ms, 3),
        "components": usage["components"],
        "connections": usage["connections"],
        "architecture_bytes": usage["serialized_bytes"],
        "memory_bytes": memory_bytes,
        "work_units": usage["work_units"],
    }


def run_rule_discovery(
    arch_type: str,
    seed: int = 0,
    limits: Optional[Limits] = None,
    steps: int = 160,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    architecture = create_architecture(arch_type, limits=limits)
    correct = 0
    late_correct = 0
    late_total = 0
    started_cpu = time.process_time()
    started_wall = time.perf_counter()
    for index in range(1, steps + 1):
        cue = rng.randrange(2)
        sensors = {
            "cue": float(cue),
            "time_phase": float(index % 2),
            "nearest_resource_dist": 1.0,
            "energy": 100.0,
            "nearest_dx": 1.0,
            "nearest_dy": 0.0,
            "x": 0.0,
            "y": 0.0,
            "resource_here": 0.0,
        }
        architecture.observe(sensors)
        action = architecture.decide()
        wanted_east = cue == 0
        chosen_east = action.move[0] > 0
        chosen_west = action.move[0] < 0
        is_correct = chosen_east if wanted_east else chosen_west
        if is_correct:
            correct += 1
        if index > steps // 2:
            late_total += 1
            if is_correct:
                late_correct += 1
        architecture.learn(
            {
                "sensors": sensors,
                "reward": 1.0 if is_correct else 0.0,
                "energy_delta": 1.0 if is_correct else 0.0,
                "result": "ate" if is_correct else "moved",
                "age": index,
                "alive": True,
            }
        )
    cpu_ms = (time.process_time() - started_cpu) * 1000.0
    wall_ms = (time.perf_counter() - started_wall) * 1000.0
    late_accuracy = late_correct / max(1, late_total)
    usage = architecture.resource_usage()
    try:
        memory_bytes = len(json.dumps(architecture.to_dict(), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        memory_bytes = -1
    return {
        "arch_type": arch_type,
        "task": "rule_discovery",
        "seed": int(seed),
        "success": late_accuracy >= 0.8,
        "eaten": correct,
        "eaten_after_event": late_correct,
        "survival_ticks": steps,
        "alive": True,
        "final_energy": 100.0 + correct,
        "energy_delta": float(correct),
        "accuracy": round(correct / max(1, steps), 3),
        "late_accuracy": round(late_accuracy, 3),
        "cpu_ms": round(cpu_ms, 3),
        "wall_ms": round(wall_ms, 3),
        "components": usage["components"],
        "connections": usage["connections"],
        "architecture_bytes": usage["serialized_bytes"],
        "memory_bytes": memory_bytes,
        "work_units": usage["work_units"],
    }


def run_social_task(
    arch_type: str,
    seed: int = 0,
    limits: Optional[Limits] = None,
    ticks: int = 100,
) -> Dict[str, Any]:
    spec = TASK_SPECS["social"]
    rng = random.Random(seed)
    environment = Environment(width=int(spec["width"]), height=int(spec["height"]))
    for _ in range(int(spec["resources"])):
        environment.add_resource((rng.randrange(environment.width), rng.randrange(environment.height)), rng.randint(10, 30))
    first = Organism(
        x=environment.width // 2 - 1,
        y=environment.height // 2,
        energy=100,
        architecture=create_architecture(arch_type, limits=limits),
        limits=limits,
    )
    second = Organism(
        x=environment.width // 2 + 1,
        y=environment.height // 2,
        energy=100,
        architecture=create_architecture(arch_type, limits=limits),
        limits=limits,
    )
    eaten_first = eaten_second = 0
    started_cpu = time.process_time()
    started_wall = time.perf_counter()
    survival = 0
    for tick in range(1, int(spec["ticks"]) + 1):
        result_first = first.perceive_and_act(environment)
        result_second = second.perceive_and_act(environment)
        if result_first == "ate":
            eaten_first += 1
        if result_second == "ate":
            eaten_second += 1
        survival = tick
        if not first.alive and not second.alive:
            break
    cpu_ms = (time.process_time() - started_cpu) * 1000.0
    wall_ms = (time.perf_counter() - started_wall) * 1000.0
    total = eaten_first + eaten_second
    success = bool(first.alive and second.alive and total >= 4)
    usage_first = first.cognition.resource_usage()
    usage_second = second.cognition.resource_usage()
    memory_bytes = -1
    try:
        memory_bytes = sum(
            len(json.dumps(organism.memory.to_dict(), ensure_ascii=False).encode("utf-8"))
            for organism in (first, second)
        )
    except (TypeError, ValueError):
        pass
    return {
        "arch_type": arch_type,
        "task": "social",
        "seed": int(seed),
        "success": success,
        "eaten": total,
        "eaten_first": eaten_first,
        "eaten_second": eaten_second,
        "eaten_after_event": abs(eaten_first - eaten_second),
        "survival_ticks": survival,
        "alive": bool(first.alive or second.alive),
        "both_alive": bool(first.alive and second.alive),
        "final_energy": round(float(first.energy) + float(second.energy), 3),
        "energy_delta": round(float(first.energy) + float(second.energy) - 200.0, 3),
        "cpu_ms": round(cpu_ms, 3),
        "wall_ms": round(wall_ms, 3),
        "components": usage_first["components"] + usage_second["components"],
        "connections": usage_first["connections"] + usage_second["connections"],
        "architecture_bytes": usage_first["serialized_bytes"] + usage_second["serialized_bytes"],
        "memory_bytes": memory_bytes,
        "work_units": usage_first["work_units"] + usage_second["work_units"],
    }


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return round(sum(values) / len(values), 3) if values else 0.0


def _stability(runs: Sequence[Dict[str, Any]]) -> float:
    values = [run["eaten"] for run in runs]
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return round(max(0.0, 1.0 - math.sqrt(variance) / max(1.0, mean)), 4)


def evaluate_architecture(
    arch_type: str,
    tasks: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0, 1, 2),
    limits: Optional[Limits] = None,
) -> Dict[str, Any]:
    tasks = list(tasks or TASK_SPECS.keys())
    task_reports = {}
    all_runs = []
    for task in tasks:
        runs = [run_task(arch_type, task=task, seed=seed, limits=limits) for seed in seeds]
        all_runs.extend(runs)
        task_reports[task] = {
            "success_rate": round(sum(1 for run in runs if run["success"]) / len(runs), 3) if runs else 0.0,
            "avg_eaten": _mean(run["eaten"] for run in runs),
            "avg_survival": _mean(run["survival_ticks"] for run in runs),
            "avg_cpu_ms": _mean(run["cpu_ms"] for run in runs),
            "avg_memory_bytes": _mean(run["memory_bytes"] for run in runs),
            "stability": _stability(runs),
        }

    successes = [run for run in all_runs if run["success"]]
    return {
        "arch_type": arch_type,
        "tasks": task_reports,
        "overall_success_rate": round(len(successes) / len(all_runs), 3) if all_runs else 0.0,
        "avg_cpu_ms": _mean(run["cpu_ms"] for run in all_runs),
        "avg_memory_bytes": _mean(run["memory_bytes"] for run in all_runs),
        "avg_architecture_bytes": _mean(run["architecture_bytes"] for run in all_runs),
        "generalization": task_reports.get("generalization", {}).get("success_rate", 0.0),
        "stability": _stability(all_runs),
        "seeds": list(seeds),
    }


def compare_architectures(
    arch_types: Sequence[str],
    tasks: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = (0, 1, 2),
    limits: Optional[Limits] = None,
) -> List[Dict[str, Any]]:
    return [
        evaluate_architecture(arch_type, tasks=tasks, seeds=seeds, limits=limits)
        for arch_type in arch_types
    ]
