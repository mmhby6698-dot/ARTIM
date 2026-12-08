#!/usr/bin/env python3
"""Headless evolution benchmark for BazoSho / ARTIM.

Runs N seeds x T ticks with the project's config (disk archive off) and reports:

* survival      - population alive at the end, ticks with population 0 (floor off)
* energy        - mean / max energy of living organisms at the end
* intake        - mean resources eaten per organism-tick (a foraging fitness proxy)
* lifespan      - mean age at death of organisms that died during the run
* diversity     - live species count, Shannon entropy of species and of arch types
* lineage depth - max and mean generation of the living population
* bloat         - mean component count of living architectures
* restorations  - how often the species floor had to re-seed an extinct species
* evolved_gain  - transplant test: up to 10 living genomes at the end are each
                  put (10 copies, no species floor, no reproduction) into fresh
                  worlds for 150 ticks; mean lifetime energy gained from food.
                  This measures whether evolution produced better foragers,
                  independent of population size and of the species floor.
* runtime       - wall-clock seconds

Usage:
    python tools/evolution_benchmark.py --seeds 0 1 2 3 4 --ticks 2000 [--json out.json]
    python tools/evolution_benchmark.py --override species_floor=0   # intrinsic viability

Stdlib only; deterministic for a given seed (except runtime).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.engine import SimulationEngine  # noqa: E402
from storage.archive import ArchiveStore  # noqa: E402


def entropy(counter):
    total = float(sum(counter.values()))
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log(c / total, 2) for c in counter.values() if c)


def parse_override(text):
    key, _, value = text.partition("=")
    try:
        value = json.loads(value)
    except ValueError:
        pass
    return key.strip(), value


def transplant_gain(architectures, eval_seeds=(1000, 1001), ticks=150):
    """Mean lifetime food energy of the given genomes in fresh, floor-free worlds."""
    import tempfile

    from cognition.registry import architecture_from_dict

    gains = []
    for data in architectures:
        for eval_seed in eval_seeds:
            engine = SimulationEngine(
                seed=eval_seed,
                archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
                config_overrides={"archive_enabled": False, "species_floor": 0, "initial_arch_mix": []},
            )
            engine.laws.set_law("reproduction_energy_threshold", 10 ** 9)
            engine.laws.set_law("multi_parent_chance", 0.0)
            for organism in engine.organisms:
                organism.replace_architecture(architecture_from_dict(data, limits=engine.limits), reason="transplant")
            tracked = list(engine.organisms)
            for _ in range(ticks):
                engine.step()
            gains.extend(float(getattr(o, "energy_gained", None) or o.energy - 100 + 2 * o.age) for o in tracked)
    return sum(gains) / len(gains) if gains else 0.0


def run(seed, ticks, overrides):
    import tempfile

    config = {"archive_enabled": False}
    config.update(overrides)
    engine = SimulationEngine(
        seed=seed,
        archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
        config_overrides=config,
    )
    for key, value in overrides.items():
        if key in engine.laws.laws:
            engine.laws.set_law(key, value)
    restorations = {"n": 0}
    original_restore = engine.restore_species

    def counting_restore(*args, **kwargs):
        restorations["n"] += 1
        return original_restore(*args, **kwargs)

    engine.restore_species = counting_restore

    eaten = 0.0
    organism_ticks = 0
    empty_ticks = 0
    first_extinction = None
    dead_ages = []
    seen_dead = set()
    started = time.perf_counter()
    for tick in range(1, ticks + 1):
        before = sum(engine.env.resources.values())
        engine.step()
        after = sum(engine.env.resources.values())
        # resources only decrease by being eaten (spawns happen at the start of step)
        spawned = 0
        interval = int(round(engine._float_law("resource_spawn_interval", 10)))
        if interval > 0 and engine.tick_count % interval == 0:
            spawned = None
        if spawned is not None:
            eaten += max(0.0, before - after)
        alive = len(engine.organisms)
        organism_ticks += alive
        if alive == 0:
            empty_ticks += 1
            if first_extinction is None:
                first_extinction = tick
        for record in engine.dead_organisms[-50:]:
            ident = record.get("id")
            if ident and ident not in seen_dead:
                seen_dead.add(ident)
                dead_ages.append(float(record.get("age", 0)))
    runtime = time.perf_counter() - started
    import random as _random

    picker = _random.Random(seed)
    living_all = [o for o in engine.organisms if o.alive]
    sample = picker.sample(living_all, min(10, len(living_all))) if living_all else []
    evolved_gain = transplant_gain([o.cognition.to_dict() for o in sample])

    living = [o for o in engine.organisms if o.alive]
    species = Counter(o.species_signature for o in living)
    archs = Counter(o.arch_type for o in living)
    rates = [getattr(o, "mutation_rate", None) for o in living]
    rates = [r for r in rates if r is not None]
    return {
        "seed": seed,
        "ticks": ticks,
        "population": len(living),
        "empty_ticks": empty_ticks,
        "first_extinction": first_extinction,
        "mean_energy": sum(o.energy for o in living) / len(living) if living else 0.0,
        "max_energy": max((o.energy for o in living), default=0.0),
        "intake_per_org_tick": eaten / organism_ticks if organism_ticks else 0.0,
        "mean_lifespan": sum(dead_ages) / len(dead_ages) if dead_ages else 0.0,
        "species_alive": len(species),
        "species_entropy": entropy(species),
        "arch_types": len(archs),
        "arch_entropy": entropy(archs),
        "max_generation": max((o.generation for o in living), default=0),
        "mean_generation": sum(o.generation for o in living) / len(living) if living else 0.0,
        "mean_components": sum(o.cognition.component_count() for o in living) / len(living) if living else 0.0,
        "mean_mutation_rate": sum(rates) / len(rates) if rates else None,
        "restorations": restorations["n"],
        "evolved_gain": evolved_gain,
        "runtime_s": runtime,
    }


def summarise(results):
    keys = [k for k in results[0] if k not in ("seed", "ticks", "first_extinction")]
    summary = {}
    for key in keys:
        values = [r[key] for r in results if r[key] is not None]
        summary[key] = sum(values) / len(values) if values else None
    extinct = [r["first_extinction"] for r in results if r["first_extinction"] is not None]
    summary["runs_with_extinction"] = len(extinct)
    summary["mean_first_extinction"] = sum(extinct) / len(extinct) if extinct else None
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--ticks", type=int, default=2000)
    parser.add_argument("--override", action="append", default=[], help="config/law key=value (JSON value)")
    parser.add_argument("--json", help="write per-seed results and summary to this file")
    args = parser.parse_args(argv)
    overrides = dict(parse_override(item) for item in args.override)

    results = []
    for seed in args.seeds:
        result = run(seed, args.ticks, overrides)
        results.append(result)
        print(
            "seed %-3d gain %6.1f pop %3d  energy %6.1f  intake %.3f  life %6.1f  species %3d  H %.2f  archs %d  gen %4d  comp %5.1f  mut %s  restore %4d  %.1fs"
            % (
                seed, result["evolved_gain"], result["population"], result["mean_energy"], result["intake_per_org_tick"],
                result["mean_lifespan"], result["species_alive"], result["species_entropy"],
                result["arch_types"], result["max_generation"], result["mean_components"],
                "%.3f" % result["mean_mutation_rate"] if result["mean_mutation_rate"] is not None else "  -  ",
                result["restorations"], result["runtime_s"],
            ),
            flush=True,
        )
    summary = summarise(results)
    print("MEAN " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()}))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump({"overrides": overrides, "results": results, "summary": summary}, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
