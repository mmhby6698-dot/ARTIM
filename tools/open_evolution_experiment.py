"""Open-evolution experiment runner (v0.11).

Runs the open mode for several *fresh random* seeds (or the seeds you pass),
together with two controls on the same seeds:

* ``no_mutation``  - offspring and reseeds are exact copies (no variation);
* ``random_reseed`` - after extinction a random organism of the era seeds the
  next era instead of the longest-lived one (no selection by the user's rule).

Nothing here feeds back into the simulation: it only reads the per-era
statistics the engine records.

    python tools/open_evolution_experiment.py --runs 3 --ticks 20000 --max-eras 50
    python tools/open_evolution_experiment.py --seeds 11 22 33 --law resource_spawn_rate=20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.engine import SimulationEngine  # noqa: E402
from core.open_evolution import fresh_seed  # noqa: E402
from storage.archive import ArchiveStore  # noqa: E402

VARIANTS = {
    "open": {},
    "no_mutation": {"open_mutation_enabled": False},
    "random_reseed": {"open_reseed_strategy": "random"},
}


def run(seed, ticks, variant="open", laws=None, max_eras=None, extra=None):
    overrides = {"evolution_mode": "open", "champions_dir": tempfile.mkdtemp(prefix="open_exp_"),
                 "champion_autosave_on_extinction": False}
    overrides.update(extra or {})
    overrides.update(VARIANTS[variant])
    if laws:
        overrides["open_world_laws"] = dict(laws)
    engine = SimulationEngine(seed=seed, archive=ArchiveStore(directory=tempfile.gettempdir(), enabled=False),
                              config_overrides=overrides)
    started = time.time()
    for _ in range(int(ticks)):
        engine.step()
        if max_eras and len(engine.open_era_stats) >= max_eras:
            break
    rows = list(engine.open_era_stats)
    if any(o.alive for o in engine.organisms):
        current = engine.open_current_era_stats()
        current["reseed_source"] = "(running)"
        rows.append(current)
    tree = engine.open_species_tree_summary()
    return {"seed": seed, "variant": variant, "ticks": engine.tick_count, "seconds": round(time.time() - started, 1),
            "eras": rows, "species": tree, "alive_at_end": sum(1 for o in engine.organisms if o.alive)}


def _mean(values):
    values = list(values)
    return round(sum(values) / len(values), 1) if values else 0.0


def summarise(result, window=10):
    eras = [row for row in result["eras"] if row.get("deaths")]
    first, last = eras[:window], eras[-window:]
    return {
        "seed": result["seed"], "variant": result["variant"], "eras": len(result["eras"]),
        "first_max": _mean(r["max_lifespan"] for r in first), "last_max": _mean(r["max_lifespan"] for r in last),
        "first_mean": _mean(r["mean_lifespan"] for r in first), "last_mean": _mean(r["mean_lifespan"] for r in last),
        "best": max((r["max_lifespan"] for r in eras), default=0),
        "first_dur": _mean(r["duration"] for r in first), "last_dur": _mean(r["duration"] for r in last),
        "first_conn": _mean(r["best_connections"] for r in first), "last_conn": _mean(r["best_connections"] for r in last),
        "last_hidden": _mean(r["best_hidden_nodes"] for r in last),
        "max_gen": max((r["max_generation"] for r in eras), default=0),
        "species": result["species"]["species_total"], "descended": result["species"]["descended"],
        "roots": len(result["species"]["roots"]), "alive_at_end": result["alive_at_end"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--ticks", type=int, default=20000)
    parser.add_argument("--max-eras", type=int, default=50)
    parser.add_argument("--law", action="append", default=[], help="world law override, e.g. resource_spawn_rate=20")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    parser.add_argument("--set", action="append", default=[], help="config override, e.g. open_reseed_count=30")
    parser.add_argument("--out", default=None, help="write the full JSON here")
    args = parser.parse_args(argv)
    laws = {}
    for item in args.law:
        key, _, value = item.partition("=")
        laws[key] = float(value) if "." in value else int(value)
    extra = {}
    for item in args.set:
        key, _, value = item.partition("=")
        extra[key] = json.loads(value) if value[:1] in "0123456789-[{tf\"n" else value
    seeds = args.seeds or [fresh_seed() for _ in range(args.runs)]
    results, table = [], []
    for seed in seeds:
        for variant in args.variants:
            result = run(seed, args.ticks, variant, laws, max_eras=args.max_eras, extra=extra)
            results.append(result)
            row = summarise(result)
            table.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump({"laws": laws, "config": extra, "ticks": args.ticks, "results": results, "table": table}, handle)
    return table


if __name__ == "__main__":
    main()
