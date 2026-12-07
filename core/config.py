"""Single source of truth for configuration keys and their safe defaults.

v0.1 ignored most of ``config.json``. Every key is now read with a default, so
an old config file keeps working and a missing file cannot crash the world.
"""

import json
import os

from core.paths import resolve_path

DEFAULT_CONFIG = {
    # world
    "world_width": 50,
    "world_height": 50,
    "initial_resources": 40,
    "initial_organisms": 10,
    "tick_interval_ms": 200,
    "resource_spawn_rate": 5,
    "organism_start_energy": 100,
    "energy_depletion_rate": 2,
    "reproduction_energy_threshold": 150,
    "mutation_rate": 0.2,
    # v0.2 resource control
    "max_organisms": 200,
    "architecture_store_dir": "architectures",
    "architecture_history_limit": 8,
    "max_components": 64,
    "max_connections": 256,
    "max_steps_per_tick": 256,
    "max_memory_capacity": 256,
    "max_expression_length": 500,
    "max_expression_depth": 32,
    # v0.3 evolution
    "multi_parent_chance": 0.25,
    "mating_radius": 3,
    "diversity_preference": 0.7,
    "species_floor": 10,
    "species_registry_limit": 200,
    "genealogy_memory_limit": 20000,
    "dead_archive_limit": 500,
    "archived_id_limit": 5000,
    "archive_dir": "archive",
    "archive_enabled": True,
    "hybrid_evaluation": True,
    "hybrid_evaluation_ticks": 20,
    # v0.8 memory and multiverse
    "memory_working": 8,
    "memory_episodes": 64,
    "memory_archive": 32,
    "multiverse_dir": "multiverse_worlds",
    # v0.7 metacognition and isolation
    "metacognition_experiment_ticks": 30,
    "metacognition_margin": 0.05,
    "security_timeout": 2.0,
}


def load_config(path="config.json"):
    """Load config, layering a file over the defaults; never raises."""
    config = dict(DEFAULT_CONFIG)
    path = resolve_path(path)
    if not path or not os.path.exists(path):
        return config
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        print("Error loading config: %s" % exc)
        return config
    if isinstance(data, dict):
        config.update(data)
    return config
