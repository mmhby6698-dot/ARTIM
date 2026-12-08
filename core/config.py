"""Single source of truth for configuration keys and their safe defaults.

v0.1 ignored most of ``config.json``. Every key is now read with a default, so
an old config file keeps working and a missing file cannot crash the world.
"""

import json
import os

from core.paths import resolve_path

DEFAULT_CONFIG = {
    # world
    # brains: autosave every N minutes (and on close); keep the newest K autosaves
    "brain_autosave_minutes": 10,
    "brain_autosave_keep": 5,
    "world_width": 50,
    "world_height": 50,
    "initial_resources": 48,
    "tick_interval_ms": 200,
    "resource_spawn_rate": 7,
    "organism_start_energy": 100,
    "energy_depletion_rate": 2,
    # v0.2 resource control
    "architecture_store_dir": "architectures",
    "architecture_history_limit": 8,
    "max_components": 64,
    "max_connections": 256,
    "max_steps_per_tick": 256,
    "max_memory_capacity": 256,
    "max_expression_length": 500,
    "max_expression_depth": 32,
    # v0.3 evolution
    # v0.9 evolution. Founder diversity is on by default (measured: evolved
    # foraging 23.7 -> 166 energy/lifetime). Self-adaptive mutation and the hall
    # of fame are opt-in: they showed no measurable benefit in the benchmark.
    # v0.10 champions / rebirth / colours
    # mode: "v2" (default, ARTIM v2 single learner) | "single_learner" (v0.17)
    "evolution_mode": "v2",
    "open_seed": None,
    # v0.16.1 physical fission (open mode): brain gate off by default
    # v0.12 communication physics (no fitness / no reward)
    "signal_radius": 5,
    "social_radius": 5,
    "signal_duration": 5,
    "signal_emit_cost": 0.5,
    "signal_emit_threshold": 0.33,
    # v0.13 richer world physics (no fitness)
    "rich_world": True,
    "terrain_blob_count": 8,
    "hazard_drain": 0.5,
    "day_length": 100,
    "night_metabolism_bonus": 0.25,
    "storm_interval": 400,
    "storm_drain": 1.0,
    "rich_brain_cost": 0.02,
    "food_weight": 0.72,
    "rich_food_weight": 0.22,
    "toxic_weight": 0.06,
    "dead_archive_limit": 500,
    "archived_id_limit": 5000,
    "archive_dir": "archive",
    "archive_enabled": True,
    # v0.8 memory and multiverse
    "memory_working": 8,
    "memory_episodes": 64,
    "memory_archive": 32,
    # v0.7 metacognition and isolation
    "metacognition_experiment_ticks": 30,
    "metacognition_margin": 0.05,
    "security_timeout": 2.0,
    # v0.16 torus + persistent ecology + observation
    "world_topology": "torus",
    "edge_band": 2,
    "resource_ecology": False,
    "storm_duration": 0,
    "ecology_patch_count": 14,
    "ecology_patch_radius": 6,
    "ecology_cell_cap": 30,
    "ecology_regrowth_interval": 5,
    "ecology_regrowth_cells": 3,
    "ecology_regrowth_amount": 8,
    "ecology_season_length": 2000,
    "ecology_season_amplitude": 0.6,
    "ecology_drift_interval": 40,
    "ecology_drift_fraction": 0.5,
    "ecology_turn_chance": 0.08,
    "ecology_rich_patch_fraction": 0.2,
    "ecology_toxic_patch_fraction": 0.15,
    "ecology_background_spawn": 1,
    "ecology_background_interval": 10,
    "ecology_decay_interval": 20,
    "ecology_decay_amount": 1,
    # v0.17 single_learner mode (the ONE mode with a reward signal)
    "sl_overrides": {"world_width": 200, "world_height": 200, "initial_resources": 1200, "resource_ecology": True, "storm_duration": 60, "ecology_patch_count": 56,
                     "ecology_background_spawn": 4, "max_connections": 20000, "max_components": 512,
                     "rich_world": True},
    "sl_learning": True,
    "sl_lr": 0.005,
    "sl_mutation_rate": 0.3,
    "sl_death_reward": -5.0,
    "sl_reward_scale": 10.0,
    "sl_start_energy": 150.0,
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
