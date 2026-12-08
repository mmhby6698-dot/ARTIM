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
    "initial_resources": 48,
    "initial_organisms": 10,
    "tick_interval_ms": 200,
    "resource_spawn_rate": 7,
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
    # v0.9 evolution. Founder diversity is on by default (measured: evolved
    # foraging 23.7 -> 166 energy/lifetime). Self-adaptive mutation and the hall
    # of fame are opt-in: they showed no measurable benefit in the benchmark.
    "initial_arch_mix": ["graph", "rule_table", "state_machine", "reflex", "composite", "planner", "adaptive"],
    "mutation_self_adaptive": False,
    "mutation_rate_tau": 0.2,
    "mutation_rate_min": 0.02,
    "mutation_rate_max": 0.8,
    "hall_of_fame_enabled": False,
    "hall_of_fame_size": 30,
    "selection_tournament_size": 3,
    "fitness_offspring_bonus": 50.0,
    "restore_mutation": True,
    # v0.10 champions / rebirth / colours
    "champions_dir": "champions",
    "champion_autosave_interval": 0,
    "champion_autosave_on_extinction": True,
    "rebirth_on_extinction": True,
    "rebirth_count": 10,
    "rebirth_mutation_rate": 0.2,
    # v0.11 open-ended evolution («تکامل آزاد»): "classic" (default) | "open"
    "evolution_mode": "classic",
    "open_seed": None,
    "open_initial_organisms": 40,
    "open_reseed_count": 10,
    "open_mutation_rate": 0.3,
    "open_mutation_enabled": True,
    "open_reseed_strategy": "longest",
    "open_brain_cost": 0.0,
    "open_reproduce_gate": True,
    # v0.16.1 physical fission (open mode): brain gate off by default
    "open_brain_reproduce": False,
    "open_fission_energy": 200,
    "open_fission_child_fraction": 0.5,
    "open_species_threshold": 4.0,
    "open_founder_connections": 2,
    "open_world_laws": {},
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
    "contact_energy_enabled": True,
    "contact_ratio": 1.25,
    "contact_steal": 4.0,
    "contact_fraction": 0.08,
    "rich_brain_cost": 0.02,
    "open_reseed_energy": 130,
    "food_weight": 0.72,
    "rich_food_weight": 0.22,
    "toxic_weight": 0.06,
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
    # v0.16 torus + persistent ecology + observation
    "world_topology": "torus",
    "edge_band": 2,
    "resource_ecology": False,
    "storm_duration": 0,
    "open_parent_energy_topup": False,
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
    "open_overrides": {"world_width": 100, "world_height": 100, "initial_resources": 300, "max_organisms": 500, "resource_ecology": True, "storm_duration": 60},
    # v0.17 single_learner mode (the ONE mode with a reward signal)
    "sl_overrides": {"world_width": 200, "world_height": 200, "initial_resources": 1200, "max_organisms": 1,
                     "resource_ecology": True, "storm_duration": 60, "ecology_patch_count": 56,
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
