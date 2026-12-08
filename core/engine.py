"""World/execution engine for ARTIM (single organism only).

Since v2.0.0-alpha.4 the program is about ONE organism. The engine runs one
of two modes (``evolution_mode`` in ``config.json``):

* ``"v2"`` (default) - the ARTIM v2 single learner (numpy brain, curriculum
  world, see ``core/v2_runner.py``);
* ``"single_learner"`` - the v0.17 «یادگیرنده» single organism.

All population, evolution, open-mode, species and founder code from v0.1-v2.0.0-alpha.3
was removed; it lives in git history (before the v2.0.0-alpha.4 commit).
"""

import os
import random
import time

from cognition.contract import Limits
from cognition.registry import architecture_types, create_architecture
from core.config import load_config
from core.laws import WorldLaws
from core.observation import ObservationRecorder
from core.paths import resolve_path
from core.sandbox import Sandbox  # noqa: F401 - used by the single-learner mixin
from core.single_learner import SingleLearnerMixin
from entity.organism import Organism
from storage.archive import ArchiveStore
from storage.history import BoundedIdSet, HistoryManager
from storage.persistence import Persistence
from world.ecology import ECOLOGY_DEFAULTS, ResourceEcology
from world.environment import Environment
from world.signals import SignalField
from world.traces import TraceField

MODES = ("v2", "single_learner")
DEFAULT_MODE = "v2"


def fresh_seed() -> int:
    """A new random seed from the OS (falls back to the clock)."""
    try:
        return int.from_bytes(os.urandom(4), "big")
    except (NotImplementedError, OSError):  # pragma: no cover - very old platforms
        return int(time.time() * 1000) & 0xFFFFFFFF


def resolve_seed(config, seed):
    """Fixed ``open_seed`` in the config wins, then the given seed, then random."""
    fixed = config.get("open_seed")
    if fixed is not None and str(fixed).strip() not in ("", "null", "None"):
        try:
            return int(fixed)
        except (TypeError, ValueError):
            pass
    if seed is not None:
        return int(seed)
    return fresh_seed()


def resolve_mode(config):
    mode = str(config.get("evolution_mode", DEFAULT_MODE)).lower()
    return mode if mode in MODES else DEFAULT_MODE


class SimulationEngine(SingleLearnerMixin):
    def __init__(self, config_path="config.json", seed=None, archive=None, config_overrides=None):
        self.config_path = config_path
        self.config = load_config(config_path)
        if config_overrides:
            self.config.update(config_overrides)
        self.evolution_mode = resolve_mode(self.config)
        self.config["evolution_mode"] = self.evolution_mode
        if self.evolution_mode == "single_learner":
            # v0.17: the single learner has its own world defaults (sl_overrides)
            defaults = self.config.get("sl_overrides") or {}
            if isinstance(defaults, dict):
                for key, value in defaults.items():
                    if config_overrides and key in config_overrides:
                        continue
                    self.config[key] = value
        self.laws = WorldLaws(config_path)
        self.seed = resolve_seed(self.config, seed)
        self.rng = random.Random(self.seed)
        # The world layout gets its own private stream so identical seeds
        # reproduce the same world.
        self.world_rng = random.Random(self.seed)
        self.limits = Limits.from_config(self.config)

        self.rich_world = bool(self.config.get("rich_world", True))
        self.env = Environment(
            width=self._int_config("world_width", 50),
            height=self._int_config("world_height", 50),
            rng=self.world_rng,
            rich_world=self.rich_world,
            topology=str(self.config.get("world_topology", "torus")),
        )
        self._configure_rich_world()
        self._configure_ecology()
        self.observation = ObservationRecorder(band=self._int_config("edge_band", 2))
        self._init_signals()
        self._init_traces()
        self.organisms = []
        self.dead_organisms = []
        self.history = HistoryManager(dead_limit=self._int_config("dead_archive_limit", 500))
        self.error_log = []
        self._archived = BoundedIdSet(self._int_config("archived_id_limit", 5000))
        self.tick_count = 0
        self.running = False
        self.last_step_seconds = 0.0
        self.max_organisms = 1
        self.archive = archive or ArchiveStore(
            directory=resolve_path(self.config.get("archive_dir", "archive")),
            enabled=bool(self.config.get("archive_enabled", True)),
        )

        # v0.17: single_learner mode (the one mode with a reward; see docs)
        self._init_single_learner()
        # v2.0: ARTIM v2 (numpy brain, curriculum world); numpy is imported lazily
        self.v2_mode = self.evolution_mode == "v2"
        self.v2 = None

        self.initialize_world()

    # ------------------------------------------------------------- bootstrap
    def _int_config(self, key, default):
        try:
            return int(self.config.get(key, default))
        except (TypeError, ValueError):
            return default

    def _float_law(self, key, default):
        try:
            value = self.laws.get_law(key)
            return float(default if value is None else value)
        except (TypeError, ValueError):
            return float(default)

    def _init_signals(self):
        """Attach a signal field to the environment (the organism's own sounds)."""
        radius = float(self.config.get("signal_radius", self.config.get("social_radius", 5)) or 5)
        duration = max(1, self._int_config("signal_duration", 5))
        self.signal_emit_cost = max(0.0, float(self.config.get("signal_emit_cost", 0.5) or 0.0))
        self.signal_emit_threshold = float(self.config.get("signal_emit_threshold", 0.33) or 0.33)
        self.social_radius = max(0.0, radius)
        self.env.signals = SignalField(sense_radius=self.social_radius, default_duration=duration)
        self.env.social_radius = self.social_radius
        self.env.signal_emit_cost = self.signal_emit_cost
        self.env.signal_emit_threshold = self.signal_emit_threshold
        self.env.signal_duration = duration
        self.env.current_tick = 0

    def _init_traces(self):
        """Ground marks / pheromone field + body-action physics knobs (v0.15)."""
        duration = max(1, self._int_config("trace_duration", 40))
        decay = float(self.config.get("trace_decay", 0.97) or 0.97)
        self.env.traces = TraceField(
            sense_radius=self.social_radius,
            default_duration=duration,
            decay=decay,
        )
        self.env.action_counts = {"mark": 0, "pickup": 0, "drop": 0, "emit": 0}
        self.env.body_action_threshold = float(self.config.get("body_action_threshold", 0.5) or 0.5)
        self.env.mark_cost = max(0.0, float(self.config.get("mark_cost", 0.4) or 0.0))
        self.env.pickup_cost = max(0.0, float(self.config.get("pickup_cost", 0.3) or 0.0))

    def _configure_ecology(self, regenerate=True):
        """v0.16 persistent resource patches (physics). Off = old uniform spawn."""
        enabled = self.config.get("resource_ecology", False)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in ("1", "true", "yes", "on")
        if not enabled:
            self.env.ecology = None
            return None
        params = {key: self.config.get(key) for key in ECOLOGY_DEFAULTS}
        self.env.ecology = ResourceEcology(params)
        if regenerate:
            self.env.ecology.generate(self.env)
        return self.env.ecology

    def _configure_rich_world(self):
        """Apply v0.13 rich-world config onto the environment (physics only)."""
        env = self.env
        env.rich_world = bool(getattr(self, "rich_world", False))
        env.terrain_blob_count = max(0, self._int_config("terrain_blob_count", 8))
        env.hazard_drain = max(0.0, float(self.config.get("hazard_drain", 1.0) or 0.0))
        env.day_length = max(1, self._int_config("day_length", 100))
        env.night_metabolism_bonus = max(0.0, float(self.config.get("night_metabolism_bonus", 0.5) or 0.0))
        env.storm_interval = max(0, self._int_config("storm_interval", 200))
        env.storm_drain = max(0.0, float(self.config.get("storm_drain", 2.0) or 0.0))
        env.storm_duration = max(0, self._int_config("storm_duration", 0))
        # resource-kind weights are config knobs (gentler world: less toxic)
        weights = {
            "food": self.config.get("food_weight"),
            "rich": self.config.get("rich_food_weight"),
            "toxic": self.config.get("toxic_weight"),
        }
        for kind, weight in weights.items():
            if weight is None or kind not in env.resource_table:
                continue
            try:
                env.resource_table[kind]["weight"] = max(0.0, float(weight))
            except (TypeError, ValueError):
                pass
        if env.rich_world and not env.terrain:
            env.regenerate_terrain()

    def _publish_social_state(self):
        """Advance the signal/trace fields one tick (the one organism's own marks)."""
        self.env.current_tick = int(self.tick_count)
        topology = self.env.topology
        self.env.social_radius = self.social_radius
        self.env.signal_emit_cost = self.signal_emit_cost
        self.env.signal_emit_threshold = self.signal_emit_threshold
        if getattr(self.env, "signals", None) is not None:
            self.env.signals.topology = topology
            self.env.signals.tick(self.tick_count)
        if getattr(self.env, "traces", None) is not None:
            self.env.traces.topology = topology
            self.env.traces.tick(self.tick_count)

    def initialize_world(self):
        self.organisms = []
        self.dead_organisms = []
        if getattr(self, "rich_world", False):
            self.env.rich_world = True
            self._configure_rich_world()
            self.env.regenerate_terrain()
            self.env.resources.clear()
            self.env.resource_kinds.clear()
            self.env.storm_until = 0
        if getattr(self.env, "signals", None) is not None:
            self.env.signals = type(self.env.signals)(
                sense_radius=self.social_radius,
                default_duration=getattr(self.env, "signal_duration", 5),
            )
        self._init_traces()
        self._archived = BoundedIdSet(self._archived.limit)
        self.observation = ObservationRecorder(band=self._int_config("edge_band", 2))
        if self.env.move_stats is not None:
            self.env.move_stats = {"attempted": 0, "moved": 0, "edge_hit": 0, "blocked": 0}
        if self._configure_ecology() is not None:
            self.env.ecology.seed(self.env, self._int_config("initial_resources", 40))
        else:
            self.env.spawn_resources(count=self._int_config("initial_resources", 40))
        if self.v2_mode:
            from core.v2_runner import V2Runner  # lazy: needs numpy

            self.v2 = V2Runner(self.config, seed=self.seed)
            return
        self._sl_initialize()

    def spawn_organism(self, x, y, arch_type=None, energy=None, architecture=None, origin="created",
                       parents=None, generation=None):
        """Create THE organism with the given brain. A second one is refused."""
        if len(self.organisms) >= self.max_organisms:
            return self.organisms[0]
        parents = [str(item) for item in (parents or []) if item]
        if energy is None:
            energy = self._float_law("organism_start_energy", 100)
        if architecture is None and arch_type:
            architecture = create_architecture(arch_type, limits=self.limits)
        arch_origin = {"origin": str(origin), "parents": list(parents), "tick": self.tick_count}
        organism = Organism(
            x=x,
            y=y,
            energy=energy,
            generation=1 if generation is None else int(generation),
            parents=parents,
            architecture=architecture,
            limits=self.limits,
            metabolic_cost=int(round(self._float_law("energy_depletion_rate", 2))),
            energy_per_resource=int(round(self._float_law("energy_per_resource", 3))),
            architecture_history_limit=max(1, self._int_config("architecture_history_limit", 8)),
            memory_working=max(1, self._int_config("memory_working", 8)),
            memory_episodes=max(1, self._int_config("memory_episodes", 64)),
            memory_archive=max(0, self._int_config("memory_archive", 32)),
            arch_origin=arch_origin,
            tick=self.tick_count,
        )
        organism.x, organism.y = self.env.normalize_pos((organism.x, organism.y))
        self.organisms.append(organism)
        return organism

    # --------------------------------------------------------------- objects
    def add_object(self, x, y, kind="wall"):
        return self.env.add_object((int(x), int(y)), kind)

    def remove_object(self, x, y):
        self.env.remove_object((int(x), int(y)))

    # ------------------------------------------------------------------ tick
    def step(self):
        if self.v2_mode:
            self.tick_count += 1
            self.v2.step()
            self.last_step_seconds = self.v2.last_step_seconds
            return None
        return self._sl_step()

    def _archive(self, organism, error=None):
        """Record one finished life of the single organism."""
        if organism.id in self._archived:
            return
        self._archived.add(organism.id)
        record = organism.to_dict()
        if error:
            record["error"] = error
        record["died_tick"] = self.tick_count
        cause = "error" if error else ("starvation" if organism.energy <= 0 else "unknown")
        self.history.archive_organism(record)
        self.dead_organisms.append(record)
        if len(self.dead_organisms) > 500:
            del self.dead_organisms[: len(self.dead_organisms) - 500]
        self.archive.append(
            "organisms",
            {
                "id": organism.id,
                "tick": self.tick_count,
                "cause": cause,
                "life": organism.generation,
                "arch_type": organism.arch_type,
                "record": record,
            },
        )

    def _record_error(self, organism, summary, context="step"):
        self.error_log.append(
            {
                "tick": self.tick_count,
                "organism_id": organism.id,
                "arch_type": organism.arch_type,
                "context": context,
                "error": summary,
            }
        )
        self.error_log = self.error_log[-200:]

    # ------------------------------------------------------------- reporting
    def get_organism(self, organism_id):
        for organism in self.organisms:
            if organism.id == organism_id:
                return organism
        return None

    def architecture_types(self):
        return architecture_types()

    # ------------------------------------------------------------- persist
    def to_dict(self):
        state = {
            "arch_version": "2.0",
            "mode": self.evolution_mode,
            "tick_count": self.tick_count,
            "laws": self.laws.to_dict(),
            "environment": self.env.to_dict(),
            "observation": self.observation.to_dict() if getattr(self, "observation", None) is not None else None,
            "organisms": [organism.to_dict() for organism in self.organisms],
            "dead_organisms": self.dead_organisms[-100:],
        }
        if not self.v2_mode:
            state["single_learner"] = self.sl_to_dict()
        if self.v2_mode and self.v2 is not None:
            state["v2"] = self.v2.to_dict()
        signals = getattr(self.env, "signals", None)
        if signals is not None:
            state["signals"] = signals.to_dict()
        traces = getattr(self.env, "traces", None)
        if traces is not None:
            state["traces"] = traces.to_dict()
        if getattr(self.env, "action_counts", None) is not None:
            state["action_counts"] = dict(self.env.action_counts)
        state["signal_emit_cost"] = self.signal_emit_cost
        state["social_radius"] = self.social_radius
        return state

    def from_dict(self, data):
        data = data or {}
        try:
            self.tick_count = int(data.get("tick_count", 0))
        except (TypeError, ValueError):
            self.tick_count = 0
        self.laws.from_dict(data.get("laws", {}))
        environment = data.get("environment")
        if isinstance(environment, dict):
            self.env.from_dict(environment)
        if isinstance(data.get("observation"), dict):
            self.observation = ObservationRecorder()
            self.observation.load(data["observation"])
        if isinstance(data.get("traces"), dict):
            try:
                self.env.traces = TraceField.from_dict(data["traces"])
            except Exception:  # noqa: BLE001 - a bad trace field must not stop loading
                pass
        if isinstance(data.get("action_counts"), dict):
            if getattr(self.env, "action_counts", None) is None:
                self.env.action_counts = {}
            self.env.action_counts.update({str(k): int(v) for k, v in data["action_counts"].items()})
        if isinstance(data.get("signals"), dict):
            self.env.signals = SignalField.from_dict(data["signals"])
            self.env.social_radius = float(data.get("social_radius", self.social_radius))
            self.social_radius = self.env.social_radius
            try:
                self.signal_emit_cost = float(data.get("signal_emit_cost", self.signal_emit_cost))
            except (TypeError, ValueError):
                pass
            self.env.signal_emit_cost = self.signal_emit_cost
        self.organisms = []
        self._archived = BoundedIdSet(self._archived.limit)
        for organism_data in data.get("organisms") or []:
            if not isinstance(organism_data, dict):
                continue
            try:
                self.organisms.append(Organism.from_dict(organism_data, limits=self.limits))
            except Exception as exc:  # a corrupt organism must not kill the world
                self.error_log.append(
                    {"tick": self.tick_count, "organism_id": organism_data.get("id"), "error": str(exc)}
                )
        self.dead_organisms = [item for item in (data.get("dead_organisms") or []) if isinstance(item, dict)]
        for item in self.dead_organisms:
            identifier = item.get("id")
            if identifier:
                self._archived.add(identifier)
        if isinstance(data.get("v2"), dict) and self.v2_mode and self.v2 is not None:
            self.v2.load(data["v2"])
        if isinstance(data.get("single_learner"), dict) and not self.v2_mode:
            self.sl_from_dict(data["single_learner"])

    def save_snapshot(self, filepath="save_state.json"):
        filepath = resolve_path(filepath)
        self.archive.flush()
        state = self.to_dict()
        self.history.push_snapshot(state)
        return Persistence.save_state(filepath, state)

    def load_snapshot(self, filepath="save_state.json"):
        filepath = resolve_path(filepath)
        state = Persistence.load_state(filepath)
        if state:
            self.from_dict(state)
            return True
        return False
