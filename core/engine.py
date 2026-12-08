"""World/execution engine.

The engine knows nothing about graphs, rules, states or any other cognitive
form; it ticks organisms through the contract, applies world laws, records
genealogy and archives every death. v0.3 adds multi-parent recombination,
species tracking, a durable archive and an optional diversity floor.
"""

import random
import time

from cognition.contract import Limits
from cognition.hybrid import AcceptancePolicy
from cognition.registry import architecture_from_dict, architecture_types, create_architecture
from cognition.species import SpeciesRegistry, species_signature
from core.champions import ChampionMixin
from core.config import load_config
from core.open_evolution import OpenEvolutionMixin, resolve_open_seed
from core.single_learner import SingleLearnerMixin
from core.paths import resolve_path
from core.laws import WorldLaws
from core.sandbox import Sandbox
from entity.evolution import EvolutionSystem
from entity.organism import Organism
from entity.selection import HallOfFame, adapt_mutation_rate, fitness_of, tournament
from storage.archive import ArchiveStore
from storage.genealogy import Genealogy
from storage.history import BoundedIdSet, HistoryManager
from storage.persistence import Persistence
from world.environment import Environment
from core.observation import ObservationRecorder
from world.ecology import ECOLOGY_DEFAULTS, ResourceEcology
from world.signals import SignalField
from world.traces import TraceField
from world.rich import contact_transfer


class SimulationEngine(ChampionMixin, OpenEvolutionMixin, SingleLearnerMixin):
    def __init__(self, config_path="config.json", seed=None, archive=None, config_overrides=None):
        self.config_path = config_path
        self.config = load_config(config_path)
        if config_overrides:
            self.config.update(config_overrides)
        # v0.16: open mode gets its own (larger, ecological) world defaults.
        # Explicit config_overrides still win.
        mode_name = str(self.config.get("evolution_mode", "classic")).lower()
        if mode_name in ("open", "single_learner"):
            # v0.17: single_learner has its own world defaults (sl_overrides)
            key_name = "open_overrides" if mode_name == "open" else "sl_overrides"
            open_defaults = self.config.get(key_name) or {}
            if isinstance(open_defaults, dict):
                for key, value in open_defaults.items():
                    if config_overrides and key in config_overrides:
                        continue
                    self.config[key] = value
        self.laws = WorldLaws(config_path)
        # v0.11: an open-evolution world gets a fresh random seed unless one is
        # given explicitly or fixed in config (``open_seed``). It is recorded.
        if str(self.config.get("evolution_mode", "classic")).lower() in ("open", "single_learner", "v2"):
            seed = resolve_open_seed(self.config, seed)
        self.seed = seed
        self.rng = random.Random(seed)
        # The world layout gets its own private stream so identical seeds
        # reproduce the same world without shifting the evolution stream.
        self.world_rng = random.Random(seed)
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
        # v0.12 communication physics (local decaying pulses + human broadcast)
        self._init_signals()
        self._init_traces()
        self.organisms = []
        self.dead_organisms = []
        self.history = HistoryManager(dead_limit=self._int_config("dead_archive_limit", 500))
        self.lineage_events = []
        self.error_log = []
        self._archived = BoundedIdSet(self._int_config("archived_id_limit", 5000))
        self._archived_species = set()
        self.tick_count = 0
        self.running = False
        self.last_step_seconds = 0.0
        self.max_organisms = max(1, self._int_config("max_organisms", 200))

        self.genealogy = Genealogy(memory_limit=self._int_config("genealogy_memory_limit", 20000))
        self.species = SpeciesRegistry(limit=self._int_config("species_registry_limit", 200))
        self.archive = archive or ArchiveStore(
            directory=resolve_path(self.config.get("archive_dir", "archive")),
            enabled=bool(self.config.get("archive_enabled", True)),
        )
        self.species_floor = max(0, self._int_config("species_floor", 10))
        self.hybrid_evaluation = bool(self.config.get("hybrid_evaluation", True))
        self.hybrid_evaluation_ticks = max(5, self._int_config("hybrid_evaluation_ticks", 20))

        # v0.9 evolution settings (all in config.json; see README «تکامل ۰.۹»)
        self.mutation_self_adaptive = bool(self.config.get("mutation_self_adaptive", False))
        self.mutation_adaptation = {
            "tau": float(self.config.get("mutation_rate_tau", 0.2)),
            "low": float(self.config.get("mutation_rate_min", 0.02)),
            "high": float(self.config.get("mutation_rate_max", 0.8)),
        }
        self.hall_of_fame_enabled = bool(self.config.get("hall_of_fame_enabled", False))
        self.hall_of_fame = HallOfFame(limit=max(1, self._int_config("hall_of_fame_size", 30)))
        self.selection_tournament_size = max(1, self._int_config("selection_tournament_size", 3))
        self.fitness_offspring_bonus = float(self.config.get("fitness_offspring_bonus", 50.0))
        self.restore_mutation = bool(self.config.get("restore_mutation", True))
        self.elite_restorations = 0

        # v0.10: champions, rebirth after extinction, species colours
        self._init_champions()
        # v0.11: open-ended evolution mode (single founder, no goal)
        self._init_open_evolution()
        # v0.17: single_learner mode (the one mode with a reward; see docs)
        self._init_single_learner()
        # v2.0: ARTIM v2 (numpy brain, curriculum world); numpy is imported lazily
        self.v2_mode = str(self.config.get("evolution_mode", "classic")).lower() == "v2"
        self.v2 = None
        if self.v2_mode:
            self.evolution_mode = "v2"
            self.open_mode = False
            self.species_floor = 0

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
        """Attach a signal field to the environment (physics only, no fitness)."""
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
        self.env.organism_positions = []
        self.env.current_tick = 0
        self.env.signal_emit_meta = self._signal_emit_meta

    def _init_traces(self):
        """Ground marks / pheromone field + body-action physics knobs (v0.15)."""
        duration = max(1, self._int_config("trace_duration", 40))
        decay = float(self.config.get("trace_decay", 0.97) or 0.97)
        self.env.traces = TraceField(
            sense_radius=self.social_radius,
            default_duration=duration,
            decay=decay,
        )
        self.env.action_counts = {
            "mark": 0, "push": 0, "pickup": 0, "drop": 0, "share": 0, "teach": 0, "emit": 0,
        }
        self.env.body_action_threshold = float(self.config.get("body_action_threshold", 0.5) or 0.5)
        self.env.mark_cost = max(0.0, float(self.config.get("mark_cost", 0.4) or 0.0))
        self.env.push_cost = max(0.0, float(self.config.get("push_cost", 0.6) or 0.0))
        self.env.push_target_cost = max(0.0, float(self.config.get("push_target_cost", 0.2) or 0.0))
        self.env.pickup_cost = max(0.0, float(self.config.get("pickup_cost", 0.3) or 0.0))
        self.env.share_energy_amount = max(0.0, float(self.config.get("share_energy_amount", 3.0) or 0.0))
        self.env.share_cost = max(0.0, float(self.config.get("share_cost", 0.2) or 0.0))
        self.env.teach_cost = max(0.0, float(self.config.get("teach_cost", 0.5) or 0.0))
        self.env.organism_by_id = {}
        self.open_natal_stm_frac = float(self.config.get("open_natal_stm_frac", 0.25) or 0.0)
        self.open_natal_stm_frac = max(0.0, min(1.0, self.open_natal_stm_frac))
        # soft society: parents keep more energy on birth (overlap), still true extinction reseeds
        self.open_birth_energy_fraction = float(self.config.get("open_birth_energy_fraction", 0.35) or 0.35)
        self.open_birth_energy_fraction = max(0.15, min(0.5, self.open_birth_energy_fraction))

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
        # v0.15.1: resource-kind weights are config knobs (gentler world: less toxic)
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
        self.contact_enabled = bool(self.config.get("contact_energy_enabled", True))
        self.contact_ratio = float(self.config.get("contact_ratio", 1.25) or 1.25)
        self.contact_steal = float(self.config.get("contact_steal", 4.0) or 0.0)
        self.contact_fraction = float(self.config.get("contact_fraction", 0.08) or 0.0)
        # open-mode brain tax: tiny default when rich world is on (still physics, not fitness)
        if env.rich_world and float(self.config.get("open_brain_cost", 0) or 0) == 0:
            # only set a tiny default if user left it at 0 and we are in open mode later
            self._rich_default_brain_cost = float(self.config.get("rich_brain_cost", 0.05) or 0.05)
        else:
            self._rich_default_brain_cost = 0.0
        if env.rich_world and not env.terrain:
            env.regenerate_terrain()

    def _resolve_contacts(self):
        """Same-cell energy transfer when one organism is clearly stronger."""
        if not getattr(self, "contact_enabled", False):
            return
        buckets = {}
        for organism in self.organisms:
            if not organism.alive:
                continue
            buckets.setdefault((organism.x, organism.y), []).append(organism)
        for group in buckets.values():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    da, db = contact_transfer(
                        a.energy, b.energy,
                        ratio=self.contact_ratio,
                        steal=self.contact_steal,
                        fraction=self.contact_fraction,
                    )
                    if da == 0 and db == 0:
                        continue
                    a.energy += da
                    b.energy += db
                    if a.energy <= 0:
                        a.alive = False
                    if b.energy <= 0:
                        b.alive = False


    def _open_natal_transfer(self, parent, child) -> None:
        """Physical natal proximity: weak STM value copy + gentler energy split (not culture download)."""
        frac = float(getattr(self, "open_natal_stm_frac", 0.0) or 0.0)
        pbrain = getattr(parent, "cognition", None)
        cbrain = getattr(child, "cognition", None)
        if frac > 0 and pbrain is not None and cbrain is not None:
            if getattr(pbrain, "stm_size", 0) > 0 and getattr(cbrain, "stm_size", 0) > 0:
                for sid in list(getattr(cbrain, "stm_values", {}) or {}):
                    if sid in getattr(pbrain, "stm_values", {}):
                        cbrain.stm_values[sid] = float(pbrain.stm_values.get(sid, 0.0)) * frac
            elif getattr(pbrain, "stm_size", 0) > 0 and getattr(cbrain, "stm_size", 0) == 0:
                # child has no slots yet: leave a teach_in pulse (one-tick sensor)
                vals = list((getattr(pbrain, "stm_values", {}) or {}).values())
                if vals:
                    child.teach_inbox = max(-1.0, min(1.0, float(vals[0]) * frac))
        # v0.16: the v0.15 "low parent energy top-up" created energy from nothing
        # only for organisms that had just reproduced -> a hidden reward. It is
        # now opt-in (default off) so open mode stays pure physics.
        if bool(self.config.get("open_parent_energy_topup", False)):
            keep = float(getattr(self, "open_birth_energy_fraction", 0.35) or 0.35)
            if parent.energy < 25 and parent.alive:
                parent.energy += min(10.0, 25.0 - parent.energy) * keep

    def _signal_emit_meta(self, organism):
        signature = getattr(organism, "species_signature", None)
        color = self.species_color(signature) if signature and hasattr(self, "species_color") else None
        return color, signature

    def _publish_social_state(self):
        """Refresh neighbour index and advance the signal/trace fields one tick."""
        self.env.current_tick = int(self.tick_count)
        living = [organism for organism in self.organisms if organism.alive]
        self.env.organism_positions = [(organism.x, organism.y, organism.id) for organism in living]
        self.env.organism_energies = {organism.id: float(organism.energy) for organism in living}
        self.env.organism_by_id = {organism.id: organism for organism in living}
        cells = {}
        for organism in living:
            cells.setdefault((organism.x, organism.y), []).append(organism.id)
        self.env.organism_cells = cells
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

    def inject_human_stimulus(self, value, x=None, y=None, duration=None, broadcast=False):
        """Place a human pulse in the world (broadcast or at a cell). Physics only."""
        if getattr(self.env, "signals", None) is None:
            self._init_signals()
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        duration = self.env.signal_duration if duration is None else max(1, int(duration))
        if broadcast or (x is None and y is None):
            pulse = self.env.signals.broadcast_human(value, tick=self.tick_count, duration=duration)
        else:
            x, y = self.env.normalize_pos((int(x if x is not None else 0), int(y if y is not None else 0)))
            self.env.signals.topology = self.env.topology
            pulse = self.env.signals.emit(
                int(x), int(y), value, tick=self.tick_count,
                source_id="human", kind="human", duration=duration,
            )
        self.lineage_events.append(
            {
                "tick": self.tick_count,
                "event": "human_stimulus",
                "value": pulse.get("value"),
                "x": pulse.get("x"),
                "y": pulse.get("y"),
                "kind": pulse.get("kind"),
                "duration": duration,
            }
        )
        self.lineage_events = self.lineage_events[-500:]
        return pulse

    def recent_signals(self, limit=40):
        signals = getattr(self.env, "signals", None)
        return signals.recent(limit) if signals is not None else []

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
            self.env.organism_positions = []
        if getattr(self.env, "traces", None) is not None:
            self._init_traces()
        elif not hasattr(self.env, "action_counts"):
            self._init_traces()
        self._archived = BoundedIdSet(self._archived.limit)
        self._archived_species = set()
        self.genealogy = Genealogy(memory_limit=self.genealogy.memory_limit)
        self.species = SpeciesRegistry(limit=self.species.limit)
        self.hall_of_fame = HallOfFame(limit=self.hall_of_fame.limit)
        self.elite_restorations = 0
        self.era = 1
        self.rebirths = 0
        self.best_ever = None
        self.observation = ObservationRecorder(band=self._int_config("edge_band", 2))
        if self.env.move_stats is not None:
            self.env.move_stats = {"attempted": 0, "moved": 0, "edge_hit": 0, "blocked": 0}
        if self._configure_ecology() is not None:
            self.env.ecology.seed(self.env, self._int_config("initial_resources", 40))
        else:
            self.env.spawn_resources(count=self._int_config("initial_resources", 40))
        if getattr(self, "v2_mode", False):
            from core.v2_runner import V2Runner  # lazy: needs numpy

            self.v2 = V2Runner(self.config, seed=self.seed)
            return
        if getattr(self, "single_mode", False):
            self._sl_initialize()
            return
        if getattr(self, "open_mode", False):
            self._open_initialize()
            return
        founders = self._founder_types()
        for index in range(self._int_config("initial_organisms", 10)):
            self.spawn_organism(
                self.rng.randint(0, self.env.width - 1),
                self.rng.randint(0, self.env.height - 1),
                arch_type=founders[index % len(founders)] if founders else None,
            )

    def _founder_types(self):
        """Founder architecture types (v0.9 ``initial_arch_mix``), round-robin.

        An empty/missing list keeps the v0.1-v0.8 behaviour (every founder uses
        the default graph). Unknown names are ignored.
        """
        mix = self.config.get("initial_arch_mix") or []
        if isinstance(mix, str):
            mix = [part.strip() for part in mix.split(",")]
        known = set(architecture_types())
        return [str(name) for name in mix if str(name) in known]

    def spawn_organism(self, x, y, arch_type=None, energy=None, architecture=None, origin="created",
                       parents=None, generation=None):
        """Create an organism, optionally with a specific cognitive architecture."""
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
        if self.mutation_self_adaptive:
            organism.mutation_rate = self._float_law("mutation_rate", 0.2)
        self.organisms.append(organism)
        self._register_birth(organism, parents=parents, method=str(origin))
        return organism

    # --------------------------------------------------------------- objects
    def add_object(self, x, y, kind="wall"):
        return self.env.add_object((int(x), int(y)), kind)

    def remove_object(self, x, y):
        self.env.remove_object((int(x), int(y)))

    # ------------------------------------------------------------- transfer
    def import_organism(self, organism, method="transferred"):
        """Insert an organism from another world, preserving its state."""
        if self.get_organism(organism.id) is not None:
            import uuid

            organism.id = str(uuid.uuid4())[:8]
        organism.limits = self.limits
        organism.cognition.bind_limits(self.limits)
        organism.x, organism.y = self.env.normalize_pos((organism.x, organism.y))
        organism.arch_origin = dict(organism.arch_origin or {})
        organism.arch_origin["transfer"] = {"tick": self.tick_count, "method": method}
        self.organisms.append(organism)
        self._register_birth(organism, parents=organism.parents, method=method, detail=dict(organism.arch_origin))
        return organism

    def export_organism(self, organism_id):
        """Remove an organism without recording a death (history keeps the transfer)."""
        organism = self.get_organism(organism_id)
        if organism is None:
            return None
        self.organisms = [entry for entry in self.organisms if entry.id != organism_id]
        self.genealogy.record_death(organism_id, self.tick_count, "transferred")
        self.archive.append(
            "transfers",
            {
                "event": "export",
                "organism_id": organism_id,
                "tick": self.tick_count,
                "arch_type": organism.arch_type,
            },
        )
        return organism

    # ------------------------------------------------------------------ tick
    def step(self):
        if getattr(self, "v2_mode", False):
            self.tick_count += 1
            self.v2.step()
            self.last_step_seconds = self.v2.last_step_seconds
            return None
        if getattr(self, "single_mode", False):
            return self._sl_step()
        started = time.perf_counter()
        self.tick_count += 1
        self._publish_social_state()
        if hasattr(self.env, "tick_world"):
            self.env.tick_world(self.tick_count)

        if getattr(self.env, "ecology", None) is not None:
            self.env.ecology.tick(self.env, self.tick_count)
        else:
            interval = int(round(self._float_law("resource_spawn_interval", 10)))
            if interval > 0 and self.tick_count % interval == 0:
                self.env.spawn_resources(count=int(round(self._float_law("resource_spawn_rate", 5))))

        new_organisms = []
        survivors = []
        threshold = self._float_law("reproduction_energy_threshold", 150)
        mutation_rate = self._float_law("mutation_rate", 0.2)
        open_mode = getattr(self, "open_mode", False)
        # v0.16.1: open mode defaults to physical fission (energy threshold, no brain gate)
        physical_fission = open_mode and not bool(getattr(self, "open_brain_reproduce", False))
        if open_mode:
            mutation_rate = self._open_mutation_rate()
            if physical_fission:
                threshold = float(getattr(self, "open_fission_energy", 200) or 200)

        for organism in list(self.organisms):
            if not organism.alive:
                self._archive(organism)
                continue

            _ok, error = Sandbox.execute_safely(Sandbox.enforce_limits, organism.cognition, self.limits)
            if not error:
                _result, error = Sandbox.execute_safely(organism.perceive_and_act, self.env)
            if error:
                summary = Sandbox.summarise_error(error)
                organism.alive = False
                self._record_error(organism, summary)
                self._archive(organism, error=summary)
                continue
            if open_mode:
                self._open_brain_tax(organism)

            room = len(self.organisms) + len(new_organisms) < self.max_organisms
            may = EvolutionSystem.can_reproduce(organism, threshold)
            if open_mode and not physical_fission:
                may = may and self._open_may_reproduce(organism)
            # physical fission: brain gate is intentionally ignored (pure energy physics)
            if organism.alive and room and may:
                energy_cost = 75
                child_energy = 75
                method = "mutation"
                if physical_fission:
                    # half/half split of the parent's current energy (conserved)
                    frac = float(getattr(self, "open_fission_child_fraction", 0.5) or 0.5)
                    total = float(organism.energy)
                    child_energy = max(1.0, total * frac)
                    energy_cost = child_energy
                    method = "fission"
                child, error = Sandbox.execute_safely(
                    EvolutionSystem.reproduce,
                    organism,
                    mutation_rate=mutation_rate,
                    limits=self.limits,
                    rng=self.rng,
                    threshold=threshold,
                    energy_cost=energy_cost,
                    child_energy=child_energy,
                    tick=self.tick_count,
                    adaptation=self._adaptation(),
                )
                if error:
                    self._record_error(organism, Sandbox.summarise_error(error), context="reproduction")
                elif child is not None:
                    child.x, child.y = self.env.normalize_pos((child.x, child.y))
                    if open_mode:
                        self._open_natal_transfer(organism, child)
                        if physical_fission:
                            self.open_fission_count = int(getattr(self, "open_fission_count", 0) or 0) + 1
                            counts = getattr(self.env, "action_counts", None)
                            if isinstance(counts, dict):
                                counts["fission"] = int(counts.get("fission", 0) or 0) + 1
                    new_organisms.append(child)
                    self._register_birth(child, parents=[organism.id], method=method)
                    self.lineage_events.append(
                        {
                            "tick": self.tick_count,
                            "event": "birth",
                            "method": method,
                            "parent_id": organism.id,
                            "child_id": child.id,
                            "generation": child.generation,
                            "arch_type": child.arch_type,
                            "mutation_changed": bool(child.mutation_log[-1].get("changed")) if child.mutation_log else False,
                        }
                    )

            if organism.alive:
                survivors.append(organism)
            else:
                self._archive(organism)

        self.organisms = survivors + new_organisms
        self._resolve_contacts()
        # drop anyone killed by contact this tick
        still = []
        for organism in self.organisms:
            if organism.alive:
                still.append(organism)
            else:
                self._archive(organism)
        self.organisms = still
        self.lineage_events = self.lineage_events[-500:]

        if not open_mode:  # open mode: asexual descent only
            self._multi_parent_reproduction(threshold, mutation_rate)
        self.env.tick_objects(self.tick_count, gate_ticks=int(round(self._float_law("object_gate_ticks", 0))))

        self.lineage_events = self.lineage_events[-500:]
        newly_extinct = self.species.refresh(self.organisms, self.tick_count)
        self._archive_extinct_species(newly_extinct)
        # v0.10: track the best-ever champion, auto-save it, and (if the whole
        # population died) start a new era from the champion BEFORE the species
        # floor refills the world with other species.
        self._handle_champions_after_step()
        self._maintain_diversity()
        # v0.16: observation only — recorded after everything that could select
        if getattr(self, "observation", None) is not None:
            self.observation.observe(self)
        self.last_step_seconds = time.perf_counter() - started

    # ------------------------------------------------------------ reproduction
    def _multi_parent_reproduction(self, threshold, mutation_rate):
        if getattr(self, "open_mode", False):
            return  # v0.16 guard: open mode never uses diversity-biased mating or hybrid acceptance
        chance = self._float_law("multi_parent_chance", 0.25)
        if chance <= 0.0:
            return
        radius = max(1, int(round(self._float_law("mating_radius", 3))))
        diversity_preference = min(1.0, max(0.0, self._float_law("diversity_preference", 0.7)))

        fertile = [
            organism for organism in self.organisms if organism.alive and organism.energy >= threshold
        ]
        used = set()
        for parent_a in fertile:
            if parent_a.id in used:
                continue
            if len(self.organisms) >= self.max_organisms:
                break
            if self.rng.random() > chance:
                continue
            mates = [
                organism
                for organism in fertile
                if organism.id != parent_a.id
                and organism.id not in used
                and self.env.topology.manhattan((organism.x, organism.y), (parent_a.x, parent_a.y)) <= radius
            ]
            if not mates:
                continue

            parent_b = None
            if self.rng.random() < diversity_preference:
                different = [
                    organism
                    for organism in mates
                    if species_signature(organism.cognition) != species_signature(parent_a.cognition)
                ]
                if different:
                    parent_b = self.rng.choice(different)
            if parent_b is None:
                parent_b = self.rng.choice(mates)
            used.add(parent_a.id)
            used.add(parent_b.id)

            policy = None
            if self.hybrid_evaluation:
                policy = AcceptancePolicy(
                    ticks=self.hybrid_evaluation_ticks,
                    seed=self.rng.randrange(1_000_000),
                )

            outcome = EvolutionSystem.combine(
                parent_a,
                parent_b,
                mutation_rate=mutation_rate,
                limits=self.limits,
                rng=self.rng,
                threshold=threshold,
                tick=self.tick_count,
                available_sensors=Organism.SENSOR_NAMES,
                policy=policy,
                adaptation=self._adaptation(),
            )

            if outcome.get("accepted") and outcome.get("child") is not None:
                child = outcome["child"]
                child.x, child.y = self.env.normalize_pos((child.x, child.y))
                self.organisms.append(child)
                self._register_birth(
                    child,
                    parents=[parent_a.id, parent_b.id],
                    method=outcome.get("method", "recombination"),
                    detail={
                        "compatibility": outcome.get("compatibility"),
                        "evaluation": self._summarise_evaluation(outcome.get("evaluation")),
                    },
                )
                self.lineage_events.append(
                    {
                        "tick": self.tick_count,
                        "event": "birth",
                        "method": outcome.get("method"),
                        "parents": [parent_a.id, parent_b.id],
                        "child_id": child.id,
                        "generation": child.generation,
                        "arch_type": child.arch_type,
                        "compatibility": (outcome.get("compatibility") or {}).get("level"),
                        "evaluation": self._summarise_evaluation(outcome.get("evaluation")),
                    }
                )
            else:
                self.lineage_events.append(
                    {
                        "tick": self.tick_count,
                        "event": "mating_rejected",
                        "parents": [parent_a.id, parent_b.id],
                        "reason": outcome.get("reason"),
                        "compatibility": outcome.get("compatibility"),
                    }
                )

    @staticmethod
    def _summarise_evaluation(evaluation):
        if not evaluation:
            return None
        hybrid = evaluation.get("hybrid") or {}
        return {
            "accepted": evaluation.get("accepted"),
            "reason": evaluation.get("reason"),
            "method": evaluation.get("method"),
            "hybrid_survival": hybrid.get("survival_ticks"),
            "hybrid_energy_delta": hybrid.get("energy_delta"),
            "hybrid_bytes": hybrid.get("serialized_bytes"),
        }

    # ---------------------------------------------------------------- species
    def _register_birth(self, organism, parents, method, detail=None):
        self.genealogy.add_birth(
            organism,
            tick=self.tick_count,
            parents=parents,
            method=method,
            detail=detail or {"arch_type": organism.arch_type},
        )
        self.species.observe(organism.cognition, self.tick_count)
        if getattr(self, "open_mode", False):
            self._open_note_birth(organism)
        self.archive.append(
            "genealogy",
            {
                "event": "birth",
                "id": organism.id,
                "parents": list(parents),
                "generation": organism.generation,
                "tick": self.tick_count,
                "method": method,
                "arch_type": organism.arch_type,
                "species": organism.species_signature,
            },
        )

    def _archive_extinct_species(self, signatures):
        for signature in signatures:
            if signature in self._archived_species:
                continue
            record = self.species.get(signature)
            if not record:
                continue
            self._archived_species.add(signature)
            payload = {
                "signature": signature,
                "arch_type": record.get("arch_type"),
                "label": record.get("label"),
                "first_seen": record.get("first_seen"),
                "last_seen": record.get("last_seen"),
                "peak": record.get("peak"),
                "extinct_tick": self.tick_count,
                "sample": record.get("sample"),
            }
            self.archive.append("species", payload)
            self.lineage_events.append(
                {"tick": self.tick_count, "event": "species_extinct", "species": signature}
            )

    def restore_species(self, signature, x=None, y=None, use_elite=None):
        """Bring a historical species back.

        v0.9: when the hall of fame holds an elite for this species, the elite
        (the fittest individual ever seen in that species, with what it learned)
        is restored instead of the newborn sample, as a mutated offspring that
        continues the elite's lineage (generation + 1, heritable mutation rate).
        """
        if use_elite is None:
            use_elite = self.hall_of_fame_enabled
        elite = self.hall_of_fame.get(signature) if use_elite else None
        if elite is not None:
            architecture = architecture_from_dict(elite["architecture"], limits=self.limits)
        else:
            architecture = self.species.sample(signature, limits=self.limits)
        if x is None:
            x = self.rng.randint(0, self.env.width - 1)
        if y is None:
            y = self.rng.randint(0, self.env.height - 1)
        mutation_rate = None
        if elite is not None:
            base_rate = elite.get("mutation_rate")
            if base_rate is None:
                base_rate = self._float_law("mutation_rate", 0.2)
            adaptation = self._adaptation()
            mutation_rate = adapt_mutation_rate(base_rate, self.rng, **adaptation) if adaptation else None
            if self.restore_mutation:
                rate = base_rate if mutation_rate is None else mutation_rate
                _result, _error = Sandbox.execute_safely(architecture.mutate, rate, self.rng, {"restore": True})
        organism = self.spawn_organism(x, y, architecture=architecture, origin="species_restore")
        organism.arch_origin["species"] = signature
        if elite is not None:
            organism.generation = int(elite.get("generation", 1)) + 1
            organism.parents = [str(elite.get("organism_id"))]
            organism.parent_id = organism.parents[0]
            organism.mutation_rate = mutation_rate
            organism.arch_origin["elite_fitness"] = elite.get("fitness")
            self.elite_restorations += 1
        self.species.observe(organism.cognition, self.tick_count)
        self._archived_species.discard(signature)
        self.lineage_events.append(
            {
                "tick": self.tick_count,
                "event": "species_restored",
                "species": signature,
                "organism_id": organism.id,
                "source": "hall_of_fame" if elite is not None else "sample",
            }
        )
        return organism

    # ------------------------------------------------------------- selection
    def _adaptation(self):
        return self.mutation_adaptation if self.mutation_self_adaptive else None

    def fitness(self, organism):
        # v0.11 open mode: no fitness exists. The champion is simply the
        # longest-lived organism (the user's rule), so report lifespan.
        if getattr(self, "open_mode", False):
            return float(organism.age)
        return fitness_of(organism, self.fitness_offspring_bonus)

    def _consider_elite(self, organism):
        if self.hall_of_fame_enabled:
            self.hall_of_fame.consider(organism, self.fitness(organism), self.tick_count)

    def evolution_stats(self):
        living = [organism for organism in self.organisms if organism.alive]
        rates = [organism.mutation_rate for organism in living if organism.mutation_rate is not None]
        best = self.hall_of_fame.best()
        return {
            "mean_mutation_rate": round(sum(rates) / len(rates), 4) if rates else None,
            "mean_fitness": round(sum(self.fitness(o) for o in living) / len(living), 2) if living else 0.0,
            "max_generation": max((organism.generation for organism in living), default=0),
            "hall_of_fame": len(self.hall_of_fame),
            "best_fitness": best["fitness"] if best else None,
            "elite_restorations": self.elite_restorations,
        }

    def _maintain_diversity(self):
        if getattr(self, "open_mode", False):
            return  # v0.16 guard: no artificial species floor in open mode
        if self.species_floor <= 0:
            return
        if len(self.species.alive()) >= self.species_floor:
            return
        if len(self.organisms) >= self.max_organisms:
            return
        candidates = sorted(
            self.species.extinct(),
            key=lambda record: record.get("last_seen", 0),
            reverse=True,
        )
        if self.hall_of_fame_enabled:
            candidates = self._select_restorations(candidates)
        for record in candidates:
            if len(self.species.alive()) >= self.species_floor:
                break
            try:
                self.restore_species(record["signature"])
            except (KeyError, Exception):  # noqa: BLE001 - never let diversity repair stop the world
                continue

    def _select_restorations(self, candidates):
        """Order extinct species for restoration by tournament on elite fitness.

        Species with a hall-of-fame elite compete in tournaments of
        ``selection_tournament_size`` (1 = random, larger = greedier); species
        without an elite keep the old most-recent-first order and come last.
        """
        with_elite = [record for record in candidates if self.hall_of_fame.get(record["signature"])]
        without = [record for record in candidates if not self.hall_of_fame.get(record["signature"])]
        ordered = []
        pool = list(with_elite)
        while pool:
            winner = tournament(
                pool,
                self.rng,
                self.selection_tournament_size,
                key=lambda record: self.hall_of_fame.get(record["signature"])["fitness"],
            )
            ordered.append(winner)
            pool.remove(winner)
        return ordered + without

    # --------------------------------------------------------------- archive
    def _archive(self, organism, error=None):
        if organism.id in self._archived:
            return
        self._archived.add(organism.id)
        if not error:
            self._consider_elite(organism)
        if getattr(self, "open_mode", False) and not error:
            self._open_note_death(organism)
        # v0.10: a dying organism can be the best ever seen
        score = self.fitness(organism)
        if not error and (self.best_ever is None or score > float(self.best_ever.get("fitness") or 0.0)):
            self.best_ever = self._champion_from_organism(organism)
        record = organism.to_dict()
        if error:
            record["error"] = error
        record["died_tick"] = self.tick_count
        cause = "error" if error else ("starvation" if organism.energy <= 0 else "unknown")
        self.history.archive_organism(record)
        self.dead_organisms.append(record)
        if len(self.dead_organisms) > 500:
            del self.dead_organisms[: len(self.dead_organisms) - 500]
        self.genealogy.record_death(organism.id, self.tick_count, cause)
        self.archive.append(
            "organisms",
            {
                "id": organism.id,
                "tick": self.tick_count,
                "cause": cause,
                "generation": organism.generation,
                "arch_type": organism.arch_type,
                "species": organism.species_signature,
                "parents": list(organism.parents),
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
    def population_by_arch(self):
        counts = {}
        for organism in self.organisms:
            if organism.alive:
                counts[organism.arch_type] = counts.get(organism.arch_type, 0) + 1
        return counts

    def diversity_index(self):
        return self.species.diversity()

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
            "arch_version": "0.3",
            "tick_count": self.tick_count,
            "laws": self.laws.to_dict(),
            "environment": self.env.to_dict(),
            "observation": self.observation.to_dict() if getattr(self, "observation", None) is not None else None,
            "organisms": [organism.to_dict() for organism in self.organisms],
            "dead_organisms": self.dead_organisms[-100:],
            "lineage_events": self.lineage_events[-200:],
            "genealogy": self.genealogy.to_dict(),
            "species": self.species.to_dict(),
            "diversity": self.species.diversity(),
            "species_floor": self.species_floor,
            "hall_of_fame": self.hall_of_fame.to_dict(),
            "elite_restorations": self.elite_restorations,
        }
        state.update(self.champions_to_dict())
        state.update(self.open_to_dict())
        if getattr(self, "single_mode", False):
            state["single_learner"] = self.sl_to_dict()
        if getattr(self, "v2_mode", False) and self.v2 is not None:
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
                if getattr(self.env, "traces", None) is None:
                    self._init_traces()
                self.env.traces = TraceField.from_dict(data["traces"])
            except Exception:
                pass
        if isinstance(data.get("action_counts"), dict):
            if getattr(self.env, "action_counts", None) is None:
                self.env.action_counts = {}
            self.env.action_counts.update({str(k): int(v) for k, v in data["action_counts"].items()})
        if isinstance(data.get("signals"), dict):
            if getattr(self, "env", None) is not None:
                if getattr(self.env, "signals", None) is None:
                    self._init_signals()
                self.env.signals = SignalField.from_dict(data["signals"])
                self.env.social_radius = float(data.get("social_radius", self.social_radius))
                self.social_radius = self.env.social_radius
                try:
                    self.signal_emit_cost = float(data.get("signal_emit_cost", self.signal_emit_cost))
                except (TypeError, ValueError):
                    pass
                self.env.signal_emit_cost = self.signal_emit_cost
                self.env.signal_emit_meta = self._signal_emit_meta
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
        self.lineage_events = [item for item in (data.get("lineage_events") or []) if isinstance(item, dict)]
        if isinstance(data.get("hall_of_fame"), dict):
            self.hall_of_fame = HallOfFame.from_dict(data["hall_of_fame"], limit=self.hall_of_fame.limit)
        try:
            self.elite_restorations = int(data.get("elite_restorations", 0) or 0)
        except (TypeError, ValueError):
            self.elite_restorations = 0
        self.champions_from_dict(data)
        self.open_from_dict(data)
        if isinstance(data.get("v2"), dict) and getattr(self, "v2_mode", False) and self.v2 is not None:
            self.v2.load(data["v2"])
        if isinstance(data.get("single_learner"), dict) and getattr(self, "single_mode", False):
            self.sl_from_dict(data["single_learner"])

        if isinstance(data.get("genealogy"), dict):
            self.genealogy = Genealogy.from_dict(data["genealogy"])
        else:
            self.genealogy = Genealogy(memory_limit=self.genealogy.memory_limit)
            for organism in self.organisms:
                self.genealogy.add_birth(
                    organism,
                    tick=self.tick_count,
                    parents=organism.parents,
                    method="loaded",
                    detail={"arch_type": organism.arch_type},
                )

        if isinstance(data.get("species"), dict):
            self.species = SpeciesRegistry.from_dict(data["species"])
        else:
            self.species = SpeciesRegistry(limit=self.species.limit)
        self.species.refresh(self.organisms, self.tick_count)
        self._archived_species = set()
        try:
            self.species_floor = max(0, int(data.get("species_floor", self.species_floor)))
        except (TypeError, ValueError):
            pass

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
