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
from cognition.registry import architecture_types, create_architecture
from cognition.species import SpeciesRegistry, species_signature
from core.config import load_config
from core.paths import resolve_path
from core.laws import WorldLaws
from core.sandbox import Sandbox
from entity.evolution import EvolutionSystem
from entity.organism import Organism
from storage.archive import ArchiveStore
from storage.genealogy import Genealogy
from storage.history import BoundedIdSet, HistoryManager
from storage.persistence import Persistence
from world.environment import Environment
from world.physics import Physics


class SimulationEngine:
    def __init__(self, config_path="config.json", seed=None, archive=None, config_overrides=None):
        self.config_path = config_path
        self.config = load_config(config_path)
        if config_overrides:
            self.config.update(config_overrides)
        self.laws = WorldLaws(config_path)
        self.rng = random.Random(seed)
        # The world layout gets its own private stream so identical seeds
        # reproduce the same world without shifting the evolution stream.
        self.world_rng = random.Random(seed)
        self.limits = Limits.from_config(self.config)

        self.env = Environment(
            width=self._int_config("world_width", 50),
            height=self._int_config("world_height", 50),
            rng=self.world_rng,
        )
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

    def initialize_world(self):
        self.organisms = []
        self.dead_organisms = []
        self._archived = BoundedIdSet(self._archived.limit)
        self._archived_species = set()
        self.genealogy = Genealogy(memory_limit=self.genealogy.memory_limit)
        self.species = SpeciesRegistry(limit=self.species.limit)
        self.env.spawn_resources(count=self._int_config("initial_resources", 40))
        for _ in range(self._int_config("initial_organisms", 10)):
            self.spawn_organism(
                self.rng.randint(0, self.env.width - 1),
                self.rng.randint(0, self.env.height - 1),
            )

    def spawn_organism(self, x, y, arch_type=None, energy=None, architecture=None, origin="created"):
        """Create an organism, optionally with a specific cognitive architecture."""
        if energy is None:
            energy = self._float_law("organism_start_energy", 100)
        if architecture is None and arch_type:
            architecture = create_architecture(arch_type, limits=self.limits)
        arch_origin = {"origin": str(origin), "parents": [], "tick": self.tick_count}
        organism = Organism(
            x=x,
            y=y,
            energy=energy,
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
        organism.x, organism.y = Physics.clamp_position((organism.x, organism.y), self.env.width, self.env.height)
        self.organisms.append(organism)
        self._register_birth(organism, parents=[], method=str(origin))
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
        organism.x, organism.y = Physics.clamp_position(
            (organism.x, organism.y), self.env.width, self.env.height
        )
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
        started = time.perf_counter()
        self.tick_count += 1

        interval = int(round(self._float_law("resource_spawn_interval", 10)))
        if interval > 0 and self.tick_count % interval == 0:
            self.env.spawn_resources(count=int(round(self._float_law("resource_spawn_rate", 5))))

        new_organisms = []
        survivors = []
        threshold = self._float_law("reproduction_energy_threshold", 150)
        mutation_rate = self._float_law("mutation_rate", 0.2)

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

            if (
                organism.alive
                and len(self.organisms) + len(new_organisms) < self.max_organisms
                and EvolutionSystem.can_reproduce(organism, threshold)
            ):
                child, error = Sandbox.execute_safely(
                    EvolutionSystem.reproduce,
                    organism,
                    mutation_rate=mutation_rate,
                    limits=self.limits,
                    rng=self.rng,
                    threshold=threshold,
                    tick=self.tick_count,
                )
                if error:
                    self._record_error(organism, Sandbox.summarise_error(error), context="reproduction")
                elif child is not None:
                    child.x, child.y = Physics.clamp_position((child.x, child.y), self.env.width, self.env.height)
                    new_organisms.append(child)
                    self._register_birth(child, parents=[organism.id], method="mutation")
                    self.lineage_events.append(
                        {
                            "tick": self.tick_count,
                            "event": "birth",
                            "method": "mutation",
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
        self.lineage_events = self.lineage_events[-500:]

        self._multi_parent_reproduction(threshold, mutation_rate)
        self.env.tick_objects(self.tick_count, gate_ticks=int(round(self._float_law("object_gate_ticks", 0))))

        self.lineage_events = self.lineage_events[-500:]
        newly_extinct = self.species.refresh(self.organisms, self.tick_count)
        self._archive_extinct_species(newly_extinct)
        self._maintain_diversity()
        self.last_step_seconds = time.perf_counter() - started

    # ------------------------------------------------------------ reproduction
    def _multi_parent_reproduction(self, threshold, mutation_rate):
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
                and abs(organism.x - parent_a.x) + abs(organism.y - parent_a.y) <= radius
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
            )

            if outcome.get("accepted") and outcome.get("child") is not None:
                child = outcome["child"]
                child.x, child.y = Physics.clamp_position((child.x, child.y), self.env.width, self.env.height)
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

    def restore_species(self, signature, x=None, y=None):
        """Bring a historical species back from its stored sample."""
        architecture = self.species.sample(signature, limits=self.limits)
        if x is None:
            x = self.rng.randint(0, self.env.width - 1)
        if y is None:
            y = self.rng.randint(0, self.env.height - 1)
        organism = self.spawn_organism(x, y, architecture=architecture, origin="species_restore")
        organism.arch_origin["species"] = signature
        self.species.observe(organism.cognition, self.tick_count)
        self._archived_species.discard(signature)
        self.lineage_events.append(
            {
                "tick": self.tick_count,
                "event": "species_restored",
                "species": signature,
                "organism_id": organism.id,
            }
        )
        return organism

    def _maintain_diversity(self):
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
        for record in candidates:
            if len(self.species.alive()) >= self.species_floor:
                break
            try:
                self.restore_species(record["signature"])
            except (KeyError, Exception):  # noqa: BLE001 - never let diversity repair stop the world
                continue

    # --------------------------------------------------------------- archive
    def _archive(self, organism, error=None):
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
        return {
            "arch_version": "0.3",
            "tick_count": self.tick_count,
            "laws": self.laws.to_dict(),
            "environment": self.env.to_dict(),
            "organisms": [organism.to_dict() for organism in self.organisms],
            "dead_organisms": self.dead_organisms[-100:],
            "lineage_events": self.lineage_events[-200:],
            "genealogy": self.genealogy.to_dict(),
            "species": self.species.to_dict(),
            "diversity": self.species.diversity(),
            "species_floor": self.species_floor,
        }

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
