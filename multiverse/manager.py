"""Multiverse manager (v0.8).

Each world owns a completely independent engine: its own organisms, laws,
genealogy, species registry, archive and tick counter. Worlds can be paused,
run at different time scales, saved/loaded, branched and compared. Organisms may
only move between worlds after an explicit compatibility check of laws,
resources, sensors and execution budget.
"""

from __future__ import annotations

import copy
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from cognition.contract import Limits
from core.config import load_config
from core.engine import SimulationEngine
from core.paths import resolve_path
from entity.organism import Organism
from storage.archive import ArchiveStore
from storage.persistence import Persistence

__all__ = ["World", "MultiverseManager", "TRANSFER_LAWS"]

TRANSFER_LAWS = ("energy_depletion_rate", "energy_per_resource")


class World:
    def __init__(
        self,
        world_id: str,
        name: str,
        engine: SimulationEngine,
        speed: float = 1.0,
        parent_id: Optional[str] = None,
        branch_tick: int = 0,
    ) -> None:
        self.id = world_id
        self.name = name
        self.engine = engine
        self.speed = float(speed)
        self.paused = False
        self.accumulator = 0.0
        self.parent_id = parent_id
        self.branch_tick = int(branch_tick)
        self.created_at = time.time()

    def metadata(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "speed": self.speed,
            "paused": self.paused,
            "parent_id": self.parent_id,
            "branch_tick": self.branch_tick,
            "created_at": self.created_at,
            "tick": self.engine.tick_count,
        }

    def metrics(self) -> Dict[str, Any]:
        return MultiverseManager.world_metrics(self.engine)


class MultiverseManager:
    def __init__(
        self,
        base_config_path: str = "config.json",
        directory: str = "multiverse_worlds",
        seed: Optional[int] = None,
    ) -> None:
        self.base_config_path = resolve_path(base_config_path)
        self.directory = resolve_path(directory or "multiverse_worlds")
        self.worlds: Dict[str, World] = {}
        self.active_id: Optional[str] = None
        self.transfer_log: List[Dict[str, Any]] = []
        self._seed = 0 if seed is None else int(seed)
        self._created = 0
        self.create_world(name="جهان ۱", activate=True)

    # ------------------------------------------------------------- creation
    def _is_open_mode(self, config_overrides: Optional[Dict[str, Any]] = None) -> bool:
        mode = (config_overrides or {}).get("evolution_mode")
        if mode is None:
            mode = load_config(self.base_config_path).get("evolution_mode", "classic")
        return str(mode).lower() == "open"

    def _archive_for(self, world_id: str) -> ArchiveStore:
        return ArchiveStore(
            directory=os.path.join(self.directory, "archive", world_id),
            enabled=True,
        )

    def create_world(
        self,
        name: Optional[str] = None,
        seed: Optional[int] = None,
        laws: Optional[Dict[str, Any]] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
        activate: bool = False,
    ) -> World:
        self._created += 1
        world_id = uuid.uuid4().hex[:8]
        if seed is None and not self._is_open_mode(config_overrides):
            # open-evolution worlds pick a fresh random seed themselves (v0.11)
            seed = self._seed + self._created
        engine = SimulationEngine(
            config_path=self.base_config_path,
            seed=seed,
            archive=self._archive_for(world_id),
            config_overrides=config_overrides,
        )
        for key, value in (laws or {}).items():
            engine.laws.set_law(key, value)
        world = World(world_id, name or "جهان %d" % self._created, engine)
        self.worlds[world_id] = world
        if activate or self.active_id is None:
            self.active_id = world_id
        return world

    def get(self, world_id: str) -> World:
        world = self.worlds.get(str(world_id))
        if world is None:
            raise KeyError("world %r does not exist" % world_id)
        return world

    @property
    def active(self) -> World:
        return self.get(self.active_id)

    @property
    def active_engine(self) -> SimulationEngine:
        return self.active.engine

    def activate(self, world_id: str) -> World:
        world = self.get(world_id)
        self.active_id = world.id
        return world

    # ------------------------------------------------------------------ time
    def pause_world(self, world_id: str) -> World:
        world = self.get(world_id)
        world.paused = True
        return world

    def resume_world(self, world_id: str) -> World:
        world = self.get(world_id)
        world.paused = False
        return world

    def toggle_pause(self, world_id: str) -> World:
        world = self.get(world_id)
        world.paused = not world.paused
        return world

    def set_speed(self, world_id: str, speed: float) -> World:
        world = self.get(world_id)
        try:
            value = float(speed)
        except (TypeError, ValueError):
            raise ValueError("speed must be a number") from None
        world.speed = max(0.0, min(10.0, value))
        world.accumulator = 0.0
        return world

    def step_world(self, world_id: str, ticks: int = 1) -> int:
        world = self.get(world_id)
        if world.paused:
            return 0
        steps = max(0, int(ticks))
        for _ in range(steps):
            world.engine.step()
        return steps

    def advance_world(self, world_id: str) -> int:
        """Advance by the world's own time scale (fractional speeds accumulate)."""
        world = self.get(world_id)
        if world.paused or world.speed <= 0:
            return 0
        world.accumulator += world.speed
        steps = int(world.accumulator)
        world.accumulator -= steps
        return self.step_world(world_id, steps)

    def scheduler_tick(self) -> Dict[str, int]:
        return {world_id: self.advance_world(world_id) for world_id in list(self.worlds)}

    # ---------------------------------------------------------------- branch
    def branch_world(self, source_id: str, name: Optional[str] = None, seed: Optional[int] = None) -> World:
        source = self.get(source_id)
        state = copy.deepcopy(source.engine.to_dict())
        world = self.create_world(name=name or "شاخه %s" % source.name, seed=seed)
        world.engine.from_dict(state)
        world.parent_id = source.id
        world.branch_tick = source.engine.tick_count
        world.engine.lineage_events.append(
            {
                "tick": world.engine.tick_count,
                "event": "branch_created",
                "source_world": source.id,
                "new_world": world.id,
            }
        )
        world.engine.lineage_events = world.engine.lineage_events[-500:]
        return world

    # ------------------------------------------------------------------- io
    def save_world(self, world_id: str, path: Optional[str] = None) -> Optional[str]:
        world = self.get(world_id)
        os.makedirs(self.directory, exist_ok=True)
        path = path or os.path.join(self.directory, "world_%s.json" % world.id)
        payload = {"schema": 1, "world": world.metadata(), "state": world.engine.to_dict()}
        if not Persistence.save_state(path, payload):
            return None
        self.save_index()
        return path

    def load_world_file(self, path: str, activate: bool = False) -> Optional[World]:
        payload = Persistence.load_state(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("state"), dict):
            return None
        metadata = payload.get("world") or {}
        world_id = uuid.uuid4().hex[:8]
        self._created += 1
        engine = SimulationEngine(
            config_path=self.base_config_path,
            seed=self._seed + self._created,
            archive=self._archive_for(world_id),
        )
        engine.from_dict(payload["state"])
        world = World(
            world_id,
            "%s (بازیابی)" % (metadata.get("name") or "جهان"),
            engine,
            speed=metadata.get("speed", 1.0),
            parent_id=metadata.get("parent_id"),
            branch_tick=metadata.get("branch_tick", 0),
        )
        world.engine.lineage_events.append(
            {"tick": world.engine.tick_count, "event": "world_loaded", "from": path}
        )
        self.worlds[world_id] = world
        if activate:
            self.active_id = world_id
        return world

    def save_index(self) -> bool:
        os.makedirs(self.directory, exist_ok=True)
        payload = {
            "schema": 1,
            "active": self.active_id,
            "worlds": [world.metadata() for world in self.worlds.values()],
            "transfers": self.transfer_log[-200:],
        }
        return Persistence.save_state(os.path.join(self.directory, "index.json"), payload)

    def save_all(self) -> Dict[str, Optional[str]]:
        paths = {}
        for world_id in list(self.worlds):
            paths[world_id] = self.save_world(world_id)
        self.save_index()
        return paths

    # ---------------------------------------------------------------- compare
    @staticmethod
    def world_metrics(engine: SimulationEngine) -> Dict[str, Any]:
        alive = [organism for organism in engine.organisms if organism.alive]
        generations = [organism.generation for organism in alive]
        energies = [float(organism.energy) for organism in alive]
        return {
            "tick": engine.tick_count,
            "population": len(alive),
            "species": len(engine.species.alive()),
            "diversity": engine.diversity_index(),
            "arch_types": engine.population_by_arch(),
            "mean_generation": round(sum(generations) / len(generations), 3) if generations else 0.0,
            "mean_energy": round(sum(energies) / len(energies), 3) if energies else 0.0,
            "resources": sum(engine.env.resources.values()),
            "errors": len(engine.error_log),
            "dead_archived": len(engine.dead_organisms),
            "lineage_events": len(engine.lineage_events),
        }

    def compare_worlds(self, first_id: str, second_id: str) -> Dict[str, Any]:
        first = self.get(first_id)
        second = self.get(second_id)
        metrics_first = first.metrics()
        metrics_second = second.metrics()
        differences = {}
        for key, value in metrics_first.items():
            other = metrics_second.get(key)
            if isinstance(value, (int, float)) and isinstance(other, (int, float)):
                differences[key] = round(float(other) - float(value), 4)
        return {
            "a": {"id": first.id, "name": first.name, "metrics": metrics_first},
            "b": {"id": second.id, "name": second.name, "metrics": metrics_second},
            "differences": differences,
        }

    def list_worlds(self) -> List[Dict[str, Any]]:
        return [
            dict(world.metadata(), metrics=world.metrics(), active=(world.id == self.active_id))
            for world in self.worlds.values()
        ]

    # --------------------------------------------------------------- transfer
    def check_transfer(self, organism: Any, target_id: str) -> Dict[str, Any]:
        target = self.get(target_id)
        reasons: List[str] = []
        if organism is None:
            return {"accepted": False, "reasons": ["organism does not exist"], "target": target.id}

        if len(target.engine.organisms) >= target.engine.max_organisms:
            reasons.append("target world has reached its population cap")
        if sum(target.engine.env.resources.values()) <= 0:
            reasons.append("target world has no resources")

        for law in TRANSFER_LAWS:
            target_value = target.engine.laws.get_law(law)
            if law == "energy_per_resource":
                organism_value = getattr(organism, "energy_per_resource", None)
            elif law == "energy_depletion_rate":
                organism_value = getattr(organism, "metabolic_cost", None)
            else:
                organism_value = None
            try:
                if organism_value is not None and abs(float(organism_value) - float(target_value)) > 1e-9:
                    reasons.append(
                        "law %s differs (organism=%s, world=%s)" % (law, organism_value, target_value)
                    )
            except (TypeError, ValueError):
                reasons.append("law %s is not comparable" % law)

        profile = organism.cognition.io_profile() if hasattr(organism, "cognition") else {}
        required = set(profile.get("required_sensors") or [])
        missing = sorted(required - set(Organism.SENSOR_NAMES))
        if missing:
            reasons.append("required sensors unavailable: %s" % ", ".join(missing))

        limits: Limits = target.engine.limits
        components = organism.cognition.component_count()
        connections = organism.cognition.connection_count()
        if components > limits.max_components:
            reasons.append(
                "organism has %d components (target limit %d)" % (components, limits.max_components)
            )
        if connections > limits.max_connections:
            reasons.append(
                "organism has %d connections (target limit %d)" % (connections, limits.max_connections)
            )

        return {
            "accepted": not reasons,
            "reasons": reasons,
            "organism_id": getattr(organism, "id", None),
            "target": target.id,
            "checks": {
                "laws": list(TRANSFER_LAWS),
                "resources": sum(target.engine.env.resources.values()),
                "components": components,
                "connections": connections,
            },
        }

    def transfer_organism(self, source_id: str, target_id: str, organism_id: str) -> Dict[str, Any]:
        source = self.get(source_id)
        target = self.get(target_id)
        organism = source.engine.get_organism(organism_id)
        report = self.check_transfer(organism, target_id)
        report.update({"source": source.id, "target": target.id, "organism_id": organism_id})
        if not report["accepted"]:
            self._log_transfer(report)
            return report

        exported = source.engine.export_organism(organism_id)
        imported = target.engine.import_organism(exported, method="transfer")
        report["organism_id"] = imported.id
        report["position"] = [imported.x, imported.y]
        report["source_tick"] = source.engine.tick_count
        report["target_tick"] = target.engine.tick_count
        self._log_transfer(report)
        return report

    def _log_transfer(self, report: Dict[str, Any]) -> None:
        entry = dict(report)
        entry["time"] = time.time()
        self.transfer_log.append(entry)
        self.transfer_log = self.transfer_log[-200:]

    def transfer_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.transfer_log[-max(1, int(limit)):]

    # ---------------------------------------------------------------- cleanup
    def shutdown(self) -> None:
        for world in self.worlds.values():
            world.engine.archive.flush()
