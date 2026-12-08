"""Open-ended evolution mode (v0.11, «تکامل آزاد»).

Rules, and nothing else:

* **One founder.** A single random minimal ancestor genome (``open`` network).
  The initial organisms are copies of it with tiny weight noise, so they all
  belong to the root species ``S0``. A virtual ancestor node is added to the
  genealogy, so the whole tree of life has exactly one root.
* **Every birth mutates** (at least one random structural or parametric change,
  operator chosen uniformly - see :mod:`cognition.open_net`).
* **No goal.** There is no fitness, score, reward, shaping or novelty objective.
  Only world physics act: energy is spent every tick, food exists, an organism
  dies at zero energy, reproduction costs energy. Lifespan is *recorded* for
  every organism but never used while a population is alive.
* **The user's rule.** After total extinction, the longest-lived organism of
  that era (fallback: the all-time longest-lived) seeds the next era with
  ``open_reseed_count`` mutated offspring. Nothing from outside is injected:
  no species floor, no mixed start, no fresh random genomes.
* **Fresh randomness.** Each open run uses a fresh random seed unless
  ``open_seed`` (config) or an explicit seed is given. The seed is recorded in
  the panel, the logs, the CSV and the save file.

v0.15 adds observation-only substrate metrics (prediction error, marks, push/share)
that never enter selection.

Experiment controls (``open_mutation_enabled = false``,
``open_reseed_strategy = "random"``) exist only for comparison runs.
"""

from __future__ import annotations

import csv
import logging
import os
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from cognition.open_net import OpenNetArchitecture
from core.paths import resolve_path

LOGGER = logging.getLogger(__name__)

ERA_FIELDS = (
    "seed", "era", "start_tick", "end_tick", "duration", "deaths", "births",
    "max_lifespan", "mean_lifespan", "max_generation", "mean_hidden_nodes",
    "mean_connections", "best_hidden_nodes", "best_connections", "species_seen",
    "species_total", "reseed_source", "reseed_strategy",
)


def fresh_seed() -> int:
    """A new random seed from the OS (falls back to the clock)."""
    try:
        return int.from_bytes(os.urandom(4), "big")
    except (NotImplementedError, OSError):  # pragma: no cover - very old platforms
        return int(time.time() * 1000) & 0xFFFFFFFF


def resolve_open_seed(config: Dict[str, Any], seed: Optional[int]) -> int:
    fixed = config.get("open_seed")
    if fixed is not None and str(fixed).strip() not in ("", "null", "None"):
        try:
            return int(fixed)
        except (TypeError, ValueError):
            pass
    if seed is not None:
        return int(seed)
    return fresh_seed()


class OpenEvolutionMixin:
    # ------------------------------------------------------------ settings
    def _init_open_evolution(self) -> None:
        cfg = self.config
        self.evolution_mode = "open" if str(cfg.get("evolution_mode", "classic")).lower() == "open" else "classic"
        self.open_mode = self.evolution_mode == "open"
        self.open_initial_organisms = max(1, self._int_config("open_initial_organisms", 10))
        self.open_reseed_count = max(1, self._int_config("open_reseed_count", 10))
        self.open_mutation_rate = float(cfg.get("open_mutation_rate", 0.3))
        self.open_mutation_enabled = bool(cfg.get("open_mutation_enabled", True))
        strategy = str(cfg.get("open_reseed_strategy", "longest")).lower()
        self.open_reseed_strategy = strategy if strategy in ("longest", "random") else "longest"
        brain = cfg.get("open_brain_cost", None)
        if brain is None:
            brain = 0.0
        self.open_brain_cost = max(0.0, float(brain or 0.0))
        if self.open_mode and self.open_brain_cost <= 0 and bool(cfg.get("rich_world", True)):
            # tiny structural cost so large brains are not free (physics, not a score)
            self.open_brain_cost = max(0.0, float(cfg.get("rich_brain_cost", 0.05) or 0.0))
        # v0.16.1: physical fission is the open-mode default. The brain's
        # ``reproduce`` output is only consulted when ``open_brain_reproduce``
        # is true (legacy gate). ``open_reproduce_gate`` remains as an alias.
        if "open_brain_reproduce" in cfg:
            self.open_reproduce_gate = bool(cfg.get("open_brain_reproduce"))
        elif self.open_mode:
            self.open_reproduce_gate = bool(cfg.get("open_reproduce_gate", False))
        else:
            self.open_reproduce_gate = bool(cfg.get("open_reproduce_gate", True))
        self.open_brain_reproduce = bool(self.open_reproduce_gate)
        self.open_fission_energy = max(1.0, float(cfg.get("open_fission_energy", 200) or 200))
        frac = float(cfg.get("open_fission_child_fraction", 0.5) or 0.5)
        self.open_fission_child_fraction = min(0.9, max(0.1, frac))
        self.open_fission_count = 0
        self.open_species_threshold = float(cfg.get("open_species_threshold", 4.0))
        self.open_founder_connections = max(0, self._int_config("open_founder_connections", 2))
        self.open_era_stats: List[Dict[str, Any]] = []
        self.open_species_tree: Dict[str, Dict[str, Any]] = {}
        self.open_root_id: Optional[str] = None
        self.open_ancestor: Optional[Dict[str, Any]] = None
        self.open_best_ever: Optional[Dict[str, Any]] = None
        self._open_new_era_accumulator(1)
        if self.open_mode:
            self.species_floor = 0
            for key, value in (cfg.get("open_world_laws") or {}).items():
                self.laws.set_law(key, value)

    def _open_new_era_accumulator(self, era: int) -> None:
        self._open_era = {
            "era": int(era), "start_tick": int(getattr(self, "tick_count", 0)), "deaths": 0, "births": 0,
            "lifespan_sum": 0.0, "max_lifespan": 0, "max_generation": 0, "hidden_sum": 0.0,
            "conn_sum": 0.0, "species": [], "best": None, "random_pick": None,
        }

    # ------------------------------------------------------------ world
    def _open_initialize(self) -> None:
        """Create the single random ancestor and its first copies."""
        self.open_era_stats = []
        self.open_species_tree = {}
        self.open_best_ever = None
        self._open_new_era_accumulator(1)
        ancestor = OpenNetArchitecture.founder(
            self.rng, self.limits, connections=self.open_founder_connections,
            species_threshold=self.open_species_threshold,
        )
        self.open_root_id = "ancestor-%08x" % (int(self.seed) & 0xFFFFFFFF)
        LOGGER.info("open evolution world started: seed=%s founder=%s", self.seed, self.open_root_id)
        ancestor.root = self.open_root_id
        self.open_ancestor = ancestor.to_dict()
        # the single root of the genealogy (a virtual, never-living ancestor)
        self.genealogy.add_birth(
            SimpleNamespace(id=self.open_root_id, generation=0, arch_type="open",
                            species_signature=None, arch_origin={"origin": "open_founder", "seed": self.seed}),
            tick=self.tick_count, parents=[], method="open_founder",
        )
        for _ in range(self.open_initial_organisms):
            if len(self.organisms) >= self.max_organisms:
                break
            brain = OpenNetArchitecture.from_dict(self.open_ancestor, limits=self.limits)
            brain.jitter_weights(self.rng)  # same structure -> same (root) species
            self.spawn_organism(
                self.rng.randint(0, self.env.width - 1), self.rng.randint(0, self.env.height - 1),
                architecture=brain, origin="open_founder_copy", parents=[self.open_root_id],
            )

    def _open_mutation_rate(self) -> float:
        return self.open_mutation_rate if self.open_mutation_enabled else 0.0

    def _open_may_reproduce(self, organism) -> bool:
        if not self.open_reproduce_gate:
            return True
        wants = getattr(organism.cognition, "wants_reproduce", None)
        return bool(wants()) if callable(wants) else True

    def _open_brain_tax(self, organism) -> None:
        if self.open_brain_cost <= 0 or not organism.alive:
            return
        cognition = organism.cognition
        size = (
            getattr(cognition, "hidden_count", lambda: 0)()
            + 0.25 * getattr(cognition, "stm_count", lambda: 0)()
            + 0.25 * cognition.connection_count()
        )
        organism.energy -= self.open_brain_cost * size
        if organism.energy <= 0:
            organism.alive = False

    # ---------------------------------------------------------- bookkeeping
    def _open_note_birth(self, organism) -> None:
        acc = self._open_era
        acc["births"] += 1
        cognition = organism.cognition
        tag = getattr(cognition, "species_tag", None)
        if tag is None:
            return
        if tag not in acc["species"]:
            acc["species"].append(tag)
        if tag not in self.open_species_tree:
            lineage = list(getattr(cognition, "species_lineage", [tag]))
            parent = lineage[-2] if len(lineage) > 1 else None
            self.open_species_tree[tag] = {
                "parent": parent, "first_tick": int(self.tick_count), "era": int(self.era),
                "label": "گونه %d" % (len(self.open_species_tree) + 1),
                "signature": organism.species_signature,
            }

    def _open_record(self, organism) -> Dict[str, Any]:
        cognition = organism.cognition
        return {
            "organism_id": organism.id,
            "lifespan": int(organism.age),
            "generation": int(organism.generation),
            "species": organism.species_signature,
            "species_tag": getattr(cognition, "species_tag", None),
            "hidden_nodes": getattr(cognition, "hidden_count", lambda: 0)(),
            "connections": cognition.connection_count(),
            "architecture": cognition.to_dict(),
            "era": int(self.era),
            "tick": int(self.tick_count),
        }

    def _open_note_death(self, organism) -> None:
        acc = self._open_era
        acc["deaths"] += 1
        age = int(organism.age)
        acc["lifespan_sum"] += age
        acc["max_generation"] = max(acc["max_generation"], int(organism.generation))
        acc["hidden_sum"] += getattr(organism.cognition, "hidden_count", lambda: 0)()
        acc["conn_sum"] += organism.cognition.connection_count()
        if acc["best"] is None or age > acc["best"]["lifespan"]:
            acc["best"] = self._open_record(organism)
            acc["max_lifespan"] = age
        # reservoir sample of one dead organism (only for the random-reseed control)
        if self.rng.random() < 1.0 / acc["deaths"]:
            acc["random_pick"] = self._open_record(organism) if self.open_reseed_strategy == "random" else None
        if self.open_best_ever is None or age > self.open_best_ever["lifespan"]:
            self.open_best_ever = acc["best"] if acc["best"]["organism_id"] == organism.id else self._open_record(organism)

    def open_current_era_stats(self, end_tick: Optional[int] = None) -> Dict[str, Any]:
        acc = self._open_era
        deaths = acc["deaths"]
        best = acc["best"] or {}
        end = int(self.tick_count if end_tick is None else end_tick)
        return {
            "seed": self.seed,
            "era": acc["era"],
            "start_tick": acc["start_tick"],
            "end_tick": end,
            "duration": end - acc["start_tick"],
            "deaths": deaths,
            "births": acc["births"],
            "max_lifespan": acc["max_lifespan"],
            "mean_lifespan": round(acc["lifespan_sum"] / deaths, 2) if deaths else 0.0,
            "max_generation": acc["max_generation"],
            "mean_hidden_nodes": round(acc["hidden_sum"] / deaths, 2) if deaths else 0.0,
            "mean_connections": round(acc["conn_sum"] / deaths, 2) if deaths else 0.0,
            "best_hidden_nodes": best.get("hidden_nodes", 0),
            "best_connections": best.get("connections", 0),
            "species_seen": len(acc["species"]),
            "species_total": len(self.open_species_tree),
            "reseed_source": None,
            "reseed_strategy": self.open_reseed_strategy,
        }

    # ------------------------------------------------------------ extinction
    def _open_after_step(self) -> None:
        if any(organism.alive for organism in self.organisms):
            return
        stats = self.open_current_era_stats()
        acc = self._open_era
        if self.open_reseed_strategy == "random" and acc.get("random_pick"):
            source = acc["random_pick"]
        else:
            source = acc.get("best") or self.open_best_ever
        stats["reseed_source"] = source.get("organism_id") if source else None
        self.open_era_stats.append(stats)
        if len(self.open_era_stats) > 5000:
            del self.open_era_stats[: len(self.open_era_stats) - 5000]
        if source is not None and self.champion_autosave_on_extinction:
            champion = self._open_champion(source)
            self.best_ever = self._open_champion(self.open_best_ever) if self.open_best_ever else champion
            key = (self.best_ever.get("organism_id"), self.best_ever.get("fitness"))
            if key != self.last_saved_best_key:
                self.save_champion(self.best_ever, name="best_ever_auto")
        self.archive.append("open_eras", dict(stats))
        LOGGER.info("open evolution seed=%s era=%s ended: max_lifespan=%s mean=%s", self.seed,
                    stats["era"], stats["max_lifespan"], stats["mean_lifespan"])
        if source is None:
            return
        # v0.15.1: per-era observation counters start fresh with the new era
        # (physics of the world — traces on the ground — is left alone).
        self._reset_action_counts()
        self.open_reseed(source, reason="extinction")

    def _open_champion(self, record: Dict[str, Any]) -> Dict[str, Any]:
        signature = record.get("species")
        species = self.species.get(signature) or {}
        return {
            "schema": 1, "mode": "open", "species": signature,
            "species_label": species.get("label", signature), "arch_type": "open",
            "fitness": float(record.get("lifespan", 0)), "lifespan": int(record.get("lifespan", 0)),
            "energy_gained": 0.0, "offspring": 0, "tick": record.get("tick"),
            "generation": record.get("generation", 1), "era": record.get("era"), "mutation_rate": None,
            "organism_id": record.get("organism_id"), "alive": False,
            "color": self.species_color(signature) if signature else None,
            "architecture": record.get("architecture"), "source": "world", "seed": self.seed,
        }

    def _reset_action_counts(self) -> None:
        counts = getattr(self.env, "action_counts", None)
        if isinstance(counts, dict):
            for key in list(counts):
                counts[key] = 0
        else:
            self.env.action_counts = {
                "mark": 0, "push": 0, "pickup": 0, "drop": 0, "share": 0, "teach": 0, "emit": 0,
            }

    def open_reseed(self, source: Dict[str, Any], reason: str = "extinction") -> Dict[str, Any]:
        """Start the next era from ``source`` (a recorded organism)."""
        self.era += 1
        self.rebirths += 1
        self._open_new_era_accumulator(self.era)
        parent_id = source.get("organism_id")
        spawned = 0
        for _ in range(self.open_reseed_count):
            if len(self.organisms) >= self.max_organisms:
                break
            brain = OpenNetArchitecture.from_dict(source["architecture"], limits=self.limits)
            brain.mutate(self._open_mutation_rate(), self.rng, {"reseed": True})
            reseed_energy = self.config.get("open_reseed_energy")
            try:
                reseed_energy = float(reseed_energy) if reseed_energy is not None else None
            except (TypeError, ValueError):
                reseed_energy = None
            organism = self.spawn_organism(
                self.rng.randint(0, self.env.width - 1), self.rng.randint(0, self.env.height - 1),
                energy=reseed_energy,
                architecture=brain, origin="open_reseed", parents=[parent_id] if parent_id else None,
                generation=int(source.get("generation", 1)) + 1,
            )
            organism.arch_origin["reseed_lifespan"] = source.get("lifespan")
            spawned += 1
        self.last_rebirth = {
            "tick": int(self.tick_count), "era": int(self.era), "spawned": spawned, "reason": reason,
            "species": source.get("species"), "fitness": source.get("lifespan"),
            "champion_source": self.open_reseed_strategy, "seed": self.seed,
        }
        self.lineage_events.append(dict(self.last_rebirth, event="open_reseed"))
        self.lineage_events = self.lineage_events[-500:]
        return dict(self.last_rebirth, ok=spawned > 0)

    # -------------------------------------------------------------- reports
    def open_memory_stats(self) -> Dict[str, Any]:
        """Population STM readout for the panel/logs — never used for selection."""
        living = [o for o in self.organisms if o.alive]
        sizes, acts, writes = [], [], []
        for organism in living:
            stats = getattr(organism.cognition, "stm_stats", None)
            if not callable(stats):
                continue
            info = stats()
            sizes.append(int(info.get("stm_size", 0)))
            acts.append(float(info.get("stm_activity", 0.0)))
            writes.append(float(info.get("stm_write_activity", 0.0)))
        return {
            "organisms": len(living),
            "with_stm": sum(1 for size in sizes if size > 0),
            "mean_stm_size": round(sum(sizes) / len(sizes), 3) if sizes else 0.0,
            "mean_stm_activity": round(sum(acts) / len(acts), 4) if acts else 0.0,
            "mean_stm_write": round(sum(writes) / len(writes), 4) if writes else 0.0,
            "max_stm_size": max(sizes) if sizes else 0,
        }


    def open_observation_stats(self) -> Dict[str, Any]:
        """Dashboard-only metrics. NEVER used for rebirth, gates, or selection."""
        living = [o for o in self.organisms if o.alive]
        pred_errs = []
        for organism in living:
            brain = getattr(organism, "cognition", None)
            if brain is not None and hasattr(brain, "prediction_stats"):
                pred_errs.append(float(brain.prediction_stats().get("pred_err_mean", 0.0)))
        counts = dict(getattr(self.env, "action_counts", None) or {})
        mem = self.open_memory_stats() if hasattr(self, "open_memory_stats") else {}
        species = set()
        for organism in living:
            species.add(getattr(organism, "species_signature", None) or getattr(getattr(organism, "cognition", None), "species_tag", "?"))
        # crude signal rate: emits / max(1, tick)
        emits = int(counts.get("emit", 0) or 0)
        marks = int(counts.get("mark", 0) or 0)
        tick = max(1, int(getattr(self, "tick_count", 0) or 0))
        result = {
            "alive": len(living),
            "species_alive": len(species),
            "mean_pred_err": round(sum(pred_errs) / len(pred_errs), 4) if pred_errs else 0.0,
            "mark_count": marks,
            "push_count": int(counts.get("push", 0) or 0),
            "share_count": int(counts.get("share", 0) or 0),
            "teach_count": int(counts.get("teach", 0) or 0),
            "pickup_count": int(counts.get("pickup", 0) or 0),
            "drop_count": int(counts.get("drop", 0) or 0),
            "emit_count": emits,
            "fission_count": int(getattr(self, "open_fission_count", 0) or 0),
            "birth_count": int(getattr(self._open_era, "births", 0) or 0) if getattr(self, "_open_era", None) else 0,
            "signal_rate": round(emits / float(tick), 4),
            "mark_rate": round(marks / float(tick), 4),
            "mean_stm_size": mem.get("mean_stm_size", 0.0),
            "with_stm": mem.get("with_stm", 0),
            "max_stm_size": mem.get("max_stm_size", 0),
            "trace_marks": len(getattr(getattr(self.env, "traces", None), "marks", {}) or {}),
        }
        recorder = getattr(self, "observation", None)
        if recorder is not None:
            # v0.16 observation-only extras (edge time, H/e^H, memory reads/writes,
            # prediction vs naive baseline, signal-response). Never read by selection.
            result.update(recorder.summary(self))
        return result


    def open_species_root(self) -> Optional[str]:
        roots = [tag for tag, node in self.open_species_tree.items() if node.get("parent") is None]
        return roots[0] if len(roots) == 1 else (roots[0] if roots else None)

    def open_species_tree_summary(self) -> Dict[str, Any]:
        tree = self.open_species_tree
        roots = sorted(tag for tag, node in tree.items() if node.get("parent") is None)

        def depth(tag: str) -> int:
            steps = 0
            while tree.get(tag, {}).get("parent") and steps < 10000:
                tag = tree[tag]["parent"]
                steps += 1
            return steps

        alive = sorted({getattr(o.cognition, "species_tag", None) for o in self.organisms if o.alive} - {None})
        return {
            "roots": roots,
            "species_total": len(tree),
            "descended": max(0, len(tree) - len(roots)),
            "max_depth": max((depth(tag) for tag in tree), default=0),
            "alive_species": alive,
            "root_id": self.open_root_id,
        }

    def open_lineage_root(self, organism_id: str) -> Optional[str]:
        """Walk the genealogy up to the parentless node and return its id."""
        current = str(organism_id)
        seen = set()
        while current and current not in seen:
            seen.add(current)
            node = self.genealogy.get(current)
            if node is None:
                return None
            parents = node.get("parents") or []
            if not parents:
                return current
            current = parents[0]
        return None

    def export_open_era_csv(self, path: Optional[str] = None) -> str:
        if path is None:
            directory = resolve_path(self.config.get("archive_dir", "archive"))
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, "open_evolution_seed%s_%s.csv" % (self.seed, time.strftime("%Y%m%d_%H%M%S")))
        rows = list(self.open_era_stats)
        if any(o.alive for o in self.organisms):
            current = self.open_current_era_stats()
            current["reseed_source"] = "(running)"
            rows.append(current)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ERA_FIELDS))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in ERA_FIELDS})
        os.replace(tmp, path)
        return path

    # -------------------------------------------------------------- persist
    def open_to_dict(self) -> Dict[str, Any]:
        acc = dict(self._open_era)
        acc["random_pick"] = None
        return {
            "evolution_mode": self.evolution_mode,
            "seed": self.seed,
            "open": {
                "era_stats": self.open_era_stats[-1000:],
                "species_tree": self.open_species_tree,
                "root_id": self.open_root_id,
                "ancestor": self.open_ancestor,
                "best_ever": self.open_best_ever,
                "era_accumulator": acc,
            } if self.open_mode else None,
        }

    def open_from_dict(self, data: Dict[str, Any]) -> None:
        if data.get("seed") is not None:
            try:
                self.seed = int(data["seed"])
            except (TypeError, ValueError):
                pass
        mode = data.get("evolution_mode")
        if mode in ("open", "classic"):
            self.evolution_mode = mode
            self.open_mode = mode == "open"
            if self.open_mode:
                self.species_floor = 0
        state = data.get("open")
        if not isinstance(state, dict):
            return
        self.open_era_stats = [row for row in state.get("era_stats") or [] if isinstance(row, dict)]
        tree = state.get("species_tree")
        self.open_species_tree = dict(tree) if isinstance(tree, dict) else {}
        self.open_root_id = state.get("root_id")
        self.open_ancestor = state.get("ancestor")
        self.open_best_ever = state.get("best_ever") if isinstance(state.get("best_ever"), dict) else None
        acc = state.get("era_accumulator")
        if isinstance(acc, dict):
            self._open_new_era_accumulator(int(acc.get("era", self.era) or self.era))
            for key in self._open_era:
                if key in acc:
                    self._open_era[key] = acc[key]
