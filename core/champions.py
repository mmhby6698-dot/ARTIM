"""Champion tracking, saving and rebirth after extinction (v0.10).

``SimulationEngine`` inherits :class:`ChampionMixin`, so every world has:

* a **best-ever champion** - the highest-scoring organism seen so far, living
  or dead. "Best" uses the v0.9 fitness (lifetime food energy + offspring
  bonus). At species level it is the champion of the best-scoring species,
  which is exactly the globally best individual.
* an **active seed** - the champion the creator picked for rebirth (saved in
  ``champions/active.json``); without one, rebirth uses the best-ever.
* an **era counter** (دوره) that goes up by one on every rebirth.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from cognition.registry import architecture_from_dict
from core.sandbox import Sandbox
from entity.selection import adapt_mutation_rate
from storage.champions import ChampionStore
from storage.colors import SpeciesColors


def _number(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class ChampionMixin:
    # ------------------------------------------------------------ settings
    def _init_champions(self) -> None:
        config = self.config
        self.champion_store = ChampionStore(config.get("champions_dir", "champions"))
        self.champion_autosave_interval = max(0, self._int_config("champion_autosave_interval", 0))
        self.champion_autosave_on_extinction = bool(config.get("champion_autosave_on_extinction", True))
        self.rebirth_enabled = bool(config.get("rebirth_on_extinction", True))
        self.rebirth_count = max(1, self._int_config("rebirth_count", 10))
        self.rebirth_mutation_rate = float(config.get("rebirth_mutation_rate", 0.2))
        self.era = 1
        self.rebirths = 0
        self.best_ever: Optional[Dict[str, Any]] = None
        self.active_champion: Optional[Dict[str, Any]] = self.champion_store.load_active()
        self.last_saved_best_key = None
        self.last_rebirth: Optional[Dict[str, Any]] = None
        self.species_colors = SpeciesColors()

    # ------------------------------------------------------------ colours
    def species_color(self, signature: str) -> str:
        return self.species_colors.color(signature)

    # ---------------------------------------------------------- champions
    def _champion_from_organism(self, organism) -> Dict[str, Any]:
        signature = organism.species_signature
        record = self.species.get(signature) or {}
        return {
            "schema": 1,
            "species": signature,
            "species_label": record.get("label", signature),
            "arch_type": organism.arch_type,
            "fitness": self.fitness(organism),
            "energy_gained": float(getattr(organism, "energy_gained", 0.0) or 0.0),
            "offspring": int(getattr(organism, "offspring", 0) or 0),
            "tick": int(self.tick_count),
            "generation": int(organism.generation),
            "era": int(self.era),
            "mutation_rate": organism.mutation_rate,
            "organism_id": organism.id,
            "alive": bool(organism.alive),
            "color": self.species_color(signature),
            "architecture": organism.cognition.to_dict(),
            "source": "world",
        }

    def update_best_ever(self) -> Optional[Dict[str, Any]]:
        """Consider every living organism; remember the best one ever seen."""
        for organism in self.organisms:
            if not organism.alive:
                continue
            score = self.fitness(organism)
            if self.best_ever is None or score > _number(self.best_ever.get("fitness")):
                self.best_ever = self._champion_from_organism(organism)
        return self.best_ever

    def current_best(self) -> Optional[Dict[str, Any]]:
        """Best living organism right now (None if the world is empty)."""
        living = [organism for organism in self.organisms if organism.alive]
        if not living:
            return None
        best = max(living, key=lambda organism: (self.fitness(organism), organism.id))
        return self._champion_from_organism(best)

    def champion_for_saving(self) -> Optional[Dict[str, Any]]:
        """What «ذخیرهٔ گونهٔ برتر» saves: the best living one, else the best-ever."""
        self.update_best_ever()
        current = self.current_best()
        if current is None:
            return self.best_ever
        if self.best_ever is not None and _number(self.best_ever.get("fitness")) > _number(current.get("fitness")):
            return self.best_ever
        return current

    def save_champion(self, champion: Optional[Dict[str, Any]] = None, name: Optional[str] = None,
                      make_active: bool = False) -> Optional[str]:
        champion = champion or self.champion_for_saving()
        if champion is None:
            return None
        path = self.champion_store.save(champion, name=name)
        if path and make_active:
            self.set_active_champion(champion, path)
        if path:
            self.last_saved_best_key = (champion.get("organism_id"), champion.get("fitness"))
        return path

    def saved_champions(self) -> List[Dict[str, Any]]:
        return self.champion_store.list()

    def set_active_champion(self, champion: Dict[str, Any], path: Optional[str] = None) -> None:
        self.active_champion = dict(champion)
        self.active_champion["source"] = "saved"
        self.champion_store.set_active(self.active_champion, path)

    def rebirth_champion(self) -> Optional[Dict[str, Any]]:
        """The champion a rebirth starts from: active seed, else best-ever."""
        if self.active_champion and isinstance(self.active_champion.get("architecture"), dict):
            return self.active_champion
        return self.best_ever

    # ------------------------------------------------------------ rebirth
    def rebirth_from_champion(self, champion: Optional[Dict[str, Any]] = None, count: Optional[int] = None,
                              reason: str = "manual") -> Dict[str, Any]:
        """Start a new era: spawn mutated offspring of a champion.

        Works in an empty world (after extinction) and in a populated one (adds
        the offspring, up to ``max_organisms``). Deterministic for a given seed.
        """
        champion = champion or self.rebirth_champion()
        if champion is None or not isinstance(champion.get("architecture"), dict):
            return {"ok": False, "reason": "no_champion", "spawned": 0}
        count = self.rebirth_count if count is None else max(1, int(count))
        base_rate = champion.get("mutation_rate")
        if base_rate is None:
            base_rate = self.rebirth_mutation_rate
        spawned = []
        for _ in range(count):
            if len(self.organisms) >= self.max_organisms:
                break
            try:
                architecture = architecture_from_dict(champion["architecture"], limits=self.limits)
            except Exception:  # noqa: BLE001 - a corrupt champion must not crash the world
                return {"ok": False, "reason": "bad_champion", "spawned": len(spawned)}
            rate = float(base_rate)
            adaptation = self._adaptation()
            if adaptation:
                rate = adapt_mutation_rate(rate, self.rng, **adaptation)
            if rate > 0:
                Sandbox.execute_safely(architecture.mutate, rate, self.rng, {"rebirth": True})
            x = self.rng.randint(0, self.env.width - 1)
            y = self.rng.randint(0, self.env.height - 1)
            organism = self.spawn_organism(x, y, architecture=architecture, origin="champion_rebirth")
            organism.generation = int(champion.get("generation", 1) or 1) + 1
            parent = champion.get("organism_id")
            if parent:
                organism.parents = [str(parent)]
                organism.parent_id = str(parent)
            if adaptation:
                organism.mutation_rate = rate
            organism.arch_origin["champion_species"] = champion.get("species")
            spawned.append(organism.id)
        if not spawned:
            return {"ok": False, "reason": "world_full", "spawned": 0}
        self.era += 1
        self.rebirths += 1
        self.last_rebirth = {
            "tick": int(self.tick_count),
            "era": int(self.era),
            "spawned": len(spawned),
            "reason": reason,
            "species": champion.get("species"),
            "fitness": champion.get("fitness"),
            "champion_source": champion.get("source", "world"),
        }
        self.lineage_events.append(dict(self.last_rebirth, event="rebirth"))
        self.lineage_events = self.lineage_events[-500:]
        return dict(self.last_rebirth, ok=True)

    def _handle_champions_after_step(self) -> None:
        if getattr(self, "open_mode", False):
            # v0.11: open mode has its own extinction rule (longest-lived seeds)
            self._open_after_step()
            return
        self.update_best_ever()
        empty = not any(organism.alive for organism in self.organisms)
        if empty:
            if self.champion_autosave_on_extinction and self.best_ever is not None:
                key = (self.best_ever.get("organism_id"), self.best_ever.get("fitness"))
                if key != self.last_saved_best_key:
                    self.save_champion(self.best_ever, name="best_ever_auto")
            if self.rebirth_enabled:
                self.rebirth_from_champion(reason="extinction")
            return
        interval = self.champion_autosave_interval
        if interval > 0 and self.tick_count % interval == 0:
            best = self.champion_for_saving()
            if best is not None:
                key = (best.get("organism_id"), best.get("fitness"))
                if key != self.last_saved_best_key:
                    self.save_champion(best, name="best_auto")

    # ------------------------------------------------------------ persist
    def champions_to_dict(self) -> Dict[str, Any]:
        return {
            "era": self.era,
            "rebirths": self.rebirths,
            "best_ever": self.best_ever,
            "species_colors": self.species_colors.to_dict(),
        }

    def champions_from_dict(self, data: Dict[str, Any]) -> None:
        try:
            self.era = max(1, int(data.get("era", 1) or 1))
            self.rebirths = max(0, int(data.get("rebirths", 0) or 0))
        except (TypeError, ValueError):
            self.era, self.rebirths = 1, 0
        best = data.get("best_ever")
        self.best_ever = best if isinstance(best, dict) and isinstance(best.get("architecture"), dict) else self.best_ever
        if isinstance(data.get("species_colors"), dict):
            self.species_colors = SpeciesColors.from_dict(data["species_colors"])
