"""Persistent spatial resource ecology (v0.16).

Pure world physics, no scores. Food grows locally in a few patches instead of
appearing uniformly anywhere:

* each patch has a centre, a radius, a kind (food / rich / toxic) and a phase;
* every ``regrowth_interval`` ticks a patch regrows a few cells inside its
  disc, never above ``cell_cap`` per cell -> heavy grazing depletes a patch and
  it recovers slowly;
* abundance follows a slow season (``season_length`` ticks, per-patch phase),
  so some patches bloom while others fade;
* some patches drift one cell every ``drift_interval`` ticks along a heading
  that rarely changes -> food slowly migrates;
* a small uniform ``background_spawn`` keeps the rest of the world from being
  totally barren;
* all food slowly spoils (``decay_amount`` units every ``decay_interval``
  ticks), so trails left by drifting patches and old background food fade
  instead of carpeting the world.

Everything is deterministic for a given world RNG and serialisable.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

__all__ = ["ResourceEcology", "ECOLOGY_DEFAULTS"]

ECOLOGY_DEFAULTS: Dict[str, float] = {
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
}

_HEADINGS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


class ResourceEcology:
    def __init__(self, params: Dict[str, Any] = None) -> None:
        cfg = dict(ECOLOGY_DEFAULTS)
        cfg.update({k: v for k, v in (params or {}).items() if k in ECOLOGY_DEFAULTS and v is not None})
        self.patch_count = max(0, int(cfg["ecology_patch_count"]))
        self.patch_radius = max(1.0, float(cfg["ecology_patch_radius"]))
        self.cell_cap = max(1.0, float(cfg["ecology_cell_cap"]))
        self.regrowth_interval = max(1, int(cfg["ecology_regrowth_interval"]))
        self.regrowth_cells = max(0.0, float(cfg["ecology_regrowth_cells"]))
        self.regrowth_amount = max(0.0, float(cfg["ecology_regrowth_amount"]))
        self.season_length = max(0, int(cfg["ecology_season_length"]))
        self.season_amplitude = max(0.0, min(1.0, float(cfg["ecology_season_amplitude"])))
        self.drift_interval = max(0, int(cfg["ecology_drift_interval"]))
        self.drift_fraction = max(0.0, min(1.0, float(cfg["ecology_drift_fraction"])))
        self.turn_chance = max(0.0, min(1.0, float(cfg["ecology_turn_chance"])))
        self.rich_fraction = max(0.0, min(1.0, float(cfg["ecology_rich_patch_fraction"])))
        self.toxic_fraction = max(0.0, min(1.0, float(cfg["ecology_toxic_patch_fraction"])))
        self.background_spawn = max(0, int(cfg["ecology_background_spawn"]))
        self.background_interval = max(1, int(cfg["ecology_background_interval"]))
        self.decay_interval = max(0, int(cfg["ecology_decay_interval"]))
        self.decay_amount = max(0.0, float(cfg["ecology_decay_amount"]))
        self.spoiled_total = 0.0
        self.patches: List[Dict[str, Any]] = []
        self.regrown_total = 0.0

    # ------------------------------------------------------------- layout
    def generate(self, env) -> None:
        rng = env.rng
        self.patches = []
        kinds_ok = bool(getattr(env, "rich_world", False))
        for _ in range(self.patch_count):
            roll = rng.random()
            kind = "food"
            if kinds_ok and roll < self.toxic_fraction:
                kind = "toxic"
            elif kinds_ok and roll < self.toxic_fraction + self.rich_fraction:
                kind = "rich"
            self.patches.append({
                "x": rng.randint(0, env.width - 1),
                "y": rng.randint(0, env.height - 1),
                "radius": round(self.patch_radius * rng.uniform(0.7, 1.3), 3),
                "kind": kind,
                "phase": round(rng.random(), 4),
                "heading": list(rng.choice(_HEADINGS)),
                "migrates": rng.random() < self.drift_fraction,
            })

    def season_factor(self, patch: Dict[str, Any], tick: int) -> float:
        if self.season_length <= 0 or self.season_amplitude <= 0:
            return 1.0
        angle = 2.0 * math.pi * (float(tick) / self.season_length + float(patch.get("phase", 0.0)))
        return max(0.0, 1.0 + self.season_amplitude * math.sin(angle))

    def _cell_in_patch(self, env, patch):
        rng = env.rng
        radius = float(patch.get("radius", self.patch_radius))
        r = radius * math.sqrt(rng.random())
        angle = rng.random() * 2.0 * math.pi
        x = int(round(patch["x"] + r * math.cos(angle)))
        y = int(round(patch["y"] + r * math.sin(angle)))
        return env.topology.normalize(x, y)

    def _grow(self, env, cell, amount, kind) -> float:
        if env.is_blocked(cell):
            return 0.0
        current = float(env.resources.get(cell, 0) or 0)
        room = self.cell_cap - current
        if room <= 0:
            return 0.0
        add = min(float(amount), room)
        existing = env.resource_kinds.get(cell) if cell in env.resources else None
        env.add_resource(cell, add, kind=existing or kind)
        return add

    def seed(self, env, count: int) -> None:
        """Initial resources: mostly inside patches, ~10% anywhere."""
        if not self.patches:
            self.generate(env)
        rng = env.rng
        count = max(0, int(count))
        for index in range(count):
            if self.patches and (index % 10) != 9:
                patch = rng.choice(self.patches)
                cell = self._cell_in_patch(env, patch)
                self._grow(env, cell, rng.randint(10, 30), patch["kind"])
            else:
                env.spawn_resources(count=1)

    # --------------------------------------------------------------- tick
    def tick(self, env, tick: int) -> None:
        tick = int(tick)
        rng = env.rng
        if tick % self.regrowth_interval == 0:
            for patch in self.patches:
                expected = self.regrowth_cells * self.season_factor(patch, tick)
                cells = int(expected)
                if rng.random() < expected - cells:
                    cells += 1
                for _ in range(cells):
                    cell = self._cell_in_patch(env, patch)
                    self.regrown_total += self._grow(env, cell, self.regrowth_amount, patch["kind"])
        if self.background_spawn > 0 and tick % self.background_interval == 0:
            env.spawn_resources(count=self.background_spawn)
        if self.decay_interval > 0 and self.decay_amount > 0 and tick % self.decay_interval == 0:
            for cell in list(env.resources):
                before = float(env.resources.get(cell, 0) or 0)
                env.remove_resource(cell, self.decay_amount)
                self.spoiled_total += min(before, self.decay_amount)
        if self.drift_interval > 0 and tick % self.drift_interval == 0:
            for patch in self.patches:
                if not patch.get("migrates"):
                    continue
                if rng.random() < self.turn_chance:
                    patch["heading"] = list(rng.choice(_HEADINGS))
                hx, hy = patch["heading"]
                nx, ny, hit = env.topology.step(patch["x"], patch["y"], hx, hy)
                if hit:  # bounded/reflective worlds bounce the patch heading
                    patch["heading"] = [-hx, -hy]
                patch["x"], patch["y"] = nx, ny

    # ------------------------------------------------------------ persist
    def params(self) -> Dict[str, Any]:
        return {
            "ecology_patch_count": self.patch_count, "ecology_patch_radius": self.patch_radius,
            "ecology_cell_cap": self.cell_cap, "ecology_regrowth_interval": self.regrowth_interval,
            "ecology_regrowth_cells": self.regrowth_cells, "ecology_regrowth_amount": self.regrowth_amount,
            "ecology_season_length": self.season_length, "ecology_season_amplitude": self.season_amplitude,
            "ecology_drift_interval": self.drift_interval, "ecology_drift_fraction": self.drift_fraction,
            "ecology_turn_chance": self.turn_chance, "ecology_rich_patch_fraction": self.rich_fraction,
            "ecology_toxic_patch_fraction": self.toxic_fraction,
            "ecology_background_spawn": self.background_spawn,
            "ecology_background_interval": self.background_interval,
            "ecology_decay_interval": self.decay_interval,
            "ecology_decay_amount": self.decay_amount,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {"params": self.params(), "patches": [dict(p) for p in self.patches],
                "regrown_total": round(self.regrown_total, 3), "spoiled_total": round(self.spoiled_total, 3)}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResourceEcology":
        data = data or {}
        eco = cls(data.get("params") or {})
        eco.patches = [dict(p) for p in (data.get("patches") or []) if isinstance(p, dict)]
        eco.regrown_total = float(data.get("regrown_total", 0.0) or 0.0)
        eco.spoiled_total = float(data.get("spoiled_total", 0.0) or 0.0)
        return eco
