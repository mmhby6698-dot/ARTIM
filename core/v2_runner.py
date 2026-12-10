"""ARTIM v2 runner: several organisms, each with its own learned brain.

Evolution designs, learning fills:
* the genome holds design/hyper-parameters only (sizes, rates, curiosity,
  discount, eye). Weights are never randomly scrambled.
* ``v2_inherit`` (default True): the next life keeps the learned weights
  exactly (no noise) and the same genome.
* ``v2_inherit`` False: the next life is born from the genome of the
  longest-lived recent life, mutated, and learns from scratch.

alpha.12: default is three organisms on one map. Curriculum (level up/down)
only looks at organism 0's lives so short deaths of fresh neighbours do not
thrash the shared world level. The bio brain from alpha.11 is removed.
"""

from __future__ import annotations

import logging
import random
import time
from typing import Any, Dict, List, Optional

from cognition.v2.brain import GENOME_DEFAULTS, V2Brain, mutate_genome
from world.v2_world import MAX_LEVEL, V2World

LOGGER = logging.getLogger("artim.v2")

V2_RUN_DEFAULTS: Dict[str, Any] = {
    "v2_learning": True, "v2_curiosity": None, "v2_inherit": True, "v2_pool": 8,
    "v2_life_history": 100000,
    "v2_n_orgs": 3,
    # alpha.7 brain growth
    "v2_brain_growth": True,
    "v2_brain_max_hidden": 128,
    "v2_brain_max_wm_hidden": 128,
    "v2_growth_step": 8,
    "v2_growth_wm": True,
    "v2_growth_check_ticks": 10000,
    "v2_growth_window": 5,
    "v2_growth_min_improvement": 0.02,
    "v2_growth_min_gap": 100000,
    "v2_growth_on_level_up": True,
    "v2_growth_init_scale": 0.1,
    # alpha.8/alpha.9 optional episodic memory
    "v2_episodic": None,
    "v2_episodic_size": 32,
}
GROWTH_REASONS_FA = {"plateau": "یادگیری به سقف رسیده بود", "level_up": "رسیدن به سطح تازه",
                     "manual": "دکمهٔ «رشد مغز»"}


class V2Runner:
    def __init__(self, config: Optional[Dict[str, Any]] = None, seed: Optional[int] = None) -> None:
        cfg = dict(V2_RUN_DEFAULTS)
        cfg.update(config or {})
        self.cfg = cfg
        self.seed = seed if seed is not None else random.SystemRandom().randrange(1, 2 ** 31)
        self.rng = random.Random(self.seed)
        self.world = V2World(cfg, seed=self.rng.randrange(2 ** 31))
        self.n_orgs = self.world.n_orgs
        genome = dict(GENOME_DEFAULTS)
        genome.update(cfg.get("v2_genome") or {})
        if cfg.get("v2_curiosity") is not None:
            genome["curiosity"] = float(cfg["v2_curiosity"])
        self.brains: List[V2Brain] = [self._new_brain(genome) for _ in range(self.n_orgs)]
        self.selected = 0
        self.apply_feature_config()
        self.life = 1
        self.lives_per_org: List[int] = [1] * self.n_orgs
        self.lives: List[Dict[str, Any]] = []  # organism-0 curriculum lives only
        self.all_lives: List[Dict[str, Any]] = []  # every organism's deaths
        self.max_level = self.world.level
        self.level_history: List[Dict[str, Any]] = [{"tick": 0, "level": self.world.level, "life": 1}]
        self.tick = 0
        self.level_start_tick = 0
        self.level_start_life = 1
        self._lives_cur: List[Dict[str, Any]] = [self._life_start(i) for i in range(self.n_orgs)]
        self.last_step_seconds = 0.0
        self.growth_events: List[Dict[str, Any]] = []
        self.last_growth_tick: Optional[int] = None
        self._reset_growth_window()

    # ---- brain accessors (selected organism is what UI / save-load touch) ----
    @property
    def brain(self) -> V2Brain:
        return self.brains[self.selected]

    @brain.setter
    def brain(self, value: V2Brain) -> None:
        self.brains[self.selected] = value

    def select(self, index: int) -> None:
        self.selected = max(0, min(self.n_orgs - 1, int(index)))
        self.world.selected = self.selected

    def _new_brain(self, genome: Dict[str, Any], weights_from=None) -> V2Brain:
        if weights_from is not None:
            return weights_from.clone_weights(seed=self.rng.randrange(2 ** 31))
        dim = self.world.obs_dim(int(genome["eye_rays"]))
        seed = self.rng.randrange(2 ** 31)
        learning = bool(self.cfg["v2_learning"])
        return V2Brain(dim, genome, seed=seed, learning=learning)

    def start_fresh_brain(self, kind: Optional[str] = None):
        """Replace the *selected* organism's brain with a brand-new v2 brain."""
        if kind is not None and str(kind) == "bio":
            raise ValueError("مغز شبیه مغز زنده در این نسخه حذف شده است.")
        base = dict(GENOME_DEFAULTS)
        for key in ("eye_rays", "eye_fov", "eye_range"):
            if key in self.brain.genome:
                base[key] = self.brain.genome[key]
        base.update(self.cfg.get("v2_genome") or {})
        self.brains[self.selected] = self._new_brain(base)
        self.apply_feature_config()
        # clear growth history only for a full reset of selected; keep list global but ok
        self.world.respawn(self.world.orgs[self.selected])
        self.lives_per_org[self.selected] += 1
        if self.selected == 0:
            self.life = self.lives_per_org[0]
        self._lives_cur[self.selected] = self._life_start(self.selected)

    def _life_start(self, org_index: int = 0) -> Dict[str, Any]:
        b = self.brains[org_index]
        return {"life": self.lives_per_org[org_index], "start": self.tick, "reward": 0.0,
                "curiosity": 0.0, "pred_err": 0.0, "base_err": 0.0, "n": 0,
                "level": self.world.level, "org": org_index,
                "counters0": dict(self.world.counters), "genome": dict(b.genome)}

    # ----------------------------------------------------------- tick
    def step(self) -> float:
        t0 = time.perf_counter()
        w = self.world
        actions = []
        for i, b in enumerate(self.brains):
            org = w.orgs[i]
            if not org.alive:
                actions.append((0, 0, 0))
                continue
            g = b.genome
            obs = w.observe(g["eye_rays"], g["eye_fov"], g["eye_range"], org_index=i)
            actions.append(tuple(b.act(obs)))
        results = w.step(actions)
        # w.step returns list when given list
        if not isinstance(results, list):
            results = [results]
        reward0 = 0.0
        for i, (reward, died) in enumerate(results):
            b = self.brains[i]
            if w.orgs[i].alive or died:
                b.observe(reward, died)
            cur = self._lives_cur[i]
            cur["reward"] += reward
            cur["curiosity"] += b.last_curiosity
            cur["pred_err"] += b.err_fast
            cur["base_err"] += b.base_err
            cur["n"] += 1
            if i == self.selected:
                self._grow_sum += b.err_fast
                self._grow_n += 1
            if died:
                self._end_life(i)
            if i == 0:
                reward0 = reward
        self.tick += 1
        if self._grow_n >= int(self.cfg["v2_growth_check_ticks"]):
            self._growth_block()
        self._curriculum(sustain_only=True)
        self.last_step_seconds = time.perf_counter() - t0
        return reward0

    def _end_life(self, org_index: int) -> None:
        cur = self._lives_cur[org_index]
        lifespan = max(0, self.tick - int(cur["start"]))
        n = max(1, int(cur["n"]))
        record = {
            "life": cur["life"], "org": org_index, "lifespan": lifespan,
            "reward": cur["reward"], "curiosity": cur["curiosity"] / n,
            "pred_err": cur["pred_err"] / n, "base_err": cur["base_err"] / n,
            "level": cur["level"], "genome": dict(cur["genome"]),
            "end_tick": self.tick,
        }
        self.all_lives.append(record)
        if len(self.all_lives) > int(self.cfg["v2_life_history"]):
            del self.all_lives[: len(self.all_lives) - int(self.cfg["v2_life_history"])]
        # curriculum only tracks organism 0
        if org_index == 0:
            self.lives.append(record)
            if len(self.lives) > int(self.cfg["v2_life_history"]):
                del self.lives[: len(self.lives) - int(self.cfg["v2_life_history"])]
            self._curriculum(sustain_only=False)

        # inherit / respawn this organism
        b = self.brains[org_index]
        if not self.cfg["v2_inherit"]:
            pool = [r for r in self.all_lives if r.get("org") == org_index][-int(self.cfg["v2_pool"]):]
            if not pool:
                pool = self.all_lives[-int(self.cfg["v2_pool"]):]
            best = max(pool, key=lambda r: r["lifespan"]) if pool else None
            genome = mutate_genome(best["genome"] if best else b.genome, self.rng)
            self.brains[org_index] = self._new_brain(genome)
            self.apply_feature_config()
        self.world.respawn(self.world.orgs[org_index])
        self.lives_per_org[org_index] += 1
        if org_index == 0:
            self.life = self.lives_per_org[0]
        self._lives_cur[org_index] = self._life_start(org_index)

    def _curriculum(self, sustain_only: bool = False) -> None:
        if not self.cfg.get("v2_auto_advance", True):
            return
        w = self.world
        # sustain: long unbroken life of organism 0
        age0 = w.orgs[0].age if w.orgs else 0
        if age0 >= int(self.cfg.get("v2_advance_sustain", 60000)) and w.level < MAX_LEVEL:
            if self.tick - self.level_start_tick >= int(self.cfg.get("v2_advance_min_ticks", 50000)):
                self.set_level(w.level + 1, "sustained_life")
                return
        if sustain_only:
            return
        window = int(self.cfg.get("v2_advance_window", 10))
        need = int(self.cfg.get("v2_advance_lifespan", 2000))
        recent = self.lives[-window:]
        if len(recent) >= window and all(r["lifespan"] >= need for r in recent) and w.level < MAX_LEVEL:
            if self.tick - self.level_start_tick >= int(self.cfg.get("v2_advance_min_ticks", 50000)):
                self.set_level(w.level + 1, "stable_window")
                return
        if self.cfg.get("v2_regress", True) and w.level > 0:
            rw = int(self.cfg.get("v2_regress_window", 8))
            rneed = int(self.cfg.get("v2_regress_lifespan", 300))
            recent = self.lives[-rw:]
            if len(recent) >= rw and all(r["lifespan"] < rneed for r in recent):
                self.set_level(w.level - 1, "collapse")

    def set_level(self, level: int, reason: str = "manual") -> None:
        level = max(0, min(MAX_LEVEL, int(level)))
        old_max = self.max_level
        self.world.set_level(level)
        self.max_level = max(self.max_level, self.world.level)
        self.level_start_tick = self.tick
        self.level_start_life = self.life
        self.level_history.append({"tick": self.tick, "level": self.world.level, "life": self.life, "reason": reason})
        self._reset_growth_window()
        if (reason in ("sustained_life", "stable_window") and self.max_level > old_max
                and self.cfg.get("v2_brain_growth", True) and self.cfg.get("v2_growth_on_level_up", True)
                and self._gap_ok()):
            self.grow_brain(reason="level_up")

    def apply_feature_config(self) -> None:
        epi = self.cfg.get("v2_episodic")
        size = int(self.cfg.get("v2_episodic_size", 32))
        for b in self.brains:
            if epi is True:
                b.genome["episodic_size"] = size
            elif epi is False:
                b.genome["episodic_size"] = 0

    def set_episodic(self, on: bool) -> None:
        self.cfg["v2_episodic"] = bool(on)
        self.apply_feature_config()

    def episodic_on(self) -> bool:
        return int(self.brain.genome.get("episodic_size", 0) or 0) > 0

    def _reset_growth_window(self) -> None:
        self._grow_sum = 0.0
        self._grow_n = 0
        self._grow_blocks: List[float] = []

    def _gap_ok(self) -> bool:
        if self.last_growth_tick is None:
            return True
        return (self.tick - self.last_growth_tick) >= int(self.cfg["v2_growth_min_gap"])

    def _growth_block(self) -> None:
        if self._grow_n <= 0:
            return
        mean = self._grow_sum / self._grow_n
        self._grow_blocks.append(mean)
        self._grow_sum = 0.0
        self._grow_n = 0
        win = int(self.cfg["v2_growth_window"])
        if len(self._grow_blocks) < 2 * win:
            return
        if not self.cfg.get("v2_brain_growth", True):
            return
        if not self._gap_ok():
            return
        if self.plateau_improvement() < float(self.cfg["v2_growth_min_improvement"]):
            self.grow_brain(reason="plateau")

    def plateau_improvement(self) -> float:
        win = int(self.cfg["v2_growth_window"])
        if len(self._grow_blocks) < 2 * win:
            return 1.0
        older = sum(self._grow_blocks[-2 * win:-win]) / win
        newer = sum(self._grow_blocks[-win:]) / win
        if older <= 1e-12:
            return 1.0
        return (older - newer) / older

    def can_grow(self) -> bool:
        b = self.brain
        return (b.H < int(self.cfg["v2_brain_max_hidden"])
                or (self.cfg.get("v2_growth_wm", True) and b.M < int(self.cfg["v2_brain_max_wm_hidden"])))

    def grow_brain(self, k: Optional[int] = None, reason: str = "manual",
                   org_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        i = self.selected if org_index is None else int(org_index)
        b = self.brains[i]
        if not self.can_grow() and i == self.selected:
            # can_grow checks selected; for other index re-check
            pass
        k = int(k or self.cfg["v2_growth_step"])
        max_h = int(self.cfg["v2_brain_max_hidden"])
        max_m = int(self.cfg["v2_brain_max_wm_hidden"])
        add_h = max(0, min(k, max_h - b.H))
        add_m = max(0, min(k, max_m - b.M)) if self.cfg.get("v2_growth_wm", True) else 0
        if add_h <= 0 and add_m <= 0:
            return None
        old_h, old_m = b.H, b.M
        scale = float(self.cfg.get("v2_growth_init_scale", 0.1))
        b.grow(add_h, add_m if add_m else 0, init_scale=scale)
        ev = {"tick": self.tick, "org": i, "reason": reason,
              "old_hidden": old_h, "new_hidden": b.H,
              "old_wm": old_m, "new_wm": b.M}
        self.growth_events.append(ev)
        self.last_growth_tick = self.tick
        self._reset_growth_window()
        return ev

    def save_brain(self, path: Optional[str] = None) -> str:
        from core import brain_io
        return brain_io.write_brain(path or brain_io.new_manual_path(self.world.level), self)

    def load_brain(self, path: str, restore_level: bool = True):
        """Load a brain file into the *selected* organism."""
        from core import brain_io
        report = brain_io.load_into_runner(self, path, restore_level=restore_level)
        return report

    # -------------------------------------------------------- stats
    def stats(self) -> Dict[str, Any]:
        b = self.brain
        o = self.world.orgs[self.selected]
        return {"tick": self.tick, "life": self.lives_per_org[self.selected],
                "level": self.world.level, "max_level": self.max_level,
                "age": o.age, "energy": round(o.energy, 2),
                "feeling": round(o.last_reward, 3), "curiosity": round(b.last_curiosity, 5),
                "pred_err": round(b.err_fast, 5), "base_err": round(b.base_err, 5),
                "last_lifespans": [r["lifespan"] for r in self.lives[-10:]],
                "longest": max((r["lifespan"] for r in self.lives), default=0),
                "learning": b.learning, "updates": b.updates, "hidden": b.H, "wm_hidden": b.M,
                "growths": len(self.growth_events), "episodic_on": self.episodic_on(),
                "episodic": len(getattr(b, "episodic", []) or []),
                "n_orgs": self.n_orgs, "selected": self.selected,
                "org_ages": [oo.age for oo in self.world.orgs],
                "org_energy": [round(oo.energy, 1) for oo in self.world.orgs]}

    def org_stats_table(self) -> List[Dict[str, Any]]:
        """One row per organism for the «آمار هر سه موجود» table (display only)."""
        out = []
        w = self.world
        for i, o in enumerate(w.orgs):
            b = self.brains[i]
            oc = w.org_counters[i] if i < len(w.org_counters) else {}
            life = self.lives_per_org[i]
            out.append({
                "org": i, "alive": bool(o.alive), "energy": float(o.energy), "age": int(o.age),
                "life": int(life), "deaths": max(0, int(life) - 1),
                "neurons": int(getattr(b, "H", 0)), "pred_err": float(getattr(b, "err_fast", 0.0)),
                "eat": int(oc.get("eat", 0)), "emit": int(oc.get("emit", 0)),
                "eat_shared": int(oc.get("eat_shared", 0)),
                "together_eat": int(oc.get("together_eat", 0)),
                "group_blocked_predator": int(oc.get("group_blocked_predator", 0)),
            })
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"seed": self.seed,
                "cfg": {k: v for k, v in self.cfg.items()
                        if isinstance(v, (int, float, str, bool, type(None)))},
                "world": self.world.to_dict(),
                "brain": self.brains[0].to_dict(),
                "brains": [b.to_dict() for b in self.brains],
                "life": self.life, "lives": self.lives[-500:],
                "lives_per_org": list(self.lives_per_org),
                "tick": self.tick, "max_level": self.max_level,
                "growth_events": self.growth_events[-200:],
                "selected": self.selected}

    def load(self, d: Dict[str, Any]) -> None:
        self.world.load(d.get("world") or {})
        if d.get("brains"):
            self.brains = [V2Brain.from_dict(bd, seed=self.rng.randrange(2 ** 31))
                           for bd in d["brains"][:self.n_orgs]]
            while len(self.brains) < self.n_orgs:
                self.brains.append(self._new_brain(dict(GENOME_DEFAULTS)))
        elif d.get("brain"):
            data = d["brain"]
            if data.get("kind") == "bio":
                raise ValueError("مغز شبیه مغز زنده در این نسخه پشتیبانی نمی‌شود.")
            self.brains[0] = V2Brain.from_dict(data, seed=self.rng.randrange(2 ** 31))
        self.life = int(d.get("life", 1))
        self.lives = list(d.get("lives") or [])
        if d.get("lives_per_org"):
            self.lives_per_org = [int(x) for x in d["lives_per_org"][:self.n_orgs]]
            while len(self.lives_per_org) < self.n_orgs:
                self.lives_per_org.append(1)
        self.tick = int(d.get("tick", 0))
        self.max_level = int(d.get("max_level", self.world.level))
        self.growth_events = list(d.get("growth_events") or [])
        if "selected" in d:
            self.select(int(d["selected"]))
        self._reset_growth_window()
        self._lives_cur = [self._life_start(i) for i in range(self.n_orgs)]
