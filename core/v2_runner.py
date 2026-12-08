"""ARTIM v2 runner: one organism at a time, lineages in sequence.

Evolution designs, learning fills:
* the genome holds design/hyper-parameters only (sizes, rates, curiosity,
  discount, eye). Weights are never randomly scrambled.
* ``v2_inherit`` (default True): the next life keeps the learned weights
  exactly (no noise) and the same genome.
* ``v2_inherit`` False: the next life is born from the genome of the
  longest-lived recent life, mutated, and learns from scratch. Selection is
  only implicit (lifespan), there is no score function.
"""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional

from cognition.v2.brain import GENOME_DEFAULTS, V2Brain, mutate_genome
from world.v2_world import MAX_LEVEL, V2World

V2_RUN_DEFAULTS: Dict[str, Any] = {
    "v2_learning": True, "v2_curiosity": None, "v2_inherit": True, "v2_pool": 8,
    "v2_life_history": 100000,
}


class V2Runner:
    def __init__(self, config: Optional[Dict[str, Any]] = None, seed: Optional[int] = None) -> None:
        cfg = dict(V2_RUN_DEFAULTS)
        cfg.update(config or {})
        self.cfg = cfg
        self.seed = seed if seed is not None else random.SystemRandom().randrange(1, 2 ** 31)
        self.rng = random.Random(self.seed)
        self.world = V2World(cfg, seed=self.rng.randrange(2 ** 31))
        genome = dict(GENOME_DEFAULTS)
        genome.update(cfg.get("v2_genome") or {})
        if cfg.get("v2_curiosity") is not None:
            genome["curiosity"] = float(cfg["v2_curiosity"])
        self.brain = self._new_brain(genome)
        self.life = 1
        self.lives: List[Dict[str, Any]] = []
        self.max_level = self.world.level
        self.level_history: List[Dict[str, Any]] = [{"tick": 0, "level": self.world.level, "life": 1}]
        self.tick = 0
        self.level_start_tick = 0
        self.level_start_life = 1
        self._life = self._life_start()
        self.last_step_seconds = 0.0

    def _new_brain(self, genome: Dict[str, Any], weights_from: Optional[V2Brain] = None) -> V2Brain:
        if weights_from is not None:
            return weights_from.clone_weights(seed=self.rng.randrange(2 ** 31))
        dim = self.world.obs_dim(int(genome["eye_rays"]))
        return V2Brain(dim, genome, seed=self.rng.randrange(2 ** 31), learning=bool(self.cfg["v2_learning"]))

    def _life_start(self) -> Dict[str, Any]:
        return {"life": self.life, "start": self.tick, "reward": 0.0, "curiosity": 0.0,
                "pred_err": 0.0, "base_err": 0.0, "n": 0, "level": self.world.level,
                "counters0": dict(self.world.counters), "genome": dict(self.brain.genome)}

    # ----------------------------------------------------------- tick
    def step(self) -> float:
        t0 = time.perf_counter()
        w, b, g = self.world, self.brain, self.brain.genome
        obs = w.observe(g["eye_rays"], g["eye_fov"], g["eye_range"])
        actions = b.act(obs)
        reward, died = w.step(actions)
        b.observe(reward, died)
        self.tick += 1
        cur = self._life
        cur["reward"] += reward
        cur["curiosity"] += b.last_curiosity
        cur["pred_err"] += b.err_fast
        cur["base_err"] += b.base_err
        cur["n"] += 1
        if died:
            self._end_life()
        elif self.tick % 1000 == 0:
            self._curriculum(sustain_only=True)
        self.last_step_seconds = time.perf_counter() - t0
        return reward

    def _end_life(self) -> None:
        w = self.world
        cur = self._life
        n = max(1, cur["n"])
        c0 = cur["counters0"]
        actions = {k: v - c0.get(k, 0) for k, v in w.counters.items() if v - c0.get(k, 0)}
        rec = {"life": cur["life"], "start": cur["start"], "end": self.tick, "lifespan": w.age,
               "level": w.level, "reward": round(cur["reward"], 3), "curiosity": round(cur["curiosity"] / n, 5),
               "pred_err": round(cur["pred_err"] / n, 5), "base_err": round(cur["base_err"] / n, 5),
               "actions": actions, "genome": cur["genome"]}
        self.lives.append(rec)
        if len(self.lives) > int(self.cfg["v2_life_history"]):
            del self.lives[0]
        self._curriculum()
        if self.cfg["v2_inherit"]:
            self.brain = self._new_brain(self.brain.genome, weights_from=self.brain)
        else:
            pool = self.lives[-int(self.cfg["v2_pool"]):]
            parent = max(pool, key=lambda r: r["lifespan"])["genome"]
            self.brain = self._new_brain(mutate_genome(parent, self.rng))
        w.respawn()
        self.life += 1
        self._life = self._life_start()

    def _curriculum(self, sustain_only: bool = False) -> None:
        """World rule (no reward): advance after a long stable window, regress on collapse."""
        w = self.world
        c = w.cfg
        if not c["v2_auto_advance"]:
            return
        recent = [r for r in self.lives if r["level"] == w.level and r["life"] >= self.level_start_life]
        at_level = self.tick - self.level_start_tick
        if w.level < MAX_LEVEL and at_level >= int(c["v2_advance_min_ticks"]):
            if w.age >= int(c["v2_advance_sustain"]):
                self.set_level(w.level + 1, "sustained_life")
                return
            k = int(c["v2_advance_window"])
            if not sustain_only and len(recent) >= k and min(r["lifespan"] for r in recent[-k:]) >= int(c["v2_advance_lifespan"]):
                self.set_level(w.level + 1, "stable_window")
                return
        if sustain_only or not c["v2_regress"] or w.level == 0:
            return
        k = int(c["v2_regress_window"])
        if len(recent) >= k and max(r["lifespan"] for r in recent[-k:]) < int(c["v2_regress_lifespan"]):
            self.set_level(w.level - 1, "collapse")

    def set_level(self, level: int, reason: str = "manual") -> None:
        self.world.set_level(level)
        self.max_level = max(self.max_level, self.world.level)
        self.level_start_tick = self.tick
        self.level_start_life = self.life + 1
        self.level_history.append({"tick": self.tick, "level": self.world.level, "life": self.life, "reason": reason})

    # -------------------------------------------------------- brain files
    def save_brain(self, path: Optional[str] = None) -> str:
        """Save the learned brain (versioned .npz, atomic). See ``core/brain_io.py``."""
        from core import brain_io

        return brain_io.save_manual(self, path)

    def load_brain(self, path: str, restore_level: bool = True):
        """Load a brain file (migrating / partially loading if needed); returns the report."""
        from core import brain_io

        return brain_io.load_into_runner(self, path, restore_level=restore_level)

    # -------------------------------------------------------- stats
    def stats(self) -> Dict[str, Any]:
        b = self.brain
        return {"tick": self.tick, "life": self.life, "level": self.world.level, "max_level": self.max_level,
                "age": self.world.age, "energy": round(self.world.energy, 2),
                "feeling": round(self.world.last_reward, 3), "curiosity": round(b.last_curiosity, 5),
                "pred_err": round(b.err_fast, 5), "base_err": round(b.base_err, 5),
                "last_lifespans": [r["lifespan"] for r in self.lives[-10:]],
                "longest": max((r["lifespan"] for r in self.lives), default=0),
                "learning": b.learning, "updates": b.updates}

    def to_dict(self) -> Dict[str, Any]:
        return {"seed": self.seed, "cfg": {k: v for k, v in self.cfg.items() if isinstance(v, (int, float, str, bool, type(None)))},
                "world": self.world.to_dict(), "brain": self.brain.to_dict(), "life": self.life,
                "lives": self.lives[-500:], "tick": self.tick, "max_level": self.max_level}

    def load(self, d: Dict[str, Any]) -> None:
        self.world.load(d.get("world") or {})
        if d.get("brain"):
            self.brain = V2Brain.from_dict(d["brain"], seed=self.rng.randrange(2 ** 31))
        self.life = int(d.get("life", 1))
        self.lives = list(d.get("lives") or [])
        self.tick = int(d.get("tick", 0))
        self.max_level = int(d.get("max_level", self.world.level))
        self._life = self._life_start()
