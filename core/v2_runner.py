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

import logging
import random
import time
from typing import Any, Dict, List, Optional

from cognition.v2.brain import GENOME_DEFAULTS, V2Brain, mutate_genome
from cognition.v2.bio_brain import BIO_DEFAULTS, BioBrain
from world.v2_world import MAX_LEVEL, V2World

LOGGER = logging.getLogger("artim.v2")

V2_RUN_DEFAULTS: Dict[str, Any] = {
    "v2_learning": True, "v2_curiosity": None, "v2_inherit": True, "v2_pool": 8,
    "v2_life_history": 100000,
    # alpha.11: which learner a *new* brain uses ("v2" = current GRU brain, "bio" = spiking / free-energy)
    "v2_brain_kind": "v2",
    # alpha.7 brain growth (a generic learning rule, never a behaviour):
    # grow when the prediction error stops improving, keep every output unchanged.
    "v2_brain_growth": True,            # on/off for automatic growth (the manual button always works)
    "v2_brain_max_hidden": 128,         # cap of recurrent units
    "v2_brain_max_wm_hidden": 128,      # cap of world-model units
    "v2_growth_step": 8,                # units added per growth
    "v2_growth_wm": True,               # also grow the world model by the same step
    "v2_growth_check_ticks": 10000,     # one block of prediction-error averaging
    "v2_growth_window": 5,              # compare the mean of the last N blocks with the N before
    "v2_growth_min_improvement": 0.02,  # relative improvement below this = plateau
    "v2_growth_min_gap": 100000,        # minimum ticks between two automatic growths
    "v2_growth_on_level_up": True,      # also grow when a new highest level is first reached
    "v2_growth_init_scale": 0.1,        # size of the new units' incoming weights (x normal init)
    # alpha.8/alpha.9 optional episodic memory (None = keep what the brain / genome says)
    "v2_episodic": None,                # True/False: episodic memory of surprising events
    "v2_episodic_size": 32,             # remembered events when switched on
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
        self.brain_kind = str(cfg.get("v2_brain_kind") or "v2")
        if self.brain_kind not in ("v2", "bio"):
            self.brain_kind = "v2"
        genome = dict(BIO_DEFAULTS if self.brain_kind == "bio" else GENOME_DEFAULTS)
        genome.update(cfg.get("v2_genome") or {})
        if cfg.get("v2_curiosity") is not None and self.brain_kind == "v2":
            genome["curiosity"] = float(cfg["v2_curiosity"])
        self.brain = self._new_brain(genome)
        self.apply_feature_config()
        self.life = 1
        self.lives: List[Dict[str, Any]] = []
        self.max_level = self.world.level
        self.level_history: List[Dict[str, Any]] = [{"tick": 0, "level": self.world.level, "life": 1}]
        self.tick = 0
        self.level_start_tick = 0
        self.level_start_life = 1
        self._life = self._life_start()
        self.last_step_seconds = 0.0
        self.growth_events: List[Dict[str, Any]] = []
        self.last_growth_tick: Optional[int] = None
        self._reset_growth_window()

    def _new_brain(self, genome: Dict[str, Any], weights_from=None):
        if weights_from is not None:
            return weights_from.clone_weights(seed=self.rng.randrange(2 ** 31))
        dim = self.world.obs_dim(int(genome["eye_rays"]))
        seed = self.rng.randrange(2 ** 31)
        learning = bool(self.cfg["v2_learning"])
        kind = getattr(self, "brain_kind", None) or str(self.cfg.get("v2_brain_kind") or "v2")
        if kind == "bio":
            return BioBrain(dim, genome, seed=seed, learning=learning)
        return V2Brain(dim, genome, seed=seed, learning=learning)

    def start_fresh_brain(self, kind: Optional[str] = None):
        """Replace the current brain with a brand-new one of the chosen kind (world respawns)."""
        if kind is not None:
            self.set_brain_kind(kind)
        base = dict(BIO_DEFAULTS if self.brain_kind == "bio" else GENOME_DEFAULTS)
        # keep eye settings from the previous genome when present
        for key in ("eye_rays", "eye_fov", "eye_range"):
            if key in self.brain.genome:
                base[key] = self.brain.genome[key]
        base.update(self.cfg.get("v2_genome") or {})
        self.brain = self._new_brain(base)
        self.apply_feature_config()
        self.growth_events = []
        self.last_growth_tick = None
        self._reset_growth_window()
        self.world.respawn()
        self.life += 1
        self._life = self._life_start()

    def set_brain_kind(self, kind: str) -> None:
        """Remember which learner the next *fresh* brain should use (does not replace the current one)."""
        kind = "bio" if str(kind) == "bio" else "v2"
        self.brain_kind = kind
        self.cfg["v2_brain_kind"] = kind

    def brain_kind_of(self) -> str:
        return getattr(self.brain, "kind", "v2")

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
        self._grow_sum += b.err_fast
        self._grow_n += 1
        if self.tick % max(1, int(self.cfg["v2_growth_check_ticks"])) == 0:
            self._growth_block()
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
        old_max = self.max_level
        self.world.set_level(level)
        self.max_level = max(self.max_level, self.world.level)
        self.level_start_tick = self.tick
        self.level_start_life = self.life + 1
        self.level_history.append({"tick": self.tick, "level": self.world.level, "life": self.life, "reason": reason})
        self._reset_growth_window()  # prediction error is only compared within one level
        if (reason in ("sustained_life", "stable_window") and self.max_level > old_max
                and self.cfg["v2_brain_growth"] and self.cfg["v2_growth_on_level_up"] and self._gap_ok()):
            self.grow_brain(reason="level_up")

    # ------------------------------------------- episodic memory
    def apply_feature_config(self) -> None:
        """Apply ``v2_episodic`` from the config (if set) to the brain."""
        if self.cfg.get("v2_episodic") is not None:
            self.set_episodic(bool(self.cfg["v2_episodic"]))

    def set_episodic(self, on: bool) -> None:
        g = self.brain.genome
        g["episodic_size"] = int(self.cfg.get("v2_episodic_size", 32)) if on else 0
        if not on:
            self.brain.episodic = []

    def episodic_on(self) -> bool:
        return int(self.brain.genome.get("episodic_size", 0) or 0) > 0

    # -------------------------------------------------------- brain growth
    def _reset_growth_window(self) -> None:
        self._grow_hist: List[float] = []
        self._grow_sum = 0.0
        self._grow_n = 0

    def _gap_ok(self) -> bool:
        return self.last_growth_tick is None or self.tick - self.last_growth_tick >= int(self.cfg["v2_growth_min_gap"])

    def _growth_block(self) -> None:
        """Close one averaging block; grow if the prediction error has plateaued."""
        if self._grow_n:
            self._grow_hist.append(self._grow_sum / self._grow_n)
        self._grow_sum, self._grow_n = 0.0, 0
        c = self.cfg
        w = max(1, int(c["v2_growth_window"]))
        del self._grow_hist[:-2 * w]
        if not (c["v2_brain_growth"] and self.brain.learning) or len(self._grow_hist) < 2 * w or not self._gap_ok():
            return
        if self.plateau_improvement() < float(c["v2_growth_min_improvement"]):
            self.grow_brain(reason="plateau")

    def plateau_improvement(self) -> float:
        """Relative drop of the mean prediction error: last window vs the window before (1 = no data)."""
        w = max(1, int(self.cfg["v2_growth_window"]))
        if len(self._grow_hist) < 2 * w:
            return 1.0
        prev = sum(self._grow_hist[-2 * w:-w]) / w
        recent = sum(self._grow_hist[-w:]) / w
        return (prev - recent) / max(prev, 1e-12)

    def can_grow(self) -> bool:
        c, b = self.cfg, self.brain
        return b.H < int(c["v2_brain_max_hidden"]) or (bool(c["v2_growth_wm"]) and b.M < int(c["v2_brain_max_wm_hidden"]))

    def grow_brain(self, k: Optional[int] = None, reason: str = "manual") -> Optional[Dict[str, Any]]:
        """Add ``k`` silent units (default ``v2_growth_step``) up to the caps; returns the event or None."""
        c, b = self.cfg, self.brain
        step = int(k if k is not None else c["v2_growth_step"])
        kh = max(0, min(step, int(c["v2_brain_max_hidden"]) - b.H))
        kw = max(0, min(step, int(c["v2_brain_max_wm_hidden"]) - b.M)) if c["v2_growth_wm"] else 0
        if kh <= 0 and kw <= 0:
            return None
        old_h, old_m = b.H, b.M
        b.grow(kh, kw, init_scale=float(c["v2_growth_init_scale"]))
        ev = {"tick": self.tick, "life": self.life, "level": self.world.level, "reason": reason,
              "old_hidden": old_h, "new_hidden": b.H, "old_wm": old_m, "new_wm": b.M}
        self.growth_events.append(ev)
        self.last_growth_tick = self.tick
        self._reset_growth_window()
        LOGGER.info("brain growth at tick %d (%s): hidden %d -> %d, world model %d -> %d",
                    self.tick, reason, old_h, b.H, old_m, b.M)
        return ev

    # -------------------------------------------------------- brain files
    def save_brain(self, path: Optional[str] = None) -> str:
        """Save the learned brain (versioned .npz, atomic). See ``core/brain_io.py``."""
        from core import brain_io

        return brain_io.save_manual(self, path)

    def load_brain(self, path: str, restore_level: bool = True):
        """Load a brain file (migrating / partially loading if needed); returns the report."""
        from core import brain_io

        report = brain_io.load_into_runner(self, path, restore_level=restore_level)
        kind = getattr(self.brain, "kind", "v2")
        self.brain_kind = kind
        self.cfg["v2_brain_kind"] = kind
        return report

    # -------------------------------------------------------- stats
    def stats(self) -> Dict[str, Any]:
        b = self.brain
        return {"tick": self.tick, "life": self.life, "level": self.world.level, "max_level": self.max_level,
                "age": self.world.age, "energy": round(self.world.energy, 2),
                "feeling": round(self.world.last_reward, 3), "curiosity": round(b.last_curiosity, 5),
                "pred_err": round(b.err_fast, 5), "base_err": round(b.base_err, 5),
                "last_lifespans": [r["lifespan"] for r in self.lives[-10:]],
                "longest": max((r["lifespan"] for r in self.lives), default=0),
                "learning": b.learning, "updates": b.updates, "hidden": b.H, "wm_hidden": b.M,
                "growths": len(self.growth_events), "episodic_on": self.episodic_on(),
                "episodic": len(getattr(b, "episodic", []) or []),
                "brain_kind": self.brain_kind_of()}

    def to_dict(self) -> Dict[str, Any]:
        return {"seed": self.seed, "cfg": {k: v for k, v in self.cfg.items() if isinstance(v, (int, float, str, bool, type(None)))},
                "world": self.world.to_dict(), "brain": self.brain.to_dict(), "life": self.life,
                "lives": self.lives[-500:], "tick": self.tick, "max_level": self.max_level,
                "growth_events": self.growth_events[-200:]}

    def load(self, d: Dict[str, Any]) -> None:
        self.world.load(d.get("world") or {})
        if d.get("brain"):
            data = d["brain"]
            if data.get("kind") == "bio":
                self.brain = BioBrain.from_dict(data, seed=self.rng.randrange(2 ** 31))
                self.brain_kind = "bio"
            else:
                self.brain = V2Brain.from_dict(data, seed=self.rng.randrange(2 ** 31))
                self.brain_kind = "v2"
            self.cfg["v2_brain_kind"] = self.brain_kind
        self.life = int(d.get("life", 1))
        self.lives = list(d.get("lives") or [])
        self.tick = int(d.get("tick", 0))
        self.max_level = int(d.get("max_level", self.world.level))
        self.growth_events = list(d.get("growth_events") or [])
        self._reset_growth_window()
        self._life = self._life_start()
