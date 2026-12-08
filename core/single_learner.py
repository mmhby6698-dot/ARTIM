"""Mode ``single_learner`` (v0.17): ONE organism that learns from pain/pleasure.

RULE EXCEPTION (by the owner's decision): this mode — and only this mode —
uses a scalar reward. reward = clip(delta_energy / scale) + direct human
pleasure/pain; death = a large negative reward. The reward drives the
three-factor plasticity of ``SingleLearnerNet`` and is also given back as a
raw sensor ("feeling"). Classic and open modes never import this mixin's
reward path.

No behaviour is written here: the controller only moves numbers between the
world and the brain. On death the organism respawns with its learned
weights plus mutation (fresh position, start energy, memory reset).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from cognition.sl_net import SingleLearnerNet
from core.sandbox import Sandbox
from world.sl_world import SL_DEFAULTS, SingleLearnerWorld

LOGGER = logging.getLogger(__name__)

SL_BRAIN_DEFAULTS = {
    "sl_learning": True, "sl_lr": 0.005, "sl_trace_decay": 0.9, "sl_noise": 0.5,
    "sl_baseline_rate": 0.01, "sl_reward_scale": 10.0, "sl_reward_clip": 1.0,
    "sl_death_reward": -5.0, "sl_mutation_rate": 0.3, "sl_start_energy": 150.0,
    "sl_hidden": 16, "sl_memory": 4, "sl_pred_lr": 0.01, "sl_life_history": 2000,
}


class SingleLearnerMixin:
    def _init_single_learner(self) -> None:
        mode = str(self.config.get("evolution_mode", "classic")).lower()
        self.single_mode = mode == "single_learner"
        if self.single_mode:
            self.evolution_mode = "single_learner"
            self.open_mode = False
            self.species_floor = 0
            self.max_organisms = 1
        cfg = dict(SL_BRAIN_DEFAULTS)
        cfg.update({k: self.config[k] for k in SL_BRAIN_DEFAULTS if k in self.config})
        self.sl_cfg = cfg
        self.sl_world: Optional[SingleLearnerWorld] = None
        self.sl_organism = None
        self.sl_life = 0
        self.sl_lives: List[Dict[str, Any]] = []
        self.sl_feeling = 0.0
        self.sl_current: Dict[str, Any] = {}

    # --------------------------------------------------------------- setup
    def _sl_world_params(self) -> Dict[str, Any]:
        return {k: self.config.get(k) for k in SL_DEFAULTS if k in self.config}

    def _sl_initialize(self) -> None:
        self.sl_world = SingleLearnerWorld(self.env, self.world_rng, self._sl_world_params())
        self.sl_world.populate()
        self.env.extra_sensors = self._sl_sensors
        self.env.extra_actions = self._sl_actions
        self.sl_life = 0
        self.sl_lives = []
        brain = SingleLearnerNet(self.limits, hidden=int(self.sl_cfg["sl_hidden"]),
                                 memory=int(self.sl_cfg["sl_memory"]), seed=self.rng.getrandbits(32))
        self._sl_configure_brain(brain)
        self._sl_spawn(brain, parents=[])

    def _sl_configure_brain(self, brain: SingleLearnerNet) -> None:
        cfg = self.sl_cfg
        brain.learning = bool(cfg["sl_learning"])
        brain.lr = float(cfg["sl_lr"])
        brain.trace_decay = float(cfg["sl_trace_decay"])
        brain.noise = float(cfg["sl_noise"])
        brain.baseline_rate = float(cfg["sl_baseline_rate"])
        brain.pred_lr = float(cfg["sl_pred_lr"])
        brain.seed_rng(self.rng.getrandbits(32))

    def _sl_free_cell(self):
        env = self.env
        for _ in range(200):
            cell = (self.rng.randint(0, env.width - 1), self.rng.randint(0, env.height - 1))
            if not env.is_blocked(cell):
                return cell
        return (0, 0)

    def _sl_spawn(self, brain, parents) -> Any:
        x, y = self._sl_free_cell()
        self.sl_life += 1
        organism = self.spawn_organism(x, y, architecture=brain, energy=float(self.sl_cfg["sl_start_energy"]),
                                       origin="sl_respawn" if parents else "sl_first", parents=parents,
                                       generation=self.sl_life)
        organism.sl_facing = self.rng.random() * 6.283185307179586
        organism.sl_carry = None
        self.sl_organism = organism
        self.sl_feeling = 0.0
        counters = dict(self.sl_world.counters) if self.sl_world else {}
        self.sl_current = {"life": self.sl_life, "start_tick": self.tick_count, "reward": 0.0,
                           "eaten": 0.0, "threat_ticks": 0, "counters_start": counters,
                           "actions_start": dict(getattr(self.env, "action_counts", {}) or {})}
        return organism

    # ------------------------------------------------------------- hooks
    def _sl_sensors(self, organism) -> Dict[str, Any]:
        brain = organism.cognition
        eye = getattr(brain, "eye", {"rays": 10, "fov": 2.0, "range": 12.0})
        out = self.sl_world.sensors(organism, self.tick_count, eye)
        out["sl_feeling"] = float(self.sl_feeling)
        return out

    def _sl_actions(self, organism, channels, move) -> None:
        self.sl_world.act(organism, channels, move, self.tick_count)

    # -------------------------------------------------------------- human
    def sl_feed(self) -> None:
        if self.sl_world is not None:
            self.sl_world.feed(self.sl_organism)

    def sl_punish(self) -> None:
        if self.sl_world is not None:
            self.sl_world.punish()

    def sl_pulse(self, kind: str) -> None:
        if self.sl_world is not None:
            self.sl_world.pulse_pattern(kind, self.tick_count + 1)

    def sl_set_presence(self, x, y) -> None:
        if self.sl_world is not None:
            self.sl_world.set_presence(x, y)

    def sl_clear_presence(self) -> None:
        if self.sl_world is not None:
            self.sl_world.clear_presence()

    # --------------------------------------------------------------- tick
    def _sl_reward(self, delta_energy: float, direct: float, died: bool) -> float:
        cfg = self.sl_cfg
        scale = max(1e-6, float(cfg["sl_reward_scale"]))
        clip = abs(float(cfg["sl_reward_clip"]))
        reward = max(-clip, min(clip, delta_energy / scale)) + float(direct)
        if died:
            reward = float(cfg["sl_death_reward"]) + float(direct)
        return reward

    def _sl_step(self):
        import time as _time

        started = _time.perf_counter()
        self.tick_count += 1
        self._publish_social_state()
        env = self.env
        env.tick_world(self.tick_count)
        if getattr(env, "ecology", None) is not None:
            env.ecology.tick(env, self.tick_count)
        else:
            interval = int(round(self._float_law("resource_spawn_interval", 10)))
            if interval > 0 and self.tick_count % interval == 0:
                env.spawn_resources(count=int(round(self._float_law("resource_spawn_rate", 5))))
        organism = self.sl_organism
        if organism is None or not organism.alive:
            self._sl_respawn(organism)
            organism = self.sl_organism
        energy_before = float(organism.energy)
        gained_before = float(getattr(organism, "energy_gained", 0.0) or 0.0)
        _ok, error = Sandbox.execute_safely(Sandbox.enforce_limits, organism.cognition, self.limits)
        if not error:
            _result, error = Sandbox.execute_safely(organism.perceive_and_act, env)
        if error:
            self._record_error(organism, Sandbox.summarise_error(error))
            organism.alive = False
        drain = self.sl_world.tick(self.tick_count, organism)
        if organism.energy <= 0:
            organism.alive = False
        died = not organism.alive
        direct = self.sl_world.take_direct_reward()
        reward = self._sl_reward(float(organism.energy) - energy_before, direct, died)
        self.sl_feeling = reward
        brain = organism.cognition
        if hasattr(brain, "apply_reward"):
            brain.apply_reward(reward)
        cur = self.sl_current
        cur["reward"] += reward
        cur["eaten"] += max(0.0, float(getattr(organism, "energy_gained", 0.0) or 0.0) - gained_before)
        if drain:
            cur["threat_ticks"] += 1
        env.tick_objects(self.tick_count, gate_ticks=int(round(self._float_law("object_gate_ticks", 0))))
        if getattr(self, "observation", None) is not None:
            self.observation.observe(self)
        if died:
            cur["cause"] = "threat" if drain else ("error" if error else "energy")
            self._sl_respawn(organism)
        self.last_step_seconds = _time.perf_counter() - started

    def _sl_respawn(self, dead) -> None:
        if dead is not None:
            self._sl_close_life(dead)
            self.organisms = [o for o in self.organisms if o is not dead]
            self._archive(dead)
            brain = dead.cognition.clone()
            brain.mutate(float(self.sl_cfg["sl_mutation_rate"]), self.rng, {"respawn": True})
            brain.reset()
            parents = [dead.id]
        else:
            brain = SingleLearnerNet(self.limits, hidden=int(self.sl_cfg["sl_hidden"]),
                                     memory=int(self.sl_cfg["sl_memory"]), seed=self.rng.getrandbits(32))
            parents = []
        self._sl_configure_brain(brain)
        self._sl_spawn(brain, parents)

    def _sl_close_life(self, organism) -> None:
        cur = self.sl_current
        start = dict(cur.get("counters_start") or {})
        now = dict(self.sl_world.counters)
        acts_start = dict(cur.get("actions_start") or {})
        acts_now = dict(getattr(self.env, "action_counts", {}) or {})
        actions = {k: now.get(k, 0) - start.get(k, 0) for k in now if now.get(k, 0) - start.get(k, 0)}
        for k in acts_now:
            diff = int(acts_now.get(k, 0)) - int(acts_start.get(k, 0))
            if diff:
                actions["body_" + k] = diff
        record = {
            "life": cur.get("life", self.sl_life), "start_tick": cur.get("start_tick", 0),
            "end_tick": self.tick_count, "lifespan": int(organism.age),
            "reward": round(cur.get("reward", 0.0), 4), "eaten": round(cur.get("eaten", 0.0), 3),
            "threat_ticks": cur.get("threat_ticks", 0), "cause": cur.get("cause", "energy"),
            "actions": actions, "eye": dict(getattr(organism.cognition, "eye", {}) or {}),
        }
        self.sl_lives.append(record)
        limit = int(self.sl_cfg["sl_life_history"])
        if len(self.sl_lives) > limit:
            del self.sl_lives[: len(self.sl_lives) - limit]

    # -------------------------------------------------------------- stats
    def single_learner_stats(self) -> Dict[str, Any]:
        org = self.sl_organism
        lives = self.sl_lives
        return {
            "life": self.sl_life, "lives_done": len(lives),
            "age": int(org.age) if org is not None else 0,
            "energy": round(float(org.energy), 2) if org is not None else 0.0,
            "feeling": round(float(self.sl_feeling), 4),
            "last_lifespans": [r["lifespan"] for r in lives[-10:]],
            "longest": max((r["lifespan"] for r in lives), default=0),
            "presence": list(self.sl_world.presence) if self.sl_world and self.sl_world.presence else None,
            "carry": getattr(org, "sl_carry", None) if org is not None else None,
            "counters": dict(self.sl_world.counters) if self.sl_world else {},
            "sounds": list(self.sl_world.sound_log[-10:]) if self.sl_world else [],
            "learning": bool(self.sl_cfg["sl_learning"]),
        }

    def sl_to_dict(self) -> Dict[str, Any]:
        return {"life": self.sl_life, "lives": list(self.sl_lives[-500:]), "feeling": self.sl_feeling,
                "world": self.sl_world.to_dict() if self.sl_world else None,
                "organism_id": self.sl_organism.id if self.sl_organism else None,
                "current": {k: v for k, v in self.sl_current.items()}}

    def sl_from_dict(self, data: Dict[str, Any]) -> None:
        if not data:
            return
        self.sl_life = int(data.get("life", 0) or 0)
        self.sl_lives = list(data.get("lives") or [])
        self.sl_feeling = float(data.get("feeling", 0.0) or 0.0)
        if self.sl_world is None:
            self.sl_world = SingleLearnerWorld(self.env, self.world_rng, self._sl_world_params())
        self.sl_world.load(data.get("world") or {})
        self.env.extra_sensors = self._sl_sensors
        self.env.extra_actions = self._sl_actions
        oid = data.get("organism_id")
        self.sl_organism = next((o for o in self.organisms if o.id == oid), self.organisms[0] if self.organisms else None)
        self.sl_current = dict(data.get("current") or {"reward": 0.0, "eaten": 0.0, "threat_ticks": 0})
