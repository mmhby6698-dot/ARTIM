"""Single-learner brain (v0.17, mode ``single_learner`` ONLY).

This is the one place in ARTIM where a scalar "pain/pleasure" signal changes
an organism's weights during its life. It is deliberately NOT used by the
classic or open modes.

Mechanism (stdlib only):

* input vector ``x`` = raw numbers in a fixed order (``INPUT_KEYS`` +
  ``VISION_SLOTS`` rays x 4). The network never sees names, only positions.
* small recurrent memory ``m`` (leaky units) appended to the input.
* one tanh hidden layer ``h``; outputs ``y = tanh(W2 [h, z] + noise)``.
* exploration: Gaussian noise on every hidden, memory and output
  pre-activation (node perturbation).
* three-factor rule: an eligibility trace per weight accumulates
  ``noise_i * input_j`` and decays with ``trace_decay``; when a reward
  arrives every weight moves by ``lr * (reward - baseline) * trace``.
  ``baseline`` is a running average of reward. This is REINFORCE with
  Gaussian policy / node perturbation.
* two linear prediction heads (next energy ratio, next food-here) trained by
  a plain delta rule; their error is an observation and also a sensor.

No branch anywhere reads what an input *means*. Actions come only from the
numeric outputs; the world applies their physical effects.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional

from cognition.contract import Action, CognitiveArchitecture, Limits, step_from_value
from cognition.registry import register_architecture

__all__ = ["SingleLearnerNet", "INPUT_KEYS", "OUTPUT_KEYS", "VISION_SLOTS", "EYE_BOUNDS"]

# Raw sensor keys copied into the input vector (order = identity; no meaning used).
INPUT_KEYS = (
    "energy_ratio", "resource_here", "nearest_dx", "nearest_dy", "nearest_resource_dist",
    "nearby_amount", "terrain_fertile", "terrain_hazard", "hazard_here", "night", "storm",
    "day_phase", "signal_value", "signal_strength", "signal_dx", "signal_dy",
    "human_value", "human_strength", "human_dx", "human_dy", "human_broadcast",
    "sl_carry_a", "sl_carry_b", "sl_carry_c", "sl_seed_here", "sl_plant_here",
    "sl_block_n", "sl_block_e", "sl_block_s", "sl_block_w", "sl_enclosed",
    "sl_threat_dx", "sl_threat_dy", "sl_threat_dist",
    "sl_presence_dx", "sl_presence_dy", "sl_presence_dist", "sl_presence_on",
    "sl_pattern_a", "sl_pattern_b", "sl_pattern_c",
    "sl_feeling", "sl_facing_cos", "sl_facing_sin",
    "pred_err_energy", "pred_err_food",
)
VISION_SLOTS = 16  # max rays; unused slots are zero so the input size never changes
VISION_CHANNELS = 4  # 3 colour-like channels + normalised distance
OUTPUT_KEYS = ("move_x", "move_y", "rest", "turn", "grab", "place", "sound_a", "sound_b", "sound_c")
EYE_BOUNDS = {"rays": (3, VISION_SLOTS), "fov": (0.4, 3.6), "range": (3.0, 24.0)}


def _clip(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def _scaled(sensors: Dict[str, float], key: str) -> float:
    try:
        value = float(sensors.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if key == "nearest_resource_dist":
        value = 1.0 if value >= 999.0 else value / 10.0
    elif key == "nearby_amount":
        value = value / 100.0
    return _clip(value, -3.0, 3.0)


class SingleLearnerNet(CognitiveArchitecture):
    arch_type = "single_learner"
    description = "reward-modulated (three-factor) recurrent net; single_learner mode only"

    def __init__(self, limits: Optional[Limits] = None, hidden: int = 16, memory: int = 4,
                 seed: Optional[int] = None) -> None:
        super().__init__(limits)
        self.n_in = len(INPUT_KEYS) + VISION_SLOTS * VISION_CHANNELS
        self.hidden = max(1, int(hidden))
        self.memory = max(0, int(memory))
        self.n_z = self.n_in + self.memory + 1  # + bias
        self.n_hz = self.hidden + self.n_z
        rng = random.Random(seed)
        scale1 = 1.0 / math.sqrt(self.n_z)
        self.w1 = [[rng.gauss(0.0, scale1) for _ in range(self.n_z)] for _ in range(self.hidden)]
        self.w2 = [[0.0] * self.n_hz for _ in OUTPUT_KEYS]
        self.wm = [[rng.gauss(0.0, 1.0 / math.sqrt(self.n_hz)) for _ in range(self.n_hz)] for _ in range(self.memory)]
        self.wp = [[0.0] * self.n_hz for _ in range(2)]
        # hyper-parameters (configurable by the engine)
        self.lr = 0.005
        self.trace_decay = 0.9
        self.baseline_rate = 0.01
        self.noise = 0.5
        self.memory_leak = 0.3
        self.pred_lr = 0.01
        self.learning = True
        # eye genome (mutates on respawn, bounded)
        self.eye = {"rays": 10, "fov": 2.0, "range": 12.0}
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self) -> None:
        super().reset()
        self.m = [0.0] * self.memory
        self.e1 = [[0.0] * self.n_z for _ in range(self.hidden)]
        self.e2 = [[0.0] * self.n_hz for _ in OUTPUT_KEYS]
        self.em = [[0.0] * self.n_hz for _ in range(self.memory)]
        self.baseline = 0.0
        self.outputs: Dict[str, float] = {k: 0.0 for k in OUTPUT_KEYS}
        self._x: List[float] = [0.0] * self.n_in
        self._hz: List[float] = [0.0] * self.n_hz
        self._pred = [0.0, 0.0]
        self._pred_hz: Optional[List[float]] = None
        self._prev_actual: Optional[List[float]] = None
        self._pred_err_mean = 0.0
        self._base_err_mean = 0.0
        self._pred_ready = False
        self.stm_reads_tick = 0
        self.stm_writes_tick = 0
        self.rewards_seen = 0
        self.reward_sum = 0.0

    # ---------------------------------------------------------- forward
    def observe(self, sensors: Dict[str, float]) -> None:
        sensors = dict(sensors or {})
        actual = [_clip(float(sensors.get("energy_ratio", 0.0) or 0.0), 0.0, 3.0),
                  _clip(float(sensors.get("resource_here", 0.0) or 0.0), 0.0, 1.0)]
        # train prediction heads on what actually happened, then score them
        if self._pred_hz is not None:
            err = [self._pred[i] - actual[i] for i in range(2)]
            for i in range(2):
                row = self.wp[i]
                step = self.pred_lr * err[i]
                if step:
                    for j, v in enumerate(self._pred_hz):
                        if v:
                            row[j] = _clip(row[j] - step * v, -8.0, 8.0)
            self._pred_err_mean = 0.5 * (abs(err[0]) + abs(err[1]))
            sensors["pred_err_energy"] = err[0]
            sensors["pred_err_food"] = err[1]
            if self._prev_actual is not None:
                self._base_err_mean = 0.5 * (abs(self._prev_actual[0] - actual[0]) + abs(self._prev_actual[1] - actual[1]))
                self._pred_ready = True
        self._prev_actual = actual
        x = [_scaled(sensors, key) for key in INPUT_KEYS]
        rays = sensors.get("sl_vision") or []
        for slot in range(VISION_SLOTS):
            if slot < len(rays):
                ray = rays[slot]
                x.extend(float(ray[c]) for c in range(VISION_CHANNELS))
            else:
                x.extend((0.0,) * VISION_CHANNELS)
        self._x = x
        self._last_sensors = sensors

    def decide(self) -> Action:
        rng = self._rng()
        z = self._x + self.m + [1.0]
        sigma = self.noise  # exploration is part of the policy in both conditions
        h = []
        for i, row in enumerate(self.w1):
            pre = sum(w * v for w, v in zip(row, z))
            n = rng.gauss(0.0, sigma) if sigma else 0.0
            h.append(math.tanh(pre + n))
            if self.learning:
                tr = self.e1[i]
                lam = self.trace_decay
                for j, v in enumerate(z):
                    tr[j] = lam * tr[j] + n * v
        hz = h + z
        out = {}
        for k, row in enumerate(self.w2):
            pre = sum(w * v for w, v in zip(row, hz))
            n = rng.gauss(0.0, sigma) if sigma else 0.0
            out[OUTPUT_KEYS[k]] = math.tanh(pre + n)
            if self.learning:
                tr = self.e2[k]
                lam = self.trace_decay
                for j, v in enumerate(hz):
                    tr[j] = lam * tr[j] + n * v
        # recurrent memory (leaky); counted as reads/writes for observation
        reads = sum(1 for v in self.m if abs(v) > 1e-3)
        writes = 0
        new_m = []
        for i, row in enumerate(self.wm):
            pre = sum(w * v for w, v in zip(row, hz))
            n = rng.gauss(0.0, sigma) if sigma else 0.0
            value = (1.0 - self.memory_leak) * self.m[i] + self.memory_leak * math.tanh(pre + n)
            if abs(value - self.m[i]) > 1e-3:
                writes += 1
            new_m.append(value)
            if self.learning:
                tr = self.em[i]
                lam = self.trace_decay
                for j, v in enumerate(hz):
                    tr[j] = lam * tr[j] + n * v
        self.m = new_m
        self.stm_reads_tick = reads
        self.stm_writes_tick = writes
        self._pred = [sum(w * v for w, v in zip(row, hz)) for row in self.wp]
        self._pred_hz = hz
        self._hz = hz
        self.outputs = out
        action = Action(
            (step_from_value(out["move_x"], 0.33), step_from_value(out["move_y"], 0.33)),
            rest=out["rest"] > 0.5,
            channel_values=dict(out),
        )
        self.last_action = action
        return action

    def _rng(self) -> random.Random:
        rng = getattr(self, "_random", None)
        if rng is None:
            rng = random.Random()
            self._random = rng
        return rng

    def seed_rng(self, seed: Any) -> None:
        self._random = random.Random(seed)

    # ---------------------------------------------------------- learning
    def apply_reward(self, reward: float) -> float:
        """Three-factor update: weights += lr * (reward - baseline) * trace."""
        reward = float(reward)
        self.rewards_seen += 1
        self.reward_sum += reward
        if not self.learning or self.lr <= 0:
            return 0.0
        advantage = reward - self.baseline
        self.baseline += self.baseline_rate * (reward - self.baseline)
        step = self.lr * advantage / max(1e-6, self.noise * self.noise)
        if step:
            for weights, traces in ((self.w1, self.e1), (self.w2, self.e2), (self.wm, self.em)):
                for row, tr in zip(weights, traces):
                    for j, t in enumerate(tr):
                        if t:
                            row[j] = _clip(row[j] + step * t, -8.0, 8.0)
        return advantage

    def learn(self, experience: Dict[str, Any]) -> None:
        """The world delivers reward through ``apply_reward``; nothing here."""

    # ---------------------------------------------------------- genome
    def mutate(self, mutation_rate: float = 0.2, rng: Any = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rng = rng or random
        rate = max(0.0, float(mutation_rate or 0.0))
        if rate <= 0:
            return {"changed": False, "events": [], "arch_type": self.arch_type}
        sigma = 0.1 * rate
        changed = 0
        for weights in (self.w1, self.w2, self.wm):
            for row in weights:
                for j in range(len(row)):
                    if rng.random() < rate:
                        row[j] = _clip(row[j] + rng.gauss(0.0, sigma), -8.0, 8.0)
                        changed += 1
        events = [{"op": "weight_noise", "count": changed, "sigma": round(sigma, 4)}]
        lo, hi = EYE_BOUNDS["rays"]
        if rng.random() < rate:
            self.eye["rays"] = int(_clip(self.eye["rays"] + rng.choice((-1, 1)), lo, hi))
            events.append({"op": "eye_rays", "value": self.eye["rays"]})
        lo, hi = EYE_BOUNDS["fov"]
        if rng.random() < rate:
            self.eye["fov"] = round(_clip(self.eye["fov"] + rng.gauss(0.0, 0.2), lo, hi), 4)
            events.append({"op": "eye_fov", "value": self.eye["fov"]})
        lo, hi = EYE_BOUNDS["range"]
        if rng.random() < rate:
            self.eye["range"] = round(_clip(self.eye["range"] + rng.gauss(0.0, 1.5), lo, hi), 4)
            events.append({"op": "eye_range", "value": self.eye["range"]})
        self.arch_version += 1
        return {"changed": bool(changed or len(events) > 1), "events": events, "arch_type": self.arch_type}

    def component_count(self) -> int:
        return self.hidden + self.memory + len(OUTPUT_KEYS)

    def connection_count(self) -> int:
        return self.hidden * self.n_z + (len(OUTPUT_KEYS) + self.memory) * self.n_hz

    def prediction_stats(self) -> Dict[str, Any]:
        return {"pred_err_mean": self._pred_err_mean, "base_err_mean": self._base_err_mean,
                "pred_ready": self._pred_ready}

    def stm_stats(self) -> Dict[str, Any]:
        act = sum(abs(v) for v in self.m) / len(self.m) if self.m else 0.0
        return {"stm_size": self.memory, "stm_activity": round(act, 4),
                "stm_write_activity": float(self.stm_writes_tick)}

    def io_profile(self) -> Dict[str, Any]:
        return {"arch_type": self.arch_type, "sensors": list(INPUT_KEYS) + ["sl_vision"],
                "channels": list(OUTPUT_KEYS), "required_sensors": []}

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update({"hidden": self.hidden, "memory": self.memory, "eye": dict(self.eye),
                     "lr": self.lr, "learning": self.learning, "baseline": round(self.baseline, 4)})
        return info

    # ---------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch_type": self.arch_type, "hidden": self.hidden, "memory": self.memory,
            "w1": [list(r) for r in self.w1], "w2": [list(r) for r in self.w2],
            "wm": [list(r) for r in self.wm], "wp": [list(r) for r in self.wp],
            "lr": self.lr, "trace_decay": self.trace_decay, "baseline_rate": self.baseline_rate,
            "noise": self.noise, "memory_leak": self.memory_leak, "pred_lr": self.pred_lr,
            "learning": self.learning, "eye": dict(self.eye), "baseline": self.baseline,
            "arch_version": self.arch_version,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]], limits: Optional[Limits] = None) -> "SingleLearnerNet":
        data = data or {}
        net = cls(limits, hidden=int(data.get("hidden", 16)), memory=int(data.get("memory", 4)), seed=0)
        for name in ("w1", "w2", "wm", "wp"):
            rows = data.get(name)
            current = getattr(net, name)
            if isinstance(rows, list) and len(rows) == len(current) and all(
                    isinstance(r, list) and len(r) == len(current[0]) for r in rows):
                setattr(net, name, [[float(v) for v in r] for r in rows])
        for key in ("lr", "trace_decay", "baseline_rate", "noise", "memory_leak", "pred_lr"):
            if key in data:
                setattr(net, key, float(data[key]))
        net.learning = bool(data.get("learning", True))
        eye = data.get("eye") or {}
        for key in net.eye:
            if key in eye:
                net.eye[key] = eye[key]
        net.baseline = float(data.get("baseline", 0.0) or 0.0)
        net.arch_version = int(data.get("arch_version", 0) or 0)
        return net

    @classmethod
    def starter(cls, limits: Optional[Limits] = None) -> "SingleLearnerNet":
        return cls(limits=limits)


register_architecture(SingleLearnerNet)
