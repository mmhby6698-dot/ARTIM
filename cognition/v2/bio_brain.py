"""ARTIM bio brain: spiking neurons, local three-factor learning, free-energy surprise.

Inspired by DishBrain / free-energy ideas, not a copy of biology. The organism
still receives only raw numbers and no behaviour is written by hand.

* neurons: leaky integrate-and-fire (membrane, threshold, reset, refractory)
* micro-steps: several LIF steps per world tick; rates drive the actions
* local learning: eligibility traces at each synapse, gated by a neuromodulator
  (pain / pleasure + aversion to sensory surprise above its recent baseline)
* prediction: linear predictor of the next observation (surprise = free-energy signal)
* structure: weak synapses pruned, new ones sprouted; neuron count can grow
  (new units start silent so current behaviour is unchanged)

Same public surface as ``V2Brain`` for the runner and the UI.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from cognition.v2.brain import EMIT_HEAD, HEADS, N_ACT, V2Brain

KIND = "bio"

BIO_DEFAULTS: Dict[str, Any] = {
    "hidden": 32, "wm_hidden": 16, "lr": 0.002, "gamma": 0.95,
    "eye_rays": 7, "eye_fov": 1.6, "eye_range": 8,
    # LIF
    "bio_dt": 0.5, "bio_tau": 2.0, "bio_v_thresh": 1.0, "bio_v_reset": 0.0,
    "bio_refrac": 1, "bio_steps": 4, "bio_input_gain": 5.0,
    # learning
    "bio_elig_decay": 0.97, "bio_mod_decay": 0.8, "bio_surprise_coef": 0.15,
    "bio_pred_lr": 0.02, "bio_entropy": 0.02, "bio_w_max": 2.0,
    "bio_head_lr": 0.025, "bio_emit_bias": 4.0, "bio_baseline_decay": 0.995,
    "bio_mod_gate": 0.02,
    "bio_homeostasis": 0.004, "bio_rate_target": 0.15,
    # structural plasticity
    "bio_prune_every": 3000, "bio_prune_thresh": 0.02, "bio_sprout_rate": 0.0005,
}


def _softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


class BioBrain:
    """Spiking / free-energy style learner with the V2Brain public contract."""

    kind = KIND

    def __init__(self, obs_dim: int, genome: Optional[Dict[str, Any]] = None,
                 seed: Optional[int] = None, learning: bool = True) -> None:
        g = dict(BIO_DEFAULTS)
        g.update({k: v for k, v in (genome or {}).items() if v is not None})
        self.genome = g
        self.obs_dim = int(obs_dim)
        self.learning = bool(learning)
        self.rng = np.random.RandomState(seed if seed is not None else None)
        H = int(g["hidden"])
        M = int(g.get("wm_hidden", 16))
        D = self.obs_dim
        self.H, self.M = H, M
        r = self.rng
        self.W_in = r.randn(H, D).astype(float) / math.sqrt(max(1, D))
        self.b_h = np.zeros(H)
        self.W_rec = r.randn(H, H).astype(float) * (0.5 / math.sqrt(max(1, H)))
        np.fill_diagonal(self.W_rec, 0.0)
        self.W_a = r.randn(H, N_ACT).astype(float) * 0.05
        self.W_head: Dict[str, np.ndarray] = {}
        self.b_head: Dict[str, np.ndarray] = {}
        for name, n in HEADS:
            self.W_head[name] = r.randn(n, H).astype(float) * 0.01  # tiny noise for exploration
            self.b_head[name] = np.zeros(n)
        self.b_head["emit"][0] = float(g.get("bio_emit_bias", 4.0) or 0.0)
        self.W_pred = r.randn(D, H).astype(float) * (0.1 / math.sqrt(H))
        self.b_pred = np.zeros(D)
        self.e_in = np.zeros_like(self.W_in)
        self.e_rec = np.zeros_like(self.W_rec)
        self.e_a = np.zeros_like(self.W_a)
        self.e_head = {name: np.zeros_like(w) for name, w in self.W_head.items()}
        self.v = np.zeros(H)
        self.refrac = np.zeros(H, dtype=np.int32)
        self.spikes = np.zeros(H)
        self.rates = np.zeros(H)
        self.rates_out = np.zeros(H)
        self.a_prev = np.zeros(N_ACT)
        self._pred = None
        self._last_x = None
        self._pending_mod = 0.0
        self.mod = 0.0
        self.rew_baseline = 0.0
        self.surprise_baseline = 0.05
        self.updates = 0
        self.adam_t = 0
        self.p: Dict[str, np.ndarray] = {}
        self.slow = None
        self.adam_m: Dict[str, np.ndarray] = {}
        self.adam_v: Dict[str, np.ndarray] = {}
        self.episodic: List[Any] = []
        self.obs_mu = np.zeros(D)
        self.obs_var = np.ones(D)
        self.obs_count = 0
        self._prune_counter = 0
        self.err_fast = 0.0
        self.err_slow = 0.0
        self.base_err = 0.0
        self.last_curiosity = 0.0
        self.last_pred_err = 0.0
        self.curiosity_sum = 0.0
        self.curiosity_n = 0

    def reset_state(self) -> None:
        self.v[:] = 0.0
        self.refrac[:] = 0
        self.spikes[:] = 0.0
        self.rates[:] = 0.0
        self.rates_out[:] = 0.0
        self.a_prev[:] = 0.0
        self._pred = None
        self.e_in.fill(0.0)
        self.e_rec.fill(0.0)
        self.e_a.fill(0.0)
        for e in self.e_head.values():
            e.fill(0.0)

    @staticmethod
    def action_vector(actions) -> np.ndarray:
        return V2Brain.action_vector(actions)

    @staticmethod
    def world_action(actions) -> tuple:
        return V2Brain.world_action(actions)

    def _lif_block(self, x: np.ndarray) -> np.ndarray:
        g = self.genome
        dt = float(g["bio_dt"])
        tau = float(g["bio_tau"])
        thr = float(g["bio_v_thresh"])
        reset = float(g["bio_v_reset"])
        refrac_n = int(g["bio_refrac"])
        steps = max(1, int(g["bio_steps"]))
        gain = float(g["bio_input_gain"])
        decay = float(g["bio_elig_decay"])
        I_base = gain * (self.W_in.dot(x) + self.W_a.dot(self.a_prev) + self.b_h)
        rate_acc = np.zeros(self.H)
        spikes_prev = self.spikes.copy()
        for _ in range(steps):
            I = I_base + self.W_rec.dot(spikes_prev)
            active = self.refrac <= 0
            self.v[active] += dt * ((-self.v[active] + I[active]) / tau)
            self.refrac = np.maximum(0, self.refrac - 1)
            fired = (self.v >= thr) & active
            self.spikes = fired.astype(float)
            self.v[fired] = reset
            self.refrac[fired] = refrac_n
            rate_acc += self.spikes
            if self.learning and self.spikes.any():
                self.e_in *= decay
                self.e_rec *= decay
                self.e_a *= decay
                self.e_in += np.outer(self.spikes, x)
                self.e_rec += np.outer(self.spikes, spikes_prev)
                self.e_a += np.outer(self.spikes, self.a_prev)
                np.fill_diagonal(self.e_rec, 0.0)
            spikes_prev = self.spikes
        self.rates = rate_acc / float(steps)
        denom = float(np.mean(self.rates) + 0.05)
        self.rates_out = self.rates / denom
        return self.rates

    def _sample_actions(self, rates: np.ndarray) -> Tuple[int, ...]:
        actions = []
        decay = float(self.genome["bio_elig_decay"])
        ent = float(self.genome.get("bio_entropy", 0.0) or 0.0)
        for name, n in HEADS:
            logits = self.W_head[name].dot(rates) + self.b_head[name]
            probs = _softmax(logits)
            c = np.cumsum(probs)
            a = int(min(n - 1, np.searchsorted(c, self.rng.random_sample() * c[-1], side="right")))
            actions.append(a)
            if self.learning:
                self.e_head[name] *= decay
                grad = -probs
                grad[a] += 1.0
                self.e_head[name] += np.outer(grad, rates)
                if ent:
                    self.e_head[name] += ent * np.outer(-(probs * (np.log(probs + 1e-12) + 1.0)), rates)
        return tuple(actions)

    def _predict(self, rates: np.ndarray) -> np.ndarray:
        return self.W_pred.dot(rates) + self.b_pred

    def _update_predictor(self, rates: np.ndarray, target: np.ndarray) -> float:
        pred = self._predict(rates)
        err_vec = target - pred
        err = float(np.mean(err_vec ** 2))
        if self.learning:
            lr = float(self.genome.get("bio_pred_lr", 0.02))
            self.W_pred += lr * np.outer(err_vec, rates)
            self.b_pred += lr * err_vec
            wmax = float(self.genome.get("bio_w_max", 2.0))
            np.clip(self.W_pred, -wmax, wmax, out=self.W_pred)
        return err

    def _clip_weights(self) -> None:
        wmax = float(self.genome.get("bio_w_max", 2.0))
        for arr in (self.W_in, self.W_rec, self.W_a, self.W_pred):
            np.clip(arr, -wmax, wmax, out=arr)
        for w in self.W_head.values():
            np.clip(w, -wmax, wmax, out=w)
        np.fill_diagonal(self.W_rec, 0.0)

    def _homeostasis(self) -> None:
        h = float(self.genome.get("bio_homeostasis", 0.0) or 0.0)
        if not h:
            return
        target = float(self.genome.get("bio_rate_target", 0.15))
        err = target - self.rates
        self.b_h += h * err
        np.clip(self.b_h, -1.5, 1.5, out=self.b_h)
        self.W_in *= (1.0 + 0.25 * h * err)[:, None]

    def _apply_modulator(self, mod: float) -> None:
        if not self.learning or abs(mod) < float(self.genome.get("bio_mod_gate", 0.02)):
            return
        lr = float(self.genome["lr"])
        head_lr = float(self.genome.get("bio_head_lr", lr))
        # sensory weights are not reward-modulated (homeostasis handles them)
        self.W_rec += (0.1 * lr) * mod * self.e_rec
        self.W_a += (0.1 * lr) * mod * self.e_a
        for name in self.W_head:
            self.W_head[name] += head_lr * mod * self.e_head[name]
            self.b_head[name] += head_lr * mod * self.e_head[name].mean(axis=1)
        self._clip_weights()
        self.updates += 1
        self._prune_counter += 1
        if self._prune_counter >= int(self.genome.get("bio_prune_every", 3000)):
            self._prune_counter = 0
            self._structural_plasticity()

    def _structural_plasticity(self) -> None:
        thr = float(self.genome.get("bio_prune_thresh", 0.02))
        for W in (self.W_rec, self.W_a):
            W[np.abs(W) < thr] = 0.0
        np.fill_diagonal(self.W_rec, 0.0)
        rate = float(self.genome.get("bio_sprout_rate", 0.0) or 0.0)
        if rate <= 0:
            return
        H = self.H
        rs = self.rng
        n_rec = max(1, int(rate * H * H))
        for _ in range(n_rec):
            i, j = int(rs.randint(H)), int(rs.randint(H))
            if i != j and self.W_rec[i, j] == 0.0:
                self.W_rec[i, j] = rs.randn() * 0.05

    def act(self, x) -> tuple:
        x = np.asarray(x, dtype=float)
        if self._pred is not None:
            prev_rates = np.asarray(self.rates_out, dtype=float).copy()
            err = self._update_predictor(prev_rates, x)
            self.last_pred_err = err
            self.err_fast += 0.05 * (err - self.err_fast)
            self.err_slow += 0.005 * (err - self.err_slow)
            base = float(np.mean((self._last_x - x) ** 2)) if self._last_x is not None else err
            self.base_err += 0.05 * (base - self.base_err)
            surprise_coef = float(self.genome.get("bio_surprise_coef", 0.15))
            cur = surprise_coef * min(1.0, err)
            self.last_curiosity = cur
            self.curiosity_sum += cur
            self.curiosity_n += 1
            raw = self._pending_mod
            self._pending_mod = 0.0
            bd = float(self.genome.get("bio_baseline_decay", 0.995))
            self.rew_baseline = bd * self.rew_baseline + (1.0 - bd) * raw
            self.surprise_baseline = bd * self.surprise_baseline + (1.0 - bd) * err
            # advantage over expected feeling, minus surprise above its baseline
            mod = (raw - self.rew_baseline) - surprise_coef * max(0.0, err - self.surprise_baseline)
            decay = float(self.genome.get("bio_mod_decay", 0.8))
            self.mod = decay * self.mod + (1.0 - decay) * mod
            self._apply_modulator(self.mod)

        self._lif_block(x)
        if self.learning:
            self._homeostasis()
        rates_out = self.rates_out
        actions = self._sample_actions(rates_out)
        a_vec = self.action_vector(actions)
        self._pred = self._predict(rates_out)
        self._last_x = x
        self.a_prev = a_vec
        return self.world_action(actions)

    def observe(self, reward: float, done: bool) -> None:
        self._pending_mod += float(reward)
        if done:
            surprise_coef = float(self.genome.get("bio_surprise_coef", 0.15))
            raw = self._pending_mod
            self._pending_mod = 0.0
            bd = float(self.genome.get("bio_baseline_decay", 0.995))
            self.rew_baseline = bd * self.rew_baseline + (1.0 - bd) * raw
            err = float(self.last_pred_err)
            self.surprise_baseline = bd * self.surprise_baseline + (1.0 - bd) * err
            mod = (raw - self.rew_baseline) - surprise_coef * max(0.0, err - self.surprise_baseline)
            decay = float(self.genome.get("bio_mod_decay", 0.8))
            self.mod = decay * self.mod + (1.0 - decay) * mod
            self._apply_modulator(self.mod)
            self.reset_state()

    def grow(self, k_hidden: int = 8, k_wm: int = 0, init_scale: float = 0.1,
             seed: Optional[int] = None) -> Dict[str, int]:
        k_hidden, k_wm = max(0, int(k_hidden)), max(0, int(k_wm))
        if not (k_hidden or k_wm):
            return {"hidden": self.H, "wm_hidden": self.M}
        H, D = self.H, self.obs_dim
        H2 = H + k_hidden
        rs = np.random.RandomState(
            seed if seed is not None else (self.updates * 7919 + H * 131 + 1) % (2 ** 31)
        )
        sc = float(init_scale)

        def pad_rows(W, k, scale=0.0):
            add = rs.randn(k, W.shape[1]) * scale if scale else np.zeros((k, W.shape[1]))
            return np.vstack([W, add])

        def pad_cols(W, k):
            return np.hstack([W, np.zeros((W.shape[0], k))])

        if k_hidden:
            self.W_in = pad_rows(self.W_in, k_hidden, sc / math.sqrt(D))
            self.b_h = np.concatenate([self.b_h, np.zeros(k_hidden)])
            self.W_rec = pad_cols(self.W_rec, k_hidden)
            self.W_rec = pad_rows(self.W_rec, k_hidden, sc * 0.5 / math.sqrt(H2))
            self.W_rec[:, H:] = 0.0
            np.fill_diagonal(self.W_rec, 0.0)
            self.W_a = pad_rows(self.W_a, k_hidden, sc * 0.05)
            for name in self.W_head:
                self.W_head[name] = pad_cols(self.W_head[name], k_hidden)
            self.W_pred = pad_cols(self.W_pred, k_hidden)
            self.e_in = np.zeros_like(self.W_in)
            self.e_rec = np.zeros((H2, H2))
            self.e_a = np.zeros_like(self.W_a)
            self.e_head = {name: np.zeros_like(w) for name, w in self.W_head.items()}
            self.v = np.concatenate([self.v, np.zeros(k_hidden)])
            self.refrac = np.concatenate([self.refrac, np.zeros(k_hidden, dtype=np.int32)])
            self.spikes = np.concatenate([self.spikes, np.zeros(k_hidden)])
            self.rates = np.concatenate([self.rates, np.zeros(k_hidden)])
            self.rates_out = np.concatenate([self.rates_out, np.zeros(k_hidden)])
            self.H = H2
            self.genome["hidden"] = H2
        if k_wm:
            self.M = self.M + k_wm
            self.genome["wm_hidden"] = self.M
        return {"hidden": self.H, "wm_hidden": self.M}

    def weight_arrays(self) -> Dict[str, np.ndarray]:
        out = {
            "W_in": self.W_in, "b_h": self.b_h, "W_rec": self.W_rec, "W_a": self.W_a,
            "W_pred": self.W_pred, "b_pred": self.b_pred,
        }
        for name, _n in HEADS:
            out["W_" + name] = self.W_head[name]
            out["b_" + name] = self.b_head[name]
        return out

    def load_weight_arrays(self, arrays: Dict[str, np.ndarray], report=None) -> None:
        mapping = {
            "W_in": "W_in", "b_h": "b_h", "W_rec": "W_rec", "W_a": "W_a",
            "W_pred": "W_pred", "b_pred": "b_pred",
        }
        for name, _n in HEADS:
            mapping["W_" + name] = ("W_head", name)
            mapping["b_" + name] = ("b_head", name)
        for key, src in arrays.items():
            if key not in mapping:
                if report is not None:
                    report.unused.append(key)
                continue
            dest = mapping[key]
            if isinstance(dest, tuple):
                bucket, name = dest
                cur = getattr(self, bucket)[name]
                target_set = getattr(self, bucket)
                if src.shape == cur.shape:
                    target_set[name] = src.astype(float).copy()
                    if report is not None:
                        report.exact.append(key)
                elif src.ndim == cur.ndim:
                    merged = cur.copy()
                    sl = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, cur.shape))
                    merged[sl] = src[sl]
                    target_set[name] = merged
                    if report is not None:
                        report.partial.append(key)
                elif report is not None:
                    report.new.append(key)
            else:
                cur = getattr(self, dest)
                if src.shape == cur.shape:
                    setattr(self, dest, src.astype(float).copy())
                    if report is not None:
                        report.exact.append(key)
                elif src.ndim == cur.ndim:
                    merged = cur.copy()
                    sl = tuple(slice(0, min(a, b)) for a, b in zip(src.shape, cur.shape))
                    merged[sl] = src[sl]
                    setattr(self, dest, merged)
                    if report is not None:
                        report.partial.append(key)
                elif report is not None:
                    report.new.append(key)
        self.e_in = np.zeros_like(self.W_in)
        self.e_rec = np.zeros_like(self.W_rec)
        self.e_a = np.zeros_like(self.W_a)
        self.e_head = {name: np.zeros_like(w) for name, w in self.W_head.items()}
        self.v = np.zeros(self.H)
        self.refrac = np.zeros(self.H, dtype=np.int32)
        self.spikes = np.zeros(self.H)
        self.rates = np.zeros(self.H)
        self.rates_out = np.zeros(self.H)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": KIND, "genome": dict(self.genome), "obs_dim": self.obs_dim,
            "learning": self.learning, "updates": self.updates,
            "weights": {k: v.tolist() for k, v in self.weight_arrays().items()},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], seed: Optional[int] = None) -> "BioBrain":
        brain = cls(int(data["obs_dim"]), data.get("genome"), seed=seed,
                    learning=bool(data.get("learning", True)))
        weights = {k: np.array(v, dtype=float) for k, v in (data.get("weights") or {}).items()}
        brain.load_weight_arrays(weights)
        brain.updates = int(data.get("updates", 0))
        return brain

    def clone_weights(self, seed: Optional[int] = None) -> "BioBrain":
        other = BioBrain(self.obs_dim, self.genome, seed=seed, learning=self.learning)
        other.W_in = self.W_in.copy()
        other.b_h = self.b_h.copy()
        other.W_rec = self.W_rec.copy()
        other.W_a = self.W_a.copy()
        other.W_pred = self.W_pred.copy()
        other.b_pred = self.b_pred.copy()
        other.W_head = {k: v.copy() for k, v in self.W_head.items()}
        other.b_head = {k: v.copy() for k, v in self.b_head.items()}
        other.e_in = np.zeros_like(other.W_in)
        other.e_rec = np.zeros_like(other.W_rec)
        other.e_a = np.zeros_like(other.W_a)
        other.e_head = {k: np.zeros_like(v) for k, v in other.W_head.items()}
        other.v = np.zeros(self.H)
        other.refrac = np.zeros(self.H, dtype=np.int32)
        other.spikes = np.zeros(self.H)
        other.rates = np.zeros(self.H)
        other.rates_out = np.zeros(self.H)
        other.H, other.M = self.H, self.M
        other.genome = dict(self.genome)
        other.updates = self.updates
        other.mod = float(self.mod)
        other.rew_baseline = float(self.rew_baseline)
        other.surprise_baseline = float(self.surprise_baseline)
        return other
