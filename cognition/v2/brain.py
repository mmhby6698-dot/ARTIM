"""ARTIM v2 brain: recurrent core + world model + curiosity + actor-critic.

Everything here is a *generic* learner. It never looks at what an input
means (inputs are an anonymous float vector) and never picks an action by
rule: actions are sampled from learned softmax heads.

* core:        h_t = tanh(Wx x_t + Wh h_{t-1} + Wa a_{t-1} + bh)   (simple RNN)
* heads:       move (4), interact (3), symbol (9 = none + 8) — softmax policies
* critic:      V_t = wv . h_t + bv
* world model: pred_{t+1} = Wm2 tanh(Wm1 [h_t, onehot(a_t)] + bm1) + bm2
               (predicts the next observation vector = identity embedding)
* curiosity:   r_int = curiosity * min(cap, mse(pred, x_{t+1}))         ("error")
               or curiosity * max(0, slow_err - fast_err)             ("progress")
* learning:    n-step advantage actor-critic (bootstrapped at the end of each
               window), truncated BPTT over the window, Adam, global-norm clip.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

HEADS = (("move", 4), ("interact", 3), ("symbol", 9))
N_ACT = sum(n for _, n in HEADS)

GENOME_DEFAULTS: Dict[str, Any] = {
    "hidden": 32, "wm_hidden": 32, "lr": 0.002, "gamma": 0.95, "window": 8,
    "entropy": 0.01, "value_coef": 0.5, "wm_coef": 1.0, "curiosity": 0.05,
    "curiosity_cap": 1.0, "curiosity_mode": "error", "grad_clip": 1.0,
    "eye_rays": 7, "eye_fov": 1.6, "eye_range": 8,
}
GENOME_BOUNDS: Dict[str, Any] = {
    "hidden": (8, 128), "wm_hidden": (8, 128), "lr": (1e-4, 1e-2), "gamma": (0.8, 0.995),
    "window": (4, 16), "entropy": (1e-4, 0.05), "curiosity": (0.0, 0.5),
    "eye_rays": (3, 15), "eye_fov": (0.5, 3.0), "eye_range": (3, 16),
}


def mutate_genome(genome: Dict[str, Any], rng) -> Dict[str, Any]:
    """Bounded random change of design/hyper-parameters (no weights)."""
    g = dict(genome)
    for key in ("hidden", "wm_hidden"):
        if rng.random() < 0.3:
            lo, hi = GENOME_BOUNDS[key]
            g[key] = int(min(hi, max(lo, g[key] + rng.choice((-8, 8)))))
    for key in ("lr", "entropy", "curiosity"):
        if rng.random() < 0.3:
            lo, hi = GENOME_BOUNDS[key]
            g[key] = float(min(hi, max(lo, g[key] * math.exp(rng.gauss(0.0, 0.3)))))
    if rng.random() < 0.3:
        lo, hi = GENOME_BOUNDS["gamma"]
        g["gamma"] = float(min(hi, max(lo, g["gamma"] + rng.gauss(0.0, 0.01))))
    for key, step in (("window", 2), ("eye_rays", 1), ("eye_range", 1)):
        if rng.random() < 0.2:
            lo, hi = GENOME_BOUNDS[key]
            g[key] = int(min(hi, max(lo, g[key] + rng.choice((-step, step)))))
    if rng.random() < 0.2:
        lo, hi = GENOME_BOUNDS["eye_fov"]
        g["eye_fov"] = float(min(hi, max(lo, g["eye_fov"] + rng.gauss(0.0, 0.15))))
    return g


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class V2Brain:
    def __init__(self, obs_dim: int, genome: Optional[Dict[str, Any]] = None, seed: Optional[int] = None,
                 learning: bool = True) -> None:
        g = dict(GENOME_DEFAULTS)
        g.update(genome or {})
        self.genome = g
        self.obs_dim = int(obs_dim)
        self.learning = bool(learning)
        self.rng = np.random.RandomState(seed if seed is not None else None)
        H, D, M = int(g["hidden"]), self.obs_dim, int(g["wm_hidden"])
        self.H, self.M = H, M
        r = self.rng
        self.p: Dict[str, np.ndarray] = {
            "Wx": r.randn(H, D) / math.sqrt(D), "Wh": r.randn(H, H) * (0.9 / math.sqrt(H)),
            "Wa": r.randn(H, N_ACT) * 0.1, "bh": np.zeros(H),
            "wv": np.zeros(H), "bv": np.zeros(1),
            "Wm1": r.randn(M, H + N_ACT) / math.sqrt(H + N_ACT), "bm1": np.zeros(M),
            "Wm2": r.randn(D, M) * (0.1 / math.sqrt(M)), "bm2": np.zeros(D),
        }
        for name, n in HEADS:
            # neutral init: zero logits => uniform policy (no built-in preference)
            self.p["W_" + name] = np.zeros((n, H))
            self.p["b_" + name] = np.zeros(n)
        self.adam_m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.adam_v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.adam_t = 0
        self.updates = 0
        self.reset_state()
        # observation-only statistics
        self.err_fast = 0.0
        self.err_slow = 0.0
        self.base_err = 0.0
        self.last_curiosity = 0.0
        self.last_pred_err = 0.0
        self.curiosity_sum = 0.0
        self.curiosity_n = 0

    # ----------------------------------------------------------- state
    def reset_state(self) -> None:
        self.h = np.zeros(self.H)
        self.a_prev = np.zeros(N_ACT)
        self.buffer: List[Dict[str, Any]] = []
        self.win_h0 = self.h.copy()
        self._pred = None
        self._last_x = None

    # --------------------------------------------------------- forward
    def _core(self, x, h, a_prev):
        p = self.p
        return np.tanh(p["Wx"].dot(x) + p["Wh"].dot(h) + p["Wa"].dot(a_prev) + p["bh"])

    def _wm(self, h, a_vec):
        p = self.p
        u = np.concatenate((h, a_vec))
        q = np.tanh(p["Wm1"].dot(u) + p["bm1"])
        return p["Wm2"].dot(q) + p["bm2"], q, u

    @staticmethod
    def action_vector(actions) -> np.ndarray:
        v = np.zeros(N_ACT)
        off = 0
        for (name, n), a in zip(HEADS, actions):
            v[off + int(a)] = 1.0
            off += n
        return v

    def act(self, x) -> tuple:
        """Sample (move, interact, symbol) for observation ``x``; learn on the way."""
        x = np.asarray(x, dtype=float)
        if self.buffer and self.buffer[-1]["next_x"] is None:
            self._close_transition(x)
        h = self._core(x, self.h, self.a_prev)
        if self.learning and len(self.buffer) >= int(self.genome["window"]):
            last = self.buffer[-1]
            boot = 0.0 if last["done"] else float(self.p["wv"].dot(h) + self.p["bv"][0])
            self.update(self.buffer, self.win_h0, boot)
            self.buffer = []
            self.win_h0 = self.h.copy()
        elif not self.learning and len(self.buffer) >= int(self.genome["window"]):
            self.buffer = []
        actions = []
        for name, n in HEADS:
            probs = _softmax(self.p["W_" + name].dot(h) + self.p["b_" + name])
            c = np.cumsum(probs)
            actions.append(int(min(n - 1, np.searchsorted(c, self.rng.random_sample() * c[-1], side="right"))))
        a_vec = self.action_vector(actions)
        self._pred = self._wm(h, a_vec)[0]
        if not self.buffer:
            self.win_h0 = self.h.copy()
        self.buffer.append({"x": x, "a_prev": self.a_prev, "a": tuple(actions), "a_vec": a_vec,
                            "r": 0.0, "done": False, "next_x": None})
        self._last_x = x
        self.h = h
        self.a_prev = a_vec
        return tuple(actions)

    def _close_transition(self, next_x) -> None:
        tr = self.buffer[-1]
        tr["next_x"] = next_x
        if tr["done"] or self._pred is None:
            return
        err = float(np.mean((self._pred - next_x) ** 2))
        base = float(np.mean((tr["x"] - next_x) ** 2))
        self.last_pred_err = err
        self.err_fast += 0.05 * (err - self.err_fast)
        self.err_slow += 0.005 * (err - self.err_slow)
        self.base_err += 0.05 * (base - self.base_err)
        g = self.genome
        if g["curiosity_mode"] == "progress":
            cur = float(g["curiosity"]) * max(0.0, self.err_slow - self.err_fast)
        else:
            cur = float(g["curiosity"]) * min(float(g["curiosity_cap"]), err)
        self.last_curiosity = cur
        self.curiosity_sum += cur
        self.curiosity_n += 1
        if self.learning:
            tr["r"] += cur

    def observe(self, reward: float, done: bool) -> None:
        """External reward for the last action; ``done`` ends the episode (life)."""
        if not self.buffer:
            return
        tr = self.buffer[-1]
        tr["r"] += float(reward)
        tr["done"] = bool(done)
        if done:
            tr["next_x"] = tr["x"]  # unused (masked)
            if self.learning:
                self.update(self.buffer, self.win_h0, 0.0)
            self.reset_state()

    # -------------------------------------------------------- learning
    def returns(self, window, bootstrap: float) -> np.ndarray:
        gamma = float(self.genome["gamma"])
        G = float(bootstrap)
        out = np.zeros(len(window))
        for t in range(len(window) - 1, -1, -1):
            tr = window[t]
            G = tr["r"] + (0.0 if tr["done"] else gamma * G)
            out[t] = G
        return out

    def loss_and_grads(self, window, h0, returns, adv=None):
        """Loss of one window and its exact gradient (truncated BPTT)."""
        p, g = self.p, self.genome
        T = len(window)
        beta, cv, cm = float(g["entropy"]), float(g["value_coef"]), float(g["wm_coef"])
        D = float(self.obs_dim)
        hs, cache = [h0], []
        loss = 0.0
        vals = np.zeros(T)
        for t, tr in enumerate(window):
            h = self._core(tr["x"], hs[-1], tr["a_prev"])
            hs.append(h)
            vals[t] = p["wv"].dot(h) + p["bv"][0]
        if adv is None:
            adv = returns - vals
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dh_next = np.zeros(self.H)
        for t in range(T - 1, -1, -1):
            tr = window[t]
            h, h_prev = hs[t + 1], hs[t]
            dh = np.zeros(self.H)
            for (name, n), a in zip(HEADS, tr["a"]):
                logits = p["W_" + name].dot(h) + p["b_" + name]
                pr = _softmax(logits)
                logp = np.log(pr + 1e-12)
                ent = -float(np.sum(pr * logp))
                loss += (-adv[t] * logp[a] - beta * ent) / T
                dl = adv[t] * pr
                dl[a] -= adv[t]
                dl += beta * pr * (logp + ent)
                dl /= T
                grads["W_" + name] += np.outer(dl, h)
                grads["b_" + name] += dl
                dh += p["W_" + name].T.dot(dl)
            dv = cv * (vals[t] - returns[t]) / T
            loss += 0.5 * cv * (vals[t] - returns[t]) ** 2 / T
            grads["wv"] += dv * h
            grads["bv"] += dv
            dh += dv * p["wv"]
            if not tr["done"] and tr["next_x"] is not None:
                pred, q, u = self._wm(h, tr["a_vec"])
                e = pred - tr["next_x"]
                loss += 0.5 * cm * float(e.dot(e)) / D / T
                dpred = cm * e / D / T
                grads["Wm2"] += np.outer(dpred, q)
                grads["bm2"] += dpred
                dqz = p["Wm2"].T.dot(dpred) * (1.0 - q * q)
                grads["Wm1"] += np.outer(dqz, u)
                grads["bm1"] += dqz
                dh += p["Wm1"].T.dot(dqz)[: self.H]
            dz = (dh + dh_next) * (1.0 - h * h)
            grads["Wx"] += np.outer(dz, tr["x"])
            grads["Wh"] += np.outer(dz, h_prev)
            grads["Wa"] += np.outer(dz, tr["a_prev"])
            grads["bh"] += dz
            dh_next = p["Wh"].T.dot(dz)
        return loss, grads

    def update(self, window, h0, bootstrap: float) -> float:
        if not window:
            return 0.0
        rets = self.returns(window, bootstrap)
        loss, grads = self.loss_and_grads(window, h0, rets)
        norm = math.sqrt(sum(float(np.sum(gr * gr)) for gr in grads.values()))
        clip = float(self.genome["grad_clip"])
        scale = clip / norm if norm > clip else 1.0
        self.adam_t += 1
        lr = float(self.genome["lr"])
        b1, b2 = 0.9, 0.999
        c1 = 1.0 - b1 ** self.adam_t
        c2 = 1.0 - b2 ** self.adam_t
        for k, gr in grads.items():
            gr = gr * scale
            m = self.adam_m[k]
            v = self.adam_v[k]
            m *= b1
            m += (1 - b1) * gr
            v *= b2
            v += (1 - b2) * gr * gr
            self.p[k] -= lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)
        self.updates += 1
        return float(loss)

    # --------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {"genome": dict(self.genome), "obs_dim": self.obs_dim, "learning": self.learning,
                "params": {k: v.tolist() for k, v in self.p.items()}, "updates": self.updates}

    @classmethod
    def from_dict(cls, data: Dict[str, Any], seed: Optional[int] = None) -> "V2Brain":
        brain = cls(int(data["obs_dim"]), data.get("genome"), seed=seed, learning=bool(data.get("learning", True)))
        for k, v in (data.get("params") or {}).items():
            if k in brain.p and np.shape(v) == brain.p[k].shape:
                brain.p[k] = np.array(v, dtype=float)
        brain.updates = int(data.get("updates", 0))
        return brain

    def clone_weights(self, seed: Optional[int] = None) -> "V2Brain":
        """Exact copy of learned weights (no noise) with fresh recurrent state."""
        other = V2Brain(self.obs_dim, self.genome, seed=seed, learning=self.learning)
        other.p = {k: v.copy() for k, v in self.p.items()}
        other.adam_m = {k: v.copy() for k, v in self.adam_m.items()}
        other.adam_v = {k: v.copy() for k, v in self.adam_v.items()}
        other.adam_t = self.adam_t
        other.updates = self.updates
        return other
