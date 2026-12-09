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

Optional imagination (feature/v2-imagination):
After real updates the brain can generate short imaginary rollouts from the
current hidden state using its own policy and world model, then train on
those synthetic windows. This multiplies effective experience without any
hand-coded behavior.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

# v2.0.0-alpha.2: the symbol choice is factored into "emit or not" (2) and "which" (8),
# so maximum entropy means 50 % emitting instead of 8/9 (no built-in push to emit).
HEADS = (("move", 4), ("interact", 3), ("emit", 2), ("symbol", 8))
EMIT_HEAD = 2
N_ACT = sum(n for _, n in HEADS)

GENOME_DEFAULTS: Dict[str, Any] = {
    "hidden": 32, "wm_hidden": 32, "lr": 0.002, "gamma": 0.95, "window": 24,
    "td_lambda": 0.9,               # v2.0.0-alpha.3: TD(lambda) returns inside each window
    # v2.0.0-alpha.2 retention (generic plasticity rules, all configurable)
    "symbol_none_bias": 1.0,        # init only: P(emit) ~0.27 at birth, learnable either way
    "consolidation_rate": 0.0002,   # slow anchor: running mean, then EMA (per update)
    "consolidation_pull": 0.0,      # opt-in pull toward the slow anchor (0.02 hurt the agent, see docs)
    "replay_size": 64, "replay_k": 1, "replay_weight": 0.5,  # critic + world-model replay
    "lr_decay_updates": 50000, "lr_min_frac": 0.25,          # lr schedule
    "entropy_floor": 0.3, "entropy_boost": 5.0,              # keeps policies from collapsing
    "entropy": 0.01, "value_coef": 0.5, "wm_coef": 1.0, "curiosity": 0.05,
    "curiosity_cap": 1.0, "curiosity_mode": "error", "grad_clip": 1.0,
    "eye_rays": 7, "eye_fov": 1.6, "eye_range": 8,
    # imagination (model-based rollouts) — 0 disables
    "imagination_k": 0, "imagination_horizon": 8, "imagination_every": 4,
    "imagination_weight": 0.4,
}
GENOME_BOUNDS: Dict[str, Any] = {
    "hidden": (8, 128), "wm_hidden": (8, 128), "lr": (1e-4, 1e-2), "gamma": (0.8, 0.995),
    "window": (4, 32), "entropy": (1e-4, 0.05), "curiosity": (0.0, 0.5),
    "eye_rays": (3, 15), "eye_fov": (0.5, 3.0), "eye_range": (3, 16),
    "imagination_k": (0, 8), "imagination_horizon": (2, 16),
    "imagination_every": (1, 32), "imagination_weight": (0.0, 1.0),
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
    # imagination knobs (rare mutation)
    for key in ("imagination_k", "imagination_horizon", "imagination_every"):
        if rng.random() < 0.15 and key in GENOME_BOUNDS:
            lo, hi = GENOME_BOUNDS[key]
            g[key] = int(min(hi, max(lo, g.get(key, 0) + rng.choice((-1, 1)))))
    if rng.random() < 0.15:
        lo, hi = GENOME_BOUNDS["imagination_weight"]
        g["imagination_weight"] = float(min(hi, max(lo, g.get("imagination_weight", 0.4) + rng.gauss(0.0, 0.1))))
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
        # v2.0.0-alpha.2: "no symbol" starts more likely (an initial bias, not a rule)
        self.p["b_emit"][0] = float(g.get("symbol_none_bias", 0.0) or 0.0)
        self.slow = {k: v.copy() for k, v in self.p.items()} if float(g.get("consolidation_rate", 0) or 0) > 0 else None
        self.replay: List[Any] = []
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
        self._imag_counter = 0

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
        for k, ((name, n), a) in enumerate(zip(HEADS, actions)):
            if not (name == "symbol" and int(actions[EMIT_HEAD]) == 0):
                v[off + int(a)] = 1.0
            off += n
        return v

    @staticmethod
    def world_action(actions) -> tuple:
        """Encode (move, interact, emit, which) as the world's (move, interact, symbol 0..8)."""
        move, interact, emit, which = (int(a) for a in actions)
        return move, interact, (1 + which) if emit else 0

    def _sample_actions(self, h) -> tuple:
        """Sample one action tuple from the current policy given hidden state."""
        actions = []
        for name, n in HEADS:
            probs = _softmax(self.p["W_" + name].dot(h) + self.p["b_" + name])
            c = np.cumsum(probs)
            actions.append(int(min(n - 1, np.searchsorted(c, self.rng.random_sample() * c[-1], side="right"))))
        return tuple(actions)

    def imagine_rollout(self, start_h, start_x, horizon: int) -> List[Dict[str, Any]]:
        """Generate one short imaginary trajectory from a starting hidden state.

        Uses the current policy for actions and the world model for next observations.
        Intrinsic reward is the model's own prediction residual (curiosity-style).
        """
        window = []
        h = start_h.copy()
        a_prev = np.zeros(N_ACT)
        x = np.asarray(start_x, dtype=float)
        for _ in range(horizon):
            actions = self._sample_actions(h)
            a_vec = self.action_vector(actions)
            pred, _, _ = self._wm(h, a_vec)
            # residual as intrinsic signal (model is predicting itself, so we add a little noise)
            residual = float(np.mean((pred - x) ** 2)) + 0.01 * float(self.rng.randn())
            g = self.genome
            cur = float(g["curiosity"]) * min(float(g["curiosity_cap"]), max(0.0, residual))
            window.append({
                "x": x.copy(),
                "a_prev": a_prev.copy(),
                "a": actions,
                "a_vec": a_vec.copy(),
                "r": cur,
                "done": False,
                "next_x": pred.copy(),
            })
            # advance imagined state
            h = self._core(pred, h, a_vec)
            a_prev = a_vec
            x = pred
        return window

    def act(self, x) -> tuple:
        """Sample (move, interact, symbol 0..8) for observation ``x``; learn on the way."""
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
        actions = self._sample_actions(h)
        a_vec = self.action_vector(actions)
        self._pred = self._wm(h, a_vec)[0]
        if not self.buffer:
            self.win_h0 = self.h.copy()
        self.buffer.append({"x": x, "a_prev": self.a_prev, "a": actions, "a_vec": a_vec,
                            "r": 0.0, "done": False, "next_x": None})
        self._last_x = x
        self.h = h
        self.a_prev = a_vec
        return self.world_action(actions)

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
    def values(self, window, h0) -> np.ndarray:
        h = h0
        out = np.zeros(len(window))
        for t, tr in enumerate(window):
            h = self._core(tr["x"], h, tr["a_prev"])
            out[t] = self.p["wv"].dot(h) + self.p["bv"][0]
        return out

    def lambda_returns(self, window, vals, bootstrap: float) -> np.ndarray:
        """G_t = r_t + gamma * ((1 - lambda) V_{t+1} + lambda G_{t+1}); lambda = 1 gives n-step."""
        gamma = float(self.genome["gamma"])
        lam = float(self.genome.get("td_lambda", 1.0))
        G = float(bootstrap)
        v_next = float(bootstrap)
        out = np.zeros(len(window))
        for t in range(len(window) - 1, -1, -1):
            tr = window[t]
            if tr["done"]:
                G = tr["r"]
            else:
                G = tr["r"] + gamma * ((1.0 - lam) * v_next + lam * G)
            out[t] = G
            v_next = float(vals[t])
        return out

    def returns(self, window, bootstrap: float) -> np.ndarray:
        gamma = float(self.genome["gamma"])
        G = float(bootstrap)
        out = np.zeros(len(window))
        for t in range(len(window) - 1, -1, -1):
            tr = window[t]
            G = tr["r"] + (0.0 if tr["done"] else gamma * G)
            out[t] = G
        return out

    def loss_and_grads(self, window, h0, returns, adv=None, policy_coef: float = 1.0):
        """Loss of one window and its exact gradient (truncated BPTT).

        ``policy_coef`` 0 trains only critic + world model (used for replay).
        """
        p, g = self.p, self.genome
        T = len(window)
        beta, cv, cm = float(g["entropy"]), float(g["value_coef"]), float(g["wm_coef"])
        D = float(self.obs_dim)
        hs = [h0]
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
                if name == "symbol" and tr["a"][EMIT_HEAD] == 0:
                    continue  # no symbol was sent: the "which" head took no action
                logits = p["W_" + name].dot(h) + p["b_" + name]
                pr = _softmax(logits)
                logp = np.log(pr + 1e-12)
                ent = -float(np.sum(pr * logp))
                if not policy_coef:
                    continue
                bh = beta * (float(g["entropy_boost"]) if ent < float(g["entropy_floor"]) * math.log(n) else 1.0)
                loss += policy_coef * (-adv[t] * logp[a] - bh * ent) / T
                dl = adv[t] * pr
                dl[a] -= adv[t]
                dl += bh * pr * (logp + ent)
                dl *= policy_coef / T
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

    def current_lr(self) -> float:
        g = self.genome
        decay = float(g.get("lr_decay_updates", 0) or 0)
        frac = 1.0 if decay <= 0 else max(float(g.get("lr_min_frac", 0.0)), 1.0 / (1.0 + self.updates / decay))
        return float(g["lr"]) * frac

    def _apply_grads(self, grads, scale_extra: float = 1.0) -> None:
        """Adam step on the given gradients (used by both real and imaginary updates)."""
        norm = math.sqrt(sum(float(np.sum(gr * gr)) for gr in grads.values()))
        clip = float(self.genome["grad_clip"])
        scale = clip / norm if norm > clip else 1.0
        scale *= scale_extra
        self.adam_t += 1
        lr = self.current_lr()
        b1, b2 = 0.9, 0.999
        c1 = 1.0 - b1 ** self.adam_t
        c2 = 1.0 - b2 ** self.adam_t
        for key, gr in grads.items():
            gr = gr * scale
            m = self.adam_m[key]
            v = self.adam_v[key]
            m *= b1
            m += (1 - b1) * gr
            v *= b2
            v += (1 - b2) * gr * gr
            self.p[key] -= lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)
        self.updates += 1
        self.consolidate()

    def update(self, window, h0, bootstrap: float) -> float:
        if not window:
            return 0.0
        g = self.genome
        rets = self.lambda_returns(window, self.values(window, h0), bootstrap)
        loss, grads = self.loss_and_grads(window, h0, rets)
        # replay of recent sequences: critic + world model only (on-policy actor stays honest)
        k = int(g.get("replay_k", 0) or 0)
        if k > 0 and self.replay:
            wgt = float(g.get("replay_weight", 0.5))
            for _ in range(k):
                old_win, old_h0, old_boot = self.replay[self.rng.randint(len(self.replay))]
                _l, rg = self.loss_and_grads(old_win, old_h0, self.returns(old_win, old_boot), policy_coef=0.0)
                for key, gr in rg.items():
                    grads[key] += wgt * gr
        size = int(g.get("replay_size", 0) or 0)
        if size > 0:
            self.replay.append((list(window), np.array(h0), float(bootstrap)))
            if len(self.replay) > size:
                del self.replay[0]
        self._apply_grads(grads)

        # optional imagination: generate and train on synthetic rollouts
        imag_k = int(g.get("imagination_k", 0) or 0)
        if imag_k > 0 and self.learning:
            self._imag_counter += 1
            every = max(1, int(g.get("imagination_every", 4) or 4))
            if self._imag_counter % every == 0:
                horizon = max(2, int(g.get("imagination_horizon", 8) or 8))
                wgt = float(g.get("imagination_weight", 0.4) or 0.0)
                for _ in range(imag_k):
                    # start from a recent real observation if available, else zeros
                    start_x = window[-1]["x"] if window else np.zeros(self.obs_dim)
                    imag_win = self.imagine_rollout(self.h, start_x, horizon)
                    if not imag_win:
                        continue
                    imag_h0 = self.h.copy()
                    imag_rets = self.lambda_returns(imag_win, self.values(imag_win, imag_h0), 0.0)
                    _il, imag_grads = self.loss_and_grads(imag_win, imag_h0, imag_rets, policy_coef=1.0)
                    self._apply_grads(imag_grads, scale_extra=wgt)
        return float(loss)

    def consolidate(self) -> None:
        """Slow anchor = EMA of the weights; fast weights relax toward it."""
        if self.slow is None:
            return
        # running mean of the weights at first, then an EMA (time constant 1/rate updates);
        # this keeps the anchor from lagging behind at the random initial weights
        a = max(float(self.genome.get("consolidation_rate", 0.0)), 1.0 / (self.updates + 1.0))
        b = float(self.genome.get("consolidation_pull", 0.0))
        for key, w in self.p.items():
            s_ = self.slow[key]
            s_ += a * (w - s_)
            if b:
                w += b * (s_ - w)

    # --------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {"genome": dict(self.genome), "obs_dim": self.obs_dim, "learning": self.learning,
                "params": {k: v.tolist() for k, v in self.p.items()}, "updates": self.updates,
                "slow": {k: v.tolist() for k, v in self.slow.items()} if self.slow is not None else None}

    @classmethod
    def from_dict(cls, data: Dict[str, Any], seed: Optional[int] = None) -> "V2Brain":
        brain = cls(int(data["obs_dim"]), data.get("genome"), seed=seed, learning=bool(data.get("learning", True)))
        for k, v in (data.get("params") or {}).items():
            if k in brain.p and np.shape(v) == brain.p[k].shape:
                brain.p[k] = np.array(v, dtype=float)
        brain.updates = int(data.get("updates", 0))
        if data.get("slow") and brain.slow is not None:
            for k, v in data["slow"].items():
                if k in brain.slow and np.shape(v) == brain.slow[k].shape:
                    brain.slow[k] = np.array(v, dtype=float)
        return brain

    def clone_weights(self, seed: Optional[int] = None) -> "V2Brain":
        """Exact copy of learned weights (no noise) with fresh recurrent state."""
        other = V2Brain(self.obs_dim, self.genome, seed=seed, learning=self.learning)
        other.p = {k: v.copy() for k, v in self.p.items()}
        other.adam_m = {k: v.copy() for k, v in self.adam_m.items()}
        other.adam_v = {k: v.copy() for k, v in self.adam_v.items()}
        other.adam_t = self.adam_t
        other.updates = self.updates
        other.slow = {k: v.copy() for k, v in self.slow.items()} if self.slow is not None else None
        other.replay = list(self.replay)
        return other
