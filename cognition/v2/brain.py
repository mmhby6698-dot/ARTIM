"""ARTIM v2 brain: recurrent core + world model + curiosity + actor-critic.

Everything here is a *generic* learner. It never looks at what an input
means (inputs are an anonymous float vector) and never picks an action by
rule: actions are sampled from learned softmax heads.

* core:        h_t = tanh(Wx x_t + Wh h_{t-1} + Wa a_{t-1} + bh)   (simple RNN)
* heads:       move (4), interact (3), symbol (9 = none + 8) — softmax policies
* critic:      V_t = wv . h_t + bv
* world model: pred_{t+1} = Wm2 tanh(Wm1 [h_t, onehot(a_t)] + bm1) + bm2
               (predicts the next observation vector = identity embedding)
* reward head: r_hat_t = wr . q_t + br  (q_t = world-model hidden layer), trained on
               the real (external) reward only                        (alpha.8)
* curiosity:   r_int = curiosity * min(cap, mse(pred, x_{t+1}))         ("error")
               or curiosity * max(0, slow_err - fast_err)             ("progress")
* learning:    n-step advantage actor-critic (bootstrapped at the end of each
               window), truncated BPTT over the window, Adam, global-norm clip.

Optional extensions (alpha.8, both generic learning rules, no behaviour is written):
* imagination: after a real update, short rollouts are imagined from the real
  post-observation state with the real previous action: actions come from the
  current policy, the next observation from the world model, the reward from the
  reward head, and a critic bootstrap closes each rollout. Only the actor and the
  critic learn from them (the world model never learns from its own predictions).
* episodic memory: windows that contain a surprising event (per step: prediction
  error + |real reward|) are kept; the most similar ones are replayed for the
  critic, the world model and the reward head only (never the policy).
* extra updates (replays of memory, imagination) scale the Adam *step* by their
  weight and do not advance the lr-decay / consolidation counters.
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
    # alpha.8 (all generic, all configurable)
    "reward_coef": 1.0,               # weight of the reward-head loss (real reward only)
    "imagination_k": 0,               # imagined rollouts per imagination round (0 = off)
    "imagination_horizon": 8, "imagination_every": 4, "imagination_weight": 0.3,
    "episodic_size": 0,               # remembered events (0 = off)
    "episodic_k": 1, "episodic_weight": 0.3, "episodic_surprise": 0.05,
}
GENOME_BOUNDS: Dict[str, Any] = {
    "hidden": (8, 128), "wm_hidden": (8, 128), "lr": (1e-4, 1e-2), "gamma": (0.8, 0.995),
    "window": (4, 32), "entropy": (1e-4, 0.05), "curiosity": (0.0, 0.5),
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
            # alpha.8 reward head on the world model's hidden layer; zero = predicts 0 at first
            "wr": np.zeros(M), "br": np.zeros(1),
        }
        for name, n in HEADS:
            # neutral init: zero logits => uniform policy (no built-in preference)
            self.p["W_" + name] = np.zeros((n, H))
            self.p["b_" + name] = np.zeros(n)
        # v2.0.0-alpha.2: "no symbol" starts more likely (an initial bias, not a rule)
        self.p["b_emit"][0] = float(g.get("symbol_none_bias", 0.0) or 0.0)
        self.slow = {k: v.copy() for k, v in self.p.items()} if float(g.get("consolidation_rate", 0) or 0) > 0 else None
        self.replay: List[Any] = []
        # alpha.8 episodic memory: dicts {win, h0, boot, key, surprise}
        self.episodic: List[Dict[str, Any]] = []
        self._imag_counter = 0
        self.imagined_rollouts = 0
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
            self._maybe_imagine(x, self.h, self.a_prev)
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
        # r = everything the learner is rewarded with (external + curiosity);
        # r_ext = the real external reward alone (target of the reward head);
        # err = this step's prediction error (per-event surprise for the episodic memory)
        self.buffer.append({"x": x, "a_prev": self.a_prev, "a": tuple(actions), "a_vec": a_vec,
                            "r": 0.0, "r_ext": 0.0, "err": 0.0, "done": False, "next_x": None})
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
        tr["err"] = err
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
        tr["r_ext"] = tr.get("r_ext", 0.0) + float(reward)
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

        ``policy_coef`` 0 trains only critic + world model (used for replay)."""
        p, g = self.p, self.genome
        T = len(window)
        beta, cv, cm = float(g["entropy"]), float(g["value_coef"]), float(g["wm_coef"])
        cr = float(g.get("reward_coef", 0.0) or 0.0)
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
            # world model: only real transitions with a real next observation (imagined
            # transitions have next_x None, so the model never learns from its own predictions)
            has_next = not tr["done"] and tr["next_x"] is not None
            # reward head: only real transitions (they carry r_ext; imagined ones do not)
            has_r = cr > 0 and "r_ext" in tr
            if has_next or has_r:
                pred, q, u = self._wm(h, tr["a_vec"])
                dq = np.zeros_like(q)
                if has_next:
                    e = pred - tr["next_x"]
                    loss += 0.5 * cm * float(e.dot(e)) / D / T
                    dpred = cm * e / D / T
                    grads["Wm2"] += np.outer(dpred, q)
                    grads["bm2"] += dpred
                    dq += p["Wm2"].T.dot(dpred)
                if has_r:
                    er = float(p["wr"].dot(q) + p["br"][0]) - float(tr["r_ext"])
                    loss += 0.5 * cr * er * er / T
                    dr = cr * er / T
                    grads["wr"] += dr * q
                    grads["br"] += dr
                    dq += dr * p["wr"]
                dqz = dq * (1.0 - q * q)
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
        self.apply_grads(grads)
        self._episodic_round(window, h0, bootstrap)
        return float(loss)

    def apply_grads(self, grads, step_scale: float = 1.0, main: bool = True) -> None:
        """One Adam step (global-norm clipped).

        ``step_scale`` multiplies the *step* (the learning rate of this update), so
        a weight of 0.3 really means 30 % of a normal step (Adam would cancel a
        scaled gradient). Extra updates (``main`` False: episodic replay,
        imagination) do not advance ``adam_t``, ``updates`` (lr decay) or the
        consolidation anchor; the moments are shared."""
        if step_scale <= 0:
            return
        norm = math.sqrt(sum(float(np.sum(gr * gr)) for gr in grads.values()))
        clip = float(self.genome["grad_clip"])
        scale = clip / norm if norm > clip else 1.0
        if main:
            self.adam_t += 1
        t = max(1, self.adam_t)
        lr = self.current_lr() * float(step_scale)
        b1, b2 = 0.9, 0.999
        c1 = 1.0 - b1 ** t
        c2 = 1.0 - b2 ** t
        for key, gr in grads.items():
            gr = gr * scale
            m = self.adam_m[key]
            v = self.adam_v[key]
            m *= b1
            m += (1 - b1) * gr
            v *= b2
            v += (1 - b2) * gr * gr
            self.p[key] -= lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)
        if main:
            self.updates += 1
            self.consolidate()

    # ------------------------------------------------- episodic memory (alpha.8)
    @staticmethod
    def step_surprise(tr) -> float:
        """Per-event surprise: this step's prediction error + |real reward| at this step."""
        return float(tr.get("err", 0.0) or 0.0) + abs(float(tr.get("r_ext", 0.0) or 0.0))

    def recall(self, query, k: int) -> List[Dict[str, Any]]:
        """The ``k`` remembered events whose observation is most similar (cosine) to ``query``."""
        if not self.episodic or k <= 0:
            return []
        q = np.asarray(query, dtype=float)
        qn = float(np.linalg.norm(q)) + 1e-8
        sims = [float(np.dot(q, e["key"])) / (qn * (float(np.linalg.norm(e["key"])) + 1e-8)) for e in self.episodic]
        order = np.argsort(-np.asarray(sims), kind="stable")[:k]
        return [self.episodic[i] for i in order]

    def _episodic_round(self, window, h0, bootstrap: float) -> None:
        g = self.genome
        size = int(g.get("episodic_size", 0) or 0)
        if size <= 0 or not window:
            return
        # 1) replay the most similar remembered events: critic + world model + reward head only
        wgt = float(g.get("episodic_weight", 0.3) or 0.0)
        for e in self.recall(window[-1]["x"], int(g.get("episodic_k", 1) or 0)):
            _l, eg = self.loss_and_grads(e["win"], e["h0"], self.returns(e["win"], e["boot"]), policy_coef=0.0)
            self.apply_grads(eg, step_scale=wgt, main=False)
        # 2) remember this window if one of its steps was surprising (per event, not the window's total)
        surprises = [self.step_surprise(tr) for tr in window]
        t_star = int(np.argmax(surprises))
        s_star = surprises[t_star]
        if s_star < float(g.get("episodic_surprise", 0.05)):
            return
        for e in self.episodic:  # old memories fade slowly, so the store keeps refreshing
            e["surprise"] *= 0.999
        self.episodic.append({"win": [dict(tr) for tr in window], "h0": np.array(h0, dtype=float),
                              "boot": float(bootstrap), "key": np.array(window[t_star]["x"], dtype=float),
                              "surprise": float(s_star)})
        while len(self.episodic) > size:
            weakest = min(range(len(self.episodic)), key=lambda i: self.episodic[i]["surprise"])
            del self.episodic[weakest]

    # ---------------------------------------------------- imagination (alpha.8)
    def predict_reward(self, h, a_vec) -> float:
        _pred, q, _u = self._wm(h, a_vec)
        return float(self.p["wr"].dot(q) + self.p["br"][0])

    def imagine_rollout(self, x0, h_prev, a_prev, horizon: int):
        """One imagined trajectory that starts exactly where the real one is.

        The first step re-computes the real post-observation state
        ``core(x0, h_prev, a_prev)`` (real observation, real previous action), so
        the imagined window can be trained with the same BPTT from ``h_prev``.
        Returns (window, bootstrap value at the end)."""
        window: List[Dict[str, Any]] = []
        x = np.asarray(x0, dtype=float)
        h = np.asarray(h_prev, dtype=float)
        ap = np.asarray(a_prev, dtype=float)
        for _ in range(int(horizon)):
            hn = self._core(x, h, ap)
            actions = []
            for name, n in HEADS:
                probs = _softmax(self.p["W_" + name].dot(hn) + self.p["b_" + name])
                c = np.cumsum(probs)
                actions.append(int(min(n - 1, np.searchsorted(c, self.rng.random_sample() * c[-1], side="right"))))
            a_vec = self.action_vector(actions)
            pred, q, _u = self._wm(hn, a_vec)
            r_hat = float(np.clip(self.p["wr"].dot(q) + self.p["br"][0], -2.0, 2.0))
            # no "r_ext" and next_x None: neither the world model nor the reward head learns from this
            window.append({"x": x, "a_prev": ap, "a": tuple(actions), "a_vec": a_vec, "r": r_hat,
                           "done": False, "next_x": None, "imagined": True})
            x, h, ap = np.clip(pred, -5.0, 5.0), hn, a_vec
        h_end = self._core(x, h, ap)
        boot = float(self.p["wv"].dot(h_end) + self.p["bv"][0])
        return window, boot

    def _maybe_imagine(self, x, h_prev, a_prev) -> None:
        g = self.genome
        k = int(g.get("imagination_k", 0) or 0)
        if k <= 0 or not self.learning:
            return
        self._imag_counter += 1
        if self._imag_counter % max(1, int(g.get("imagination_every", 4) or 1)):
            return
        self._imag_start = (np.array(x, dtype=float), np.array(h_prev, dtype=float), np.array(a_prev, dtype=float))
        wgt = float(g.get("imagination_weight", 0.3) or 0.0)
        for _ in range(k):
            win, boot = self.imagine_rollout(x, h_prev, a_prev, max(1, int(g.get("imagination_horizon", 8))))
            rets = self.lambda_returns(win, self.values(win, h_prev), boot)
            _l, ig = self.loss_and_grads(win, h_prev, rets)  # actor + critic (no wm / reward targets)
            self.apply_grads(ig, step_scale=wgt, main=False)
            self.imagined_rollouts += 1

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

    # ----------------------------------------------------------- growth
    def _param_shape(self, name: str, H: int, M: int):
        D, A = self.obs_dim, N_ACT
        shapes = {"Wx": (H, D), "Wh": (H, H), "Wa": (H, A), "bh": (H,), "wv": (H,), "bv": (1,),
                  "Wm1": (M, H + A), "bm1": (M,), "Wm2": (D, M), "bm2": (D,), "wr": (M,), "br": (1,)}
        for hn, n in HEADS:
            shapes["W_" + hn] = (n, H)
            shapes["b_" + hn] = (n,)
        return shapes[name]

    def _embed(self, name: str, old: np.ndarray, H2: int, M2: int) -> np.ndarray:
        """Put ``old`` (sized for the current H, M) into a zero array sized for (H2, M2).

        Every axis keeps its old entries at the same index, except the input of
        ``Wm1`` = [h, action]: the new hidden columns are inserted *between* the
        old hidden part and the action part."""
        new = np.zeros(self._param_shape(name, H2, M2))
        if name == "Wm1":
            H, M = self.H, self.M
            new[:M, :H] = old[:, :H]
            new[:M, H2:] = old[:, H:]
        else:
            new[tuple(slice(0, n) for n in old.shape)] = old
        return new

    def grow(self, k_hidden: int = 8, k_wm: int = 0, init_scale: float = 0.1,
             seed: Optional[int] = None) -> Dict[str, int]:
        """Function-preserving growth: add ``k_hidden`` recurrent and ``k_wm`` world-model units.

        New units start *silent*: everything they send out (to the old recurrent
        units, the policy heads, the critic and the world model) is exactly zero,
        so every output stays numerically the same for the same inputs and state.
        Only their incoming weights are small random numbers, so they carry a
        signal that gradient descent can start to use. No behaviour is added.
        Adam moments, the slow (consolidation) copy, the recurrent state and the
        replay memory are resized consistently."""
        k_hidden, k_wm = max(0, int(k_hidden)), max(0, int(k_wm))
        if not (k_hidden or k_wm):
            return {"hidden": self.H, "wm_hidden": self.M}
        H, M, D, A = self.H, self.M, self.obs_dim, N_ACT
        H2, M2 = H + k_hidden, M + k_wm
        # own generator: the action-sampling stream (self.rng) is not consumed
        rs = np.random.RandomState(seed if seed is not None else (self.updates * 7919 + H * 131 + M * 17 + 1) % (2 ** 31))
        sc = float(init_scale)
        newp = {k: self._embed(k, v, H2, M2) for k, v in self.p.items()}
        if k_hidden:  # incoming weights of the new recurrent units (rows H..H2)
            newp["Wx"][H:, :] = rs.randn(k_hidden, D) * (sc / math.sqrt(D))
            newp["Wh"][H:, :] = rs.randn(k_hidden, H2) * (sc * 0.9 / math.sqrt(H2))
            newp["Wa"][H:, :] = rs.randn(k_hidden, A) * (sc * 0.1)
        if k_wm:      # incoming weights of the new world-model units (rows M..M2)
            newp["Wm1"][M:, :] = rs.randn(k_wm, H2 + A) * (sc / math.sqrt(H2 + A))
        # mask of brand-new entries (1 = new) for the optimiser / slow copy
        fresh = {k: self._embed(k, np.ones_like(v), H2, M2) == 0 for k, v in self.p.items()}
        new_m = {k: self._embed(k, v, H2, M2) for k, v in self.adam_m.items()}
        new_v = {}
        for k, v in self.adam_v.items():
            nv = self._embed(k, v, H2, M2)
            if v.size:  # new entries get the layer's typical second moment, so their first steps are not oversized
                nv[fresh[k]] = float(np.mean(v))
            new_v[k] = nv
        if self.slow is not None:
            new_slow = {}
            for k, v in self.slow.items():
                ns = self._embed(k, v, H2, M2)
                ns[fresh[k]] = newp[k][fresh[k]]  # the anchor starts at the new weights (no pull)
                new_slow[k] = ns
            self.slow = new_slow
        self.p, self.adam_m, self.adam_v = newp, new_m, new_v
        self.H, self.M = H2, M2
        self.genome["hidden"], self.genome["wm_hidden"] = H2, M2
        pad = np.zeros(k_hidden)
        self.h = np.concatenate((self.h, pad))
        self.win_h0 = np.concatenate((self.win_h0, pad))
        self.replay = [(win, np.concatenate((np.asarray(h0, dtype=float), pad)), boot) for win, h0, boot in self.replay]
        for e in self.episodic:  # remembered start states grow with the core (new units start at 0)
            e["h0"] = np.concatenate((np.asarray(e["h0"], dtype=float), pad))
        return {"hidden": H2, "wm_hidden": M2}

    def outputs(self, x, h=None, a_prev=None) -> Dict[str, Any]:
        """Pure forward pass (no sampling, no learning): new state, head probabilities, value."""
        h = self.h if h is None else h
        a_prev = self.a_prev if a_prev is None else a_prev
        h2 = self._core(np.asarray(x, dtype=float), h, a_prev)
        out: Dict[str, Any] = {"h": h2, "value": float(self.p["wv"].dot(h2) + self.p["bv"][0])}
        for name, _n in HEADS:
            out[name] = _softmax(self.p["W_" + name].dot(h2) + self.p["b_" + name])
        return out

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
        other.episodic = list(self.episodic)
        other._imag_counter = self._imag_counter
        other.imagined_rollouts = self.imagined_rollouts
        return other
