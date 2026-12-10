"""ARTIM v2 curriculum world (pure Python, fast, torus).

World *physics* only. Organisms get anonymous float vectors; the world never
decides anything for them. Levels add physics, they never add rewards.

  L0 food + human presence point     L1 + toxic food, day/night
  L2 + predator                       L3 + storms
  L4 + seeds / planting

alpha.13: stones and wood are removed from the v2 world (and with them the
shelter mechanic). The cell ids STONE=3 / WOOD=4 and the four "blocked
neighbour" observation slots are kept so old brains keep the same input layout
(those slots now always read 0). Old saves that contain stones/wood are cleaned
on load.

alpha.12: three organisms, local hearing of symbols, and physics that make
being near others (and hearing them) useful — shared food, group safety from
predators, extra pleasure when eating together. No hand-coded behaviour.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

EMPTY, FOOD, TOXIC, STONE, WOOD, SEED, PLANT, SHARED = range(8)
# alpha.13: no blocking objects exist any more. The ids stay reserved so cell
# numbering and the observation layout of existing brains do not change.
BLOCKING: Tuple[int, ...] = ()
# RGB-like colours seen by the eye (just numbers; no labels reach the brain)
COLORS = {
    FOOD: (0.1, 0.9, 0.2), TOXIC: (0.6, 0.2, 0.7), STONE: (0.5, 0.5, 0.5), WOOD: (0.6, 0.4, 0.1),
    SEED: (0.8, 0.8, 0.2), PLANT: (0.2, 0.5, 0.1), SHARED: (0.15, 0.75, 0.95),
    "predator": (0.9, 0.1, 0.1), "human": (0.9, 0.3, 0.9),
}
# Distinct raw colours for other organisms in the eye (anonymous RGB)
ORG_COLORS = (
    (0.2, 0.45, 0.95),
    (0.95, 0.55, 0.15),
    (0.75, 0.25, 0.85),
)
DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))  # facing 0..3
N_SYMBOLS = 8
HEARING_DIM = N_SYMBOLS + 2  # per-symbol intensity + dx, dy of loudest
MAX_LEVEL = 4

V2_WORLD_DEFAULTS: Dict[str, Any] = {
    "v2_size": 72, "v2_food_density": 0.025, "v2_food_energy": 20.0, "v2_toxic_fraction": 0.15,
    "v2_toxic_damage": 8.0, "v2_base_drain": 0.3, "v2_move_cost": 0.1, "v2_turn_cost": 0.02,
    "v2_emit_cost": 0.5, "v2_start_energy": 100.0, "v2_max_energy": 200.0, "v2_patches": 8,
    "v2_day_length": 300, "v2_night_fraction": 0.3, "v2_night_sight": 0.75,
    "v2_presence_visible": True, "v2_predators": 4, "v2_predator_drain": 5.0, "v2_predator_radius": 5,
    "v2_predator_approach": 0.6, "v2_block_density": 0.04, "v2_storm_period": 400,
    "v2_storm_length": 60, "v2_storm_drain": 0.5, "v2_seed_interval": 30, "v2_plant_delay": 80,
    "v2_feed_pleasure": 1.0, "v2_feed_energy": 10.0, "v2_punish_pain": 1.0, "v2_symbol_ticks": 60,
    # alpha.6 ecology: food never goes extinct, toxic is capped and decays
    "v2_food_min_density": 0.5, "v2_food_background_rate": 0.05, "v2_food_spoil_rate": 0.0,
    "v2_seed_max_density": 0.03, "v2_seed_decay_rate": 0.001,
    "v2_toxic_decay_rate": 0.002, "v2_toxic_spawn_rate": 0.05, "v2_toxic_cap_factor": 1.0,
    "v2_reward_scale": 10.0, "v2_death_penalty": -1.0, "v2_level": 0,
    # v2.0.0-alpha.2 stricter curriculum (world rule)
    "v2_advance_window": 10, "v2_advance_lifespan": 2000, "v2_auto_advance": True,
    "v2_advance_min_ticks": 50000, "v2_advance_sustain": 60000,
    "v2_regress": True, "v2_regress_window": 8, "v2_regress_lifespan": 300,
    # alpha.12 multi-organism + communication physics
    "v2_n_orgs": 3,
    "v2_hear_radius": 8.0,
    "v2_hear_duration": 6,
    "v2_group_radius": 2,
    "v2_shared_food_density": 0.008,
    "v2_shared_min_orgs": 2,
    "v2_together_eat_bonus": 0.35,
    "v2_group_predator_protect": True,
}

Actions = Union[Tuple[int, int, int], Sequence[Tuple[int, int, int]]]


class OrgState:
    """One organism's body state (no brain — brains live in the runner)."""

    __slots__ = ("x", "y", "facing", "energy", "carry", "age", "alive", "last_reward", "last_rays", "id", "_e0", "_together", "_acted")

    def __init__(self, oid: int) -> None:
        self.id = int(oid)
        self.x = self.y = 0
        self.facing = 0
        self.energy = 100.0
        self.carry = EMPTY
        self.age = 0
        self.alive = True
        self.last_reward = 0.0
        self.last_rays: List[Tuple[int, int, Any]] = []
        self._e0 = 0.0
        self._together = 0.0
        self._acted = False


class HearingField:
    """Local decaying symbol pulses. Pure physics; no meaning."""

    def __init__(self, radius: float = 8.0, duration: int = 6, log_limit: int = 400) -> None:
        self.radius = max(0.0, float(radius))
        self.duration = max(1, int(duration))
        self.log_limit = max(10, int(log_limit))
        self.pulses: List[Dict[str, Any]] = []

    def emit(self, x: int, y: int, symbol: int, tick: int, source_id: Any) -> None:
        self.pulses.append({
            "x": int(x), "y": int(y), "symbol": int(symbol) % N_SYMBOLS,
            "born": int(tick), "expires": int(tick) + self.duration,
            "source_id": source_id, "strength": 1.0,
        })

    def tick(self, current_tick: int) -> None:
        cur = int(current_tick)
        self.pulses = [p for p in self.pulses if int(p["expires"]) > cur]

    def sense(self, x: int, y: int, size: int, exclude_id: Any = None,
              delta_fn=None) -> List[float]:
        """8 symbol intensities + dx, dy of the loudest pulse (raw numbers)."""
        intens = [0.0] * N_SYMBOLS
        best = None
        best_score = -1.0
        radius = self.radius
        for p in self.pulses:
            if exclude_id is not None and p.get("source_id") == exclude_id:
                continue
            if delta_fn is None:
                dx = (p["x"] - x + size // 2) % size - size // 2
                dy = (p["y"] - y + size // 2) % size - size // 2
            else:
                dx, dy = delta_fn(x, y, p["x"], p["y"])
            dist = math.hypot(dx, dy)
            if dist > radius:
                continue
            life = (p["expires"] - p.get("_now", p["expires"]))  # unused; use born age below
            age = max(0, int(p.get("_age", 0)))
            # intensity falls with distance and time-left fraction stored as strength
            left = max(0, int(p["expires"]) - int(p.get("born", 0)))
            # use remaining life relative to duration
            # caller passes current tick via mutating? Use expires-born as duration proxy
            dur = max(1, self.duration)
            # approximate remaining from expires - we need current tick; store on pulse at sense time
            # recompute: we don't have tick here — use strength field updated in world
            strength = float(p.get("strength", 1.0)) * max(0.0, 1.0 - dist / max(radius, 1e-6))
            sym = int(p["symbol"]) % N_SYMBOLS
            if strength > intens[sym]:
                intens[sym] = strength
            if strength > best_score:
                best_score = strength
                best = (dx, dy, strength)
        if best is None or best_score <= 0:
            return intens + [0.0, 0.0]
        half = size / 2.0
        return intens + [best[0] / half, best[1] / half]

    def refresh_strengths(self, current_tick: int) -> None:
        dur = float(max(1, self.duration))
        for p in self.pulses:
            left = max(0.0, float(p["expires"] - current_tick))
            p["strength"] = left / dur


class V2World:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None, seed: Optional[int] = None) -> None:
        c = dict(V2_WORLD_DEFAULTS)
        c.update({k: v for k, v in (cfg or {}).items() if k in V2_WORLD_DEFAULTS})
        self.cfg = c
        self.rng = random.Random(seed)
        self.size = n = int(c["v2_size"])
        self.cells: List[int] = [EMPTY] * (n * n)
        self.level = int(c["v2_level"])
        self.tick = 0
        self.predators: List[List[int]] = []
        self.plants: Dict[int, int] = {}
        self.food_events: List[Tuple[int, int]] = []
        self.presence: Optional[Tuple[int, int]] = None
        self.human_symbol: Optional[int] = None
        self.human_symbol_left = 0
        self.symbol_log: List[Dict[str, Any]] = []
        self.pending_reward = 0.0  # human feed/punish applied to selected / org 0
        self.pending_rewards: List[float] = []
        self.counters: Dict[str, int] = {}
        self.patches = [(self.rng.randrange(n), self.rng.randrange(n)) for _ in range(int(c["v2_patches"]))]
        self.n_orgs = max(1, int(c.get("v2_n_orgs", 3)))
        self.orgs: List[OrgState] = [OrgState(i) for i in range(self.n_orgs)]
        self.org_counters: List[Dict[str, int]] = [{} for _ in range(self.n_orgs)]
        self.hearing = HearingField(
            radius=float(c.get("v2_hear_radius", 8.0)),
            duration=int(c.get("v2_hear_duration", 6)),
        )
        self.selected = 0
        self._food_count = 0
        self.set_level(self.level)
        for org in self.orgs:
            self.respawn(org)
        self.pending_rewards = [0.0] * self.n_orgs

    # ---- backward-compat properties (org 0 / selected for UI helpers) ----
    def _primary(self) -> OrgState:
        return self.orgs[self.selected if 0 <= self.selected < self.n_orgs else 0]

    @property
    def x(self) -> int:
        return self._primary().x

    @x.setter
    def x(self, v: int) -> None:
        self._primary().x = int(v)

    @property
    def y(self) -> int:
        return self._primary().y

    @y.setter
    def y(self, v: int) -> None:
        self._primary().y = int(v)

    @property
    def facing(self) -> int:
        return self._primary().facing

    @facing.setter
    def facing(self, v: int) -> None:
        self._primary().facing = int(v)

    @property
    def energy(self) -> float:
        return self._primary().energy

    @energy.setter
    def energy(self, v: float) -> None:
        self._primary().energy = float(v)

    @property
    def carry(self) -> int:
        return self._primary().carry

    @carry.setter
    def carry(self, v: int) -> None:
        self._primary().carry = int(v)

    @property
    def age(self) -> int:
        return self._primary().age

    @age.setter
    def age(self, v: int) -> None:
        self._primary().age = int(v)

    @property
    def alive(self) -> bool:
        return self._primary().alive

    @alive.setter
    def alive(self, v: bool) -> None:
        self._primary().alive = bool(v)

    @property
    def last_reward(self) -> float:
        return self._primary().last_reward

    @last_reward.setter
    def last_reward(self, v: float) -> None:
        self._primary().last_reward = float(v)

    @property
    def last_rays(self) -> List[Tuple[int, int, Any]]:
        return self._primary().last_rays

    @last_rays.setter
    def last_rays(self, v: List[Tuple[int, int, Any]]) -> None:
        self._primary().last_rays = v

    # ----------------------------------------------------------- helpers
    def idx(self, x: int, y: int) -> int:
        n = self.size
        return (y % n) * n + (x % n)

    def delta(self, ax, ay, bx, by) -> Tuple[int, int]:
        n = self.size
        dx = (bx - ax + n // 2) % n - n // 2
        dy = (by - ay + n // 2) % n - n // 2
        return dx, dy

    def _count(self, key: str, k: int = 1) -> None:
        self.counters[key] = self.counters.get(key, 0) + k

    def _count_org(self, org: OrgState, key: str, k: int = 1) -> None:
        d = self.org_counters[org.id]
        d[key] = d.get(key, 0) + k

    def _random_empty(self) -> int:
        n2 = self.size * self.size
        occupied = {(o.x, o.y) for o in self.orgs if o.alive}
        for _ in range(400):
            i = self.rng.randrange(n2)
            x, y = i % self.size, i // self.size
            if self.cells[i] == EMPTY and (x, y) not in occupied:
                return i
        return self.rng.randrange(n2)

    def is_night(self) -> bool:
        if self.level < 1:
            return False
        cycle = 2 * int(self.cfg["v2_day_length"])
        night = float(self.cfg.get("v2_night_fraction", 0.5))
        return (self.tick % cycle) >= cycle * (1.0 - night)

    def storm(self) -> bool:
        if self.level < 3:
            return False
        return (self.tick % int(self.cfg["v2_storm_period"])) < int(self.cfg["v2_storm_length"])

    def blocked_neighbours(self, x: int, y: int) -> List[float]:
        return [1.0 if self.cells[self.idx(x + dx, y + dy)] in BLOCKING else 0.0 for dx, dy in DIRS]

    def sheltered(self, x: int, y: int) -> bool:
        return sum(self.blocked_neighbours(x, y)) >= 2

    def predator_at(self, x: int, y: int) -> bool:
        n = self.size
        x %= n
        y %= n
        return any(p[0] == x and p[1] == y for p in self.predators)

    def _group_radius(self) -> int:
        return max(1, int(self.cfg.get("v2_group_radius", 2)))

    def neighbours_of(self, org: OrgState, radius: Optional[int] = None) -> List[OrgState]:
        r = self._group_radius() if radius is None else max(0, int(radius))
        out = []
        for other in self.orgs:
            if other is org or not other.alive:
                continue
            dx, dy = self.delta(org.x, org.y, other.x, other.y)
            if abs(dx) + abs(dy) <= r:
                out.append(other)
        return out

    def orgs_near_cell(self, cx: int, cy: int, radius: Optional[int] = None) -> int:
        r = self._group_radius() if radius is None else max(0, int(radius))
        n = 0
        for org in self.orgs:
            if not org.alive:
                continue
            dx, dy = self.delta(cx, cy, org.x, org.y)
            if abs(dx) + abs(dy) <= r:
                n += 1
        return n

    # ------------------------------------------------------------ levels
    def set_level(self, level: int) -> None:
        level = max(0, min(MAX_LEVEL, int(level)))
        self.level = level
        n = self.size
        cells = self.cells
        if level < 1:
            for i, v in enumerate(cells):
                if v == TOXIC:
                    cells[i] = EMPTY
        want_pred = int(self.cfg["v2_predators"]) if level >= 2 else 0
        while len(self.predators) < want_pred:
            self.predators.append([self.rng.randrange(n), self.rng.randrange(n)])
        del self.predators[want_pred:]
        # alpha.13: stones/wood never spawn; scrub any left over from older states
        self._scrub_removed_items()
        if level < 4:
            for i, v in enumerate(cells):
                if v in (SEED, PLANT):
                    cells[i] = EMPTY
            self.plants = {}
            for org in self.orgs:
                if org.carry == SEED:
                    org.carry = EMPTY
        # seed some shared food patches (alpha.12)
        self._ensure_shared_food()
        self._count("level_set")

    def _scrub_removed_items(self) -> None:
        for i, v in enumerate(self.cells):
            if v in (STONE, WOOD):
                self.cells[i] = EMPTY
        for org in self.orgs:
            if org.carry in (STONE, WOOD):
                org.carry = EMPTY

    def _ensure_shared_food(self) -> None:
        density = float(self.cfg.get("v2_shared_food_density", 0.0))
        if density <= 0:
            return
        n = self.size
        want = max(1, int(density * n * n))
        have = sum(1 for v in self.cells if v == SHARED)
        for _ in range(max(0, want - have)):
            self.cells[self._random_empty()] = SHARED

    # ------------------------------------------------------------- human
    def set_presence(self, x: int, y: int) -> None:
        self.presence = (int(x) % self.size, int(y) % self.size)

    def clear_presence(self) -> None:
        self.presence = None

    def feed(self, org_index: Optional[int] = None) -> None:
        i = self.selected if org_index is None else int(org_index)
        i = max(0, min(self.n_orgs - 1, i))
        while len(self.pending_rewards) < self.n_orgs:
            self.pending_rewards.append(0.0)
        self.pending_rewards[i] += float(self.cfg["v2_feed_pleasure"])
        self.orgs[i].energy = min(float(self.cfg["v2_max_energy"]),
                                  self.orgs[i].energy + float(self.cfg["v2_feed_energy"]))
        self._count("human_feed")

    def punish(self, org_index: Optional[int] = None) -> None:
        i = self.selected if org_index is None else int(org_index)
        i = max(0, min(self.n_orgs - 1, i))
        while len(self.pending_rewards) < self.n_orgs:
            self.pending_rewards.append(0.0)
        self.pending_rewards[i] -= float(self.cfg["v2_punish_pain"])
        self._count("human_punish")

    def send_symbol(self, k: int) -> None:
        k = int(k)
        if not 0 <= k < N_SYMBOLS:
            raise ValueError("symbol must be 0..7")
        self.human_symbol = k
        self.human_symbol_left = int(self.cfg["v2_symbol_ticks"])
        self.symbol_log.append({"tick": self.tick, "who": "human", "symbol": k})
        self._count("human_symbol")

    def place_food(self, x: int, y: int) -> None:
        self.cells[self.idx(x, y)] = FOOD

    def schedule_food(self, x: int, y: int, delay: int) -> None:
        self.food_events.append((self.tick + max(0, int(delay)), self.idx(x, y)))

    # -------------------------------------------------------- organism
    def respawn(self, org: Optional[OrgState] = None) -> None:
        if org is None:
            org = self._primary()
        i = self._random_empty()
        org.x, org.y = i % self.size, i // self.size
        org.facing = self.rng.randrange(4)
        org.energy = float(self.cfg["v2_start_energy"])
        org.carry = EMPTY
        org.age = 0
        org.alive = True
        org.last_reward = 0.0

    def respawn_all(self) -> None:
        for org in self.orgs:
            self.respawn(org)

    def obs_dim(self, rays: int) -> int:
        return 4 * int(rays) + 27 + HEARING_DIM

    def cast_rays(self, org: OrgState, rays: int, fov: float, reach: int) -> List[float]:
        out: List[float] = []
        drawn = []
        reach = max(1, int(reach))
        if self.is_night():
            reach = max(1, int(reach * float(self.cfg.get("v2_night_sight", 0.5))))
        base = org.facing * (math.pi / 2.0) - math.pi / 2.0
        cells, size = self.cells, self.size
        preds = {(p[0], p[1]) for p in self.predators}
        others = {(o.x, o.y): o.id for o in self.orgs if o is not org and o.alive}
        x0, y0 = org.x, org.y
        see_presence = bool(self.cfg.get("v2_presence_visible", True))
        for k in range(rays):
            ang = base if rays == 1 else base - fov / 2.0 + fov * k / (rays - 1)
            ca, sa = math.cos(ang), math.sin(ang)
            hit = None
            for t in range(1, reach + 1):
                cx = int(round(x0 + ca * t)) % size
                cy = int(round(y0 + sa * t)) % size
                if (cx, cy) in others:
                    oid = others[(cx, cy)]
                    hit = ("org", t, cx, cy, oid)
                    break
                v = cells[cy * size + cx]
                if v != EMPTY:
                    hit = (v, t, cx, cy)
                    break
                if (cx, cy) in preds:
                    hit = ("predator", t, cx, cy)
                    break
                if self.presence is not None and see_presence and (cx, cy) == self.presence:
                    hit = ("human", t, cx, cy)
                    break
            if hit is None:
                out.extend((0.0, 0.0, 0.0, 1.0))
                drawn.append((ang, reach, None))
            elif hit[0] == "org":
                r, g, b = ORG_COLORS[int(hit[4]) % len(ORG_COLORS)]
                out.extend((r, g, b, hit[1] / float(reach)))
                drawn.append((ang, hit[1], "org%d" % hit[4]))
            else:
                key = hit[0]
                r, g, b = COLORS[key]
                out.extend((r, g, b, hit[1] / float(reach)))
                drawn.append((ang, hit[1], key))
        org.last_rays = drawn
        return out

    def observe(self, rays: int = 7, fov: float = 1.6, reach: int = 8,
                org_index: Optional[int] = None) -> List[float]:
        """Anonymous raw float vector. Hearing channels are appended at the end."""
        i = 0 if org_index is None else int(org_index)
        i = max(0, min(self.n_orgs - 1, i))
        org = self.orgs[i]
        obs = self.cast_rays(org, int(rays), float(fov), int(reach))
        here = self.cells[self.idx(org.x, org.y)]
        obs.extend(COLORS.get(here, (0.0, 0.0, 0.0)))
        obs.extend(COLORS.get(org.carry, (0.0, 0.0, 0.0)))
        obs.append(org.energy / 100.0)
        obs.append(org.last_reward)
        if self.presence is None or not self.cfg.get("v2_presence_visible", True):
            obs.extend((0.0, 0.0, 0.0))
        else:
            half = self.size / 2.0
            dx, dy = self.delta(org.x, org.y, self.presence[0], self.presence[1])
            obs.extend((dx / half, dy / half, 1.0))
        sym = [0.0] * N_SYMBOLS
        if self.human_symbol is not None and self.human_symbol_left > 0:
            sym[self.human_symbol] = self.human_symbol_left / float(max(1, int(self.cfg["v2_symbol_ticks"])))
        obs.extend(sym)
        obs.append(0.0 if self.is_night() else 1.0)
        obs.append(1.0 if self.storm() else 0.0)
        obs.extend(self.blocked_neighbours(org.x, org.y))
        ang = org.facing * (math.pi / 2.0)
        obs.extend((math.cos(ang), math.sin(ang)))
        # --- hearing at the END (alpha.12): old brains pad with zeros here ---
        self.hearing.refresh_strengths(self.tick)
        obs.extend(self.hearing.sense(org.x, org.y, self.size, exclude_id=org.id, delta_fn=self.delta))
        return obs

    def _normalize_actions(self, actions: Actions) -> List[Tuple[int, int, int]]:
        # single (move, interact, symbol) -> apply to org 0 only, others stay
        if actions and not isinstance(actions[0], (list, tuple)):
            one = (int(actions[0]), int(actions[1]), int(actions[2]))
            out = [(0, 0, 0)] * self.n_orgs
            out[0] = one
            return out
        out = []
        for i in range(self.n_orgs):
            if i < len(actions):
                a = actions[i]
                out.append((int(a[0]), int(a[1]), int(a[2])))
            else:
                out.append((0, 0, 0))
        return out

    def step(self, actions: Actions) -> Union[Tuple[float, bool], List[Tuple[float, bool]]]:
        """Apply physics for one tick.

        * If ``actions`` is a single (move, interact, symbol) tuple, only organism 0
          acts (legacy tests) and a single ``(reward, died)`` is returned.
        * If ``actions`` is a sequence of per-organism triples, all act and a list
          of ``(reward, died)`` is returned.
        """
        legacy = bool(actions) and not isinstance(actions[0], (list, tuple))
        acts = self._normalize_actions(actions)
        c = self.cfg
        self.tick += 1
        self.hearing.tick(self.tick)
        n = self.size
        cells = self.cells
        results: List[Tuple[float, bool]] = []
        while len(self.pending_rewards) < self.n_orgs:
            self.pending_rewards.append(0.0)

        # first pass: movement / interact / emit for every living org
        for org, (move, interact, symbol) in zip(self.orgs, acts):
            if not org.alive:
                results.append((0.0, False))
                continue
            org.age += 1
            e0 = org.energy
            org.energy -= float(c["v2_base_drain"])
            if move == 1:
                dx, dy = DIRS[org.facing]
                tx, ty = (org.x + dx) % n, (org.y + dy) % n
                if cells[ty * n + tx] not in BLOCKING and not self.predator_at(tx, ty):
                    # don't step onto another living organism
                    if not any(o.alive and o.x == tx and o.y == ty for o in self.orgs if o is not org):
                        org.x, org.y = tx, ty
                org.energy -= float(c["v2_move_cost"])
                self._count("move")
            elif move in (2, 3):
                org.facing = (org.facing + (-1 if move == 2 else 1)) % 4
                org.energy -= float(c["v2_turn_cost"])
                self._count("turn")
            else:
                self._count("stay")

            here = org.y * n + org.x
            cell = cells[here]
            ate = False
            if cell == FOOD:
                cells[here] = EMPTY
                org.energy = min(float(c["v2_max_energy"]), org.energy + float(c["v2_food_energy"]))
                self._count("eat")
                self._count_org(org, "eat")
                ate = True
            elif cell == SHARED:
                need = int(c.get("v2_shared_min_orgs", 2))
                if self.orgs_near_cell(org.x, org.y) >= need:
                    cells[here] = EMPTY
                    org.energy = min(float(c["v2_max_energy"]), org.energy + float(c["v2_food_energy"]))
                    self._count("eat_shared")
                    self._count_org(org, "eat_shared")
                    ate = True
                else:
                    self._count("shared_locked")
            elif cell == TOXIC:
                cells[here] = EMPTY
                org.energy -= float(c["v2_toxic_damage"])
                self._count("eat_toxic")

            together_bonus = 0.0
            if ate and self.neighbours_of(org):
                bonus = float(c.get("v2_together_eat_bonus", 0.35)) * min(2, len(self.neighbours_of(org)))
                together_bonus = bonus
                self._count("together_eat")
                self._count_org(org, "together_eat")

            dx, dy = DIRS[org.facing]
            front = ((org.y + dy) % n) * n + (org.x + dx) % n
            if interact == 1 and org.carry == EMPTY:
                if cells[here] == SEED:
                    org.carry, cells[here] = SEED, EMPTY
                    self._count("pickup_seed")
                elif cells[front] in BLOCKING:
                    org.carry, cells[front] = cells[front], EMPTY
                    self._count("pickup_block")
                else:
                    self._count("pickup_nothing")
            elif interact == 2 and org.carry != EMPTY:
                if org.carry == SEED:
                    if cells[here] == EMPTY:
                        cells[here] = PLANT
                        self.plants[here] = self.tick + int(c["v2_plant_delay"])
                        org.carry = EMPTY
                        self._count("plant")
                elif cells[front] == EMPTY and not self.predator_at(front % n, front // n):
                    cells[front] = org.carry
                    org.carry = EMPTY
                    self._count("build")
            elif interact == 2:
                self._count("drop_nothing")

            if symbol > 0:
                org.energy -= float(c["v2_emit_cost"])
                sym = symbol - 1
                self.hearing.emit(org.x, org.y, sym, self.tick, source_id=org.id)
                self.symbol_log.append({"tick": self.tick, "who": "organism", "org": org.id,
                                        "symbol": sym})
                if len(self.symbol_log) > 500:
                    del self.symbol_log[:-500]
                self._count("emit_%d" % sym)
                self._count_org(org, "emit")

            # stash e0 and bonus on org temporarily via last_reward field slot before world tick
            org._e0 = e0
            org._together = together_bonus
            org._acted = True  # type: ignore[attr-defined]

        self._world_tick()

        # second pass: rewards / death after world hazards
        results = []
        for oi, org in enumerate(self.orgs):
            if not getattr(org, "_acted", False):
                results.append((0.0, False))
                continue
            org._acted = False
            e0 = org._e0
            together_bonus = org._together
            died = org.energy <= 0
            direct = self.pending_rewards[oi]
            self.pending_rewards[oi] = 0.0
            if died:
                reward = float(c["v2_death_penalty"]) + direct + together_bonus
                org.alive = False
            else:
                scale = max(1e-6, float(c["v2_reward_scale"]))
                reward = max(-1.0, min(1.0, (org.energy - e0) / scale)) + direct + together_bonus
                reward = max(-1.0, min(1.0, reward))
            org.last_reward = reward
            results.append((reward, died))

        if self.human_symbol_left > 0:
            self.human_symbol_left -= 1

        if legacy:
            return results[0]
        return results

    def _world_tick(self) -> None:
        c, rng, n, cells = self.cfg, self.rng, self.size, self.cells
        food = toxic = shared = 0
        for v in cells:
            if v == FOOD:
                food += 1
            elif v == TOXIC:
                toxic += 1
            elif v == SHARED:
                shared += 1
        spoil = float(c.get("v2_food_spoil_rate", 0.0))
        tdecay = float(c.get("v2_toxic_decay_rate", 0.0))
        if spoil > 0 or tdecay > 0:
            for i, v in enumerate(cells):
                if v == FOOD and spoil > 0 and rng.random() < spoil:
                    cells[i] = EMPTY
                    food -= 1
                    self._count("food_spoiled")
                elif v == TOXIC and tdecay > 0 and rng.random() < tdecay:
                    cells[i] = EMPTY
                    toxic -= 1
                    self._count("toxic_decayed")
        target = float(c["v2_food_density"]) * n * n
        floor = float(c.get("v2_food_min_density", 0.5)) * target
        rate = 0.5 if self.is_night() else 1.0
        share = float(c["v2_toxic_fraction"]) if self.level >= 1 else 0.0
        share = max(0.0, min(0.9, share))
        org_cells = {(o.x, o.y) for o in self.orgs if o.alive}

        def _free(i: int) -> bool:
            x, y = i % n, i // n
            return cells[i] == EMPTY and (x, y) not in org_cells

        if food < target and (rng.random() < rate or food < floor):
            tries = 6 if food < floor else 1
            for _ in range(tries):
                px, py = self.patches[rng.randrange(len(self.patches))]
                i = self.idx(px + int(rng.gauss(0, 4)), py + int(rng.gauss(0, 4)))
                if _free(i):
                    cells[i] = FOOD
                    food += 1
                    break
        bg = float(c.get("v2_food_background_rate", 0.05))
        if food < target and rng.random() < bg * (3.0 if food < floor else 1.0):
            i = self._random_empty()
            if _free(i):
                cells[i] = FOOD
                food += 1
                self._count("food_background")
        # shared food regrowth
        shared_target = float(c.get("v2_shared_food_density", 0.0)) * n * n
        if shared < shared_target and rng.random() < 0.08:
            i = self._random_empty()
            if _free(i):
                cells[i] = SHARED
                shared += 1
                self._count("shared_spawn")
        if share > 0:
            cap_share = min(0.9, share * float(c.get("v2_toxic_cap_factor", 1.0)))
            allowed = cap_share / (1.0 - cap_share) * max(food, target * 0.5)
            if toxic > allowed + 1:
                surplus = int(toxic - allowed)
                idx = [i for i, v in enumerate(cells) if v == TOXIC]
                rng.shuffle(idx)
                for i in idx[:surplus]:
                    cells[i] = EMPTY
                    toxic -= 1
                    self._count("toxic_capped")
            elif toxic < allowed and rng.random() < float(c.get("v2_toxic_spawn_rate", 0.05)):
                i = self._random_empty()
                if _free(i):
                    cells[i] = TOXIC
                    toxic += 1
        self._food_count = food + toxic + shared
        if self.food_events:
            due = [e for e in self.food_events if e[0] <= self.tick]
            if due:
                self.food_events = [e for e in self.food_events if e[0] > self.tick]
                for _t, i in due:
                    if cells[i] not in BLOCKING:
                        cells[i] = FOOD
                        self._count("scheduled_food")
        if self.plants:
            for i, ready in list(self.plants.items()):
                if self.tick >= ready:
                    del self.plants[i]
                    cells[i] = FOOD
                    x, y = i % n, i // n
                    for dx, dy in DIRS:
                        j = self.idx(x + dx, y + dy)
                        if cells[j] == EMPTY:
                            cells[j] = FOOD
                    self._count("plant_grown")
        if self.level >= 4:
            seeds = [i for i, v in enumerate(cells) if v == SEED]
            cap = int(float(c.get("v2_seed_max_density", 0.03)) * n * n)
            decay = float(c.get("v2_seed_decay_rate", 0.001))
            if decay > 0 and seeds:
                kept = []
                for i in seeds:
                    if rng.random() < decay:
                        cells[i] = EMPTY
                        self._count("seed_decayed")
                    else:
                        kept.append(i)
                seeds = kept
            if len(seeds) > cap:
                rng.shuffle(seeds)
                for i in seeds[cap:]:
                    cells[i] = EMPTY
                    self._count("seed_capped")
                seeds = seeds[:cap]
            if self.tick % int(c["v2_seed_interval"]) == 0 and len(seeds) < cap:
                i = self._random_empty()
                if cells[i] == EMPTY:
                    cells[i] = SEED

        # predators: chase nearest organism; drain only if that org is alone
        if self.predators:
            radius = int(c["v2_predator_radius"])
            protect = bool(c.get("v2_group_predator_protect", True))
            living = [o for o in self.orgs if o.alive]
            for p in self.predators:
                if self.tick % 2:
                    continue
                # chase nearest living organism
                target = None
                best = 1e9
                for o in living:
                    dx, dy = self.delta(p[0], p[1], o.x, o.y)
                    d = abs(dx) + abs(dy)
                    if d < best:
                        best = d
                        target = o
                if target is not None and best <= radius and rng.random() < float(c["v2_predator_approach"]):
                    dx, dy = self.delta(p[0], p[1], target.x, target.y)
                    sx = (dx > 0) - (dx < 0)
                    sy = (dy > 0) - (dy < 0)
                    step = (sx, 0) if abs(dx) >= abs(dy) else (0, sy)
                else:
                    step = DIRS[rng.randrange(4)]
                nx, ny = (p[0] + step[0]) % n, (p[1] + step[1]) % n
                if cells[ny * n + nx] not in BLOCKING:
                    p[0], p[1] = nx, ny
            for p in self.predators:
                for o in living:
                    dx, dy = self.delta(o.x, o.y, p[0], p[1])
                    if abs(dx) + abs(dy) <= 1:
                        if protect and self.neighbours_of(o):
                            self._count("group_blocked_predator")
                            self._count_org(o, "group_blocked_predator")
                        else:
                            o.energy -= float(c["v2_predator_drain"])
                            self._count("predator_contact")

        if self.storm():
            for o in self.orgs:
                if not o.alive:
                    continue
                o.energy -= float(c["v2_storm_drain"])

    # ----------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "cells": list(self.cells), "level": self.level, "tick": self.tick,
            "predators": [list(p) for p in self.predators],
            "plants": {str(k): v for k, v in self.plants.items()},
            "presence": list(self.presence) if self.presence else None,
            "counters": dict(self.counters),
            "org_counters": [dict(d) for d in self.org_counters],
            "orgs": [[o.x, o.y, o.facing, o.energy, o.carry, o.age, o.alive] for o in self.orgs],
            # legacy single-org field for old readers
            "org": [self.orgs[0].x, self.orgs[0].y, self.orgs[0].facing,
                    self.orgs[0].energy, self.orgs[0].carry, self.orgs[0].age],
            "symbol_log": self.symbol_log[-100:],
            "patches": [list(p) for p in self.patches],
            "n_orgs": self.n_orgs,
            "selected": self.selected,
        }

    def load(self, d: Dict[str, Any]) -> None:
        if len(d.get("cells") or []) == len(self.cells):
            self.cells = [int(v) for v in d["cells"]]
        self.level = int(d.get("level", self.level))
        self.tick = int(d.get("tick", 0))
        self.predators = [list(map(int, p)) for p in d.get("predators") or []]
        self.plants = {int(k): int(v) for k, v in (d.get("plants") or {}).items()}
        p = d.get("presence")
        self.presence = (int(p[0]), int(p[1])) if p else None
        self.counters = dict(d.get("counters") or {})
        oc = d.get("org_counters") or []
        for i in range(min(len(oc), self.n_orgs)):
            self.org_counters[i] = {str(k): int(v) for k, v in (oc[i] or {}).items()}
        orgs = d.get("orgs")
        if orgs:
            for i, row in enumerate(orgs):
                if i >= self.n_orgs:
                    break
                o = self.orgs[i]
                o.x, o.y, o.facing = int(row[0]), int(row[1]), int(row[2])
                o.energy, o.carry, o.age = float(row[3]), int(row[4]), int(row[5])
                if len(row) > 6:
                    o.alive = bool(row[6])
        else:
            org = d.get("org")
            if org:
                o = self.orgs[0]
                o.x, o.y, o.facing = int(org[0]), int(org[1]), int(org[2])
                o.energy, o.carry, o.age = float(org[3]), int(org[4]), int(org[5])
        self.symbol_log = list(d.get("symbol_log") or [])
        if d.get("patches"):
            self.patches = [tuple(p) for p in d["patches"]]
        if "selected" in d:
            self.selected = max(0, min(self.n_orgs - 1, int(d["selected"])))
        self._scrub_removed_items()  # alpha.13: old saves may still hold stones/wood
        # alpha.13: a save from before the predator doubling gets the new count
        want_pred = int(self.cfg["v2_predators"]) if self.level >= 2 else 0
        while len(self.predators) < want_pred:
            self.predators.append([self.rng.randrange(self.size), self.rng.randrange(self.size)])
        del self.predators[want_pred:]
