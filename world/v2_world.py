"""ARTIM v2 curriculum world (pure Python, fast, torus).

World *physics* only. The organism gets an anonymous float vector; the world
never decides anything for it. Levels add physics, they never add rewards:

  L0 food + human presence point     L1 + toxic food, day/night
  L2 + predator                       L3 + stones/wood (walls, shelter), storms
  L4 + seeds / planting

Advancing a level is a world rule (stable lifespan over a window of lives).
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Tuple

EMPTY, FOOD, TOXIC, STONE, WOOD, SEED, PLANT = range(7)
BLOCKING = (STONE, WOOD)
# RGB-like colours seen by the eye (just numbers; no labels reach the brain)
COLORS = {
    FOOD: (0.1, 0.9, 0.2), TOXIC: (0.6, 0.2, 0.7), STONE: (0.5, 0.5, 0.5), WOOD: (0.6, 0.4, 0.1),
    SEED: (0.8, 0.8, 0.2), PLANT: (0.2, 0.5, 0.1), "predator": (0.9, 0.1, 0.1), "human": (0.9, 0.3, 0.9),
}
DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))  # facing 0..3
N_SYMBOLS = 8
MAX_LEVEL = 4

V2_WORLD_DEFAULTS: Dict[str, Any] = {
    "v2_size": 48, "v2_food_density": 0.04, "v2_food_energy": 20.0, "v2_toxic_fraction": 0.15,
    "v2_toxic_damage": 8.0, "v2_base_drain": 0.3, "v2_move_cost": 0.1, "v2_turn_cost": 0.02,
    "v2_emit_cost": 0.5, "v2_start_energy": 100.0, "v2_max_energy": 200.0, "v2_patches": 6,
    "v2_day_length": 300, "v2_night_fraction": 0.3, "v2_night_sight": 0.75,
    "v2_presence_visible": True, "v2_predators": 2, "v2_predator_drain": 5.0, "v2_predator_radius": 5,
    "v2_predator_approach": 0.6, "v2_block_density": 0.04, "v2_storm_period": 400,
    "v2_storm_length": 60, "v2_storm_drain": 0.5, "v2_seed_interval": 30, "v2_plant_delay": 80,
    "v2_feed_pleasure": 1.0, "v2_feed_energy": 10.0, "v2_punish_pain": 1.0, "v2_symbol_ticks": 60,
    # alpha.6 ecology: food never goes extinct, toxic is capped and decays
    "v2_food_min_density": 0.5, "v2_food_background_rate": 0.05, "v2_food_spoil_rate": 0.0,
    "v2_seed_max_density": 0.03, "v2_seed_decay_rate": 0.001,
    "v2_toxic_decay_rate": 0.002, "v2_toxic_spawn_rate": 0.05, "v2_toxic_cap_factor": 1.0,
    "v2_reward_scale": 10.0, "v2_death_penalty": -1.0, "v2_level": 0,
    # v2.0.0-alpha.2 stricter curriculum (world rule): N consecutive long lives at this level,
    # a minimum time at the level, or one sustained life; regress if lifespan collapses.
    "v2_advance_window": 10, "v2_advance_lifespan": 2000, "v2_auto_advance": True,
    "v2_advance_min_ticks": 50000, "v2_advance_sustain": 60000,
    "v2_regress": True, "v2_regress_window": 8, "v2_regress_lifespan": 300,
}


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
        self.pending_reward = 0.0
        self.counters: Dict[str, int] = {}
        self.patches = [(self.rng.randrange(n), self.rng.randrange(n)) for _ in range(int(c["v2_patches"]))]
        self.x = self.y = 0
        self.facing = 0
        self.energy = float(c["v2_start_energy"])
        self.carry = EMPTY
        self.age = 0
        self.alive = True
        self.last_reward = 0.0
        self.last_rays: List[Tuple[int, int, Any]] = []
        self.set_level(self.level)
        self.respawn()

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

    def _random_empty(self) -> int:
        n2 = self.size * self.size
        for _ in range(200):
            i = self.rng.randrange(n2)
            if self.cells[i] == EMPTY:
                return i
        return self.rng.randrange(n2)

    def is_night(self) -> bool:
        if self.level < 1:
            return False
        # v2.0.0-alpha.3: a cycle of 2*day_length ticks; the last night_fraction of it is night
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

    # ------------------------------------------------------------ levels
    def set_level(self, level: int) -> None:
        """World rule: physics for this level (manual or automatic)."""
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
        blocks = sum(1 for v in cells if v in BLOCKING)
        if level >= 3:
            want = int(float(self.cfg["v2_block_density"]) * n * n)
            for _ in range(max(0, want - blocks)):
                cells[self._random_empty()] = self.rng.choice(BLOCKING)
        else:
            for i, v in enumerate(cells):
                if v in BLOCKING:
                    cells[i] = EMPTY
        if level < 4:
            for i, v in enumerate(cells):
                if v in (SEED, PLANT):
                    cells[i] = EMPTY
            self.plants = {}
            if self.carry == SEED:
                self.carry = EMPTY
        if level < 3 and self.carry in BLOCKING:
            self.carry = EMPTY
        self._count("level_set")

    # ------------------------------------------------------------- human
    def set_presence(self, x: int, y: int) -> None:
        self.presence = (int(x) % self.size, int(y) % self.size)

    def clear_presence(self) -> None:
        self.presence = None

    def feed(self) -> None:
        self.pending_reward += float(self.cfg["v2_feed_pleasure"])
        self.energy = min(float(self.cfg["v2_max_energy"]), self.energy + float(self.cfg["v2_feed_energy"]))
        self._count("human_feed")

    def punish(self) -> None:
        self.pending_reward -= float(self.cfg["v2_punish_pain"])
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
        """Food appears at (x, y) after ``delay`` ticks (world event, e.g. a test protocol)."""
        self.food_events.append((self.tick + max(0, int(delay)), self.idx(x, y)))

    # -------------------------------------------------------- organism
    def respawn(self) -> None:
        i = self._random_empty()
        self.x, self.y = i % self.size, i // self.size
        self.facing = self.rng.randrange(4)
        self.energy = float(self.cfg["v2_start_energy"])
        self.carry = EMPTY
        self.age = 0
        self.alive = True
        self.last_reward = 0.0

    def obs_dim(self, rays: int) -> int:
        return 4 * int(rays) + 27

    def cast_rays(self, rays: int, fov: float, reach: int) -> List[float]:
        out: List[float] = []
        drawn = []
        reach = max(1, int(reach))
        if self.is_night():
            reach = max(1, int(reach * float(self.cfg.get("v2_night_sight", 0.5))))  # less light (physics)
        base = self.facing * (math.pi / 2.0) - math.pi / 2.0  # facing 0 = up
        cells, size = self.cells, self.size
        preds = {(p[0], p[1]) for p in self.predators}
        x0, y0 = self.x, self.y
        see_presence = bool(self.cfg.get("v2_presence_visible", True))
        for k in range(rays):
            ang = base if rays == 1 else base - fov / 2.0 + fov * k / (rays - 1)
            ca, sa = math.cos(ang), math.sin(ang)
            hit = None
            for t in range(1, reach + 1):
                cx = int(round(x0 + ca * t)) % size
                cy = int(round(y0 + sa * t)) % size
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
            else:
                r, g, b = COLORS[hit[0]]
                out.extend((r, g, b, hit[1] / float(reach)))
                drawn.append((ang, hit[1], hit[0]))
        self.last_rays = drawn
        return out

    def observe(self, rays: int = 7, fov: float = 1.6, reach: int = 8) -> List[float]:
        """Anonymous raw float vector (layout is fixed, meaning is not given)."""
        obs = self.cast_rays(int(rays), float(fov), int(reach))
        here = self.cells[self.idx(self.x, self.y)]
        obs.extend(COLORS.get(here, (0.0, 0.0, 0.0)))
        obs.extend(COLORS.get(self.carry, (0.0, 0.0, 0.0)))
        obs.append(self.energy / 100.0)
        obs.append(self.last_reward)
        if self.presence is None or not self.cfg.get("v2_presence_visible", True):
            obs.extend((0.0, 0.0, 0.0))
        else:
            half = self.size / 2.0
            dx, dy = self.delta(self.x, self.y, self.presence[0], self.presence[1])
            obs.extend((dx / half, dy / half, 1.0))
        sym = [0.0] * N_SYMBOLS
        if self.human_symbol is not None and self.human_symbol_left > 0:
            # decaying one-hot trace of the last human symbol
            sym[self.human_symbol] = self.human_symbol_left / float(max(1, int(self.cfg["v2_symbol_ticks"])))
        obs.extend(sym)
        obs.append(0.0 if self.is_night() else 1.0)
        obs.append(1.0 if self.storm() else 0.0)
        obs.extend(self.blocked_neighbours(self.x, self.y))
        ang = self.facing * (math.pi / 2.0)
        obs.extend((math.cos(ang), math.sin(ang)))
        return obs

    def step(self, actions) -> Tuple[float, bool]:
        """Apply (move, interact, symbol) physics for one tick. Returns (reward, died)."""
        c = self.cfg
        move, interact, symbol = (int(a) for a in actions)
        self.tick += 1
        self.age += 1
        e0 = self.energy
        self.energy -= float(c["v2_base_drain"])
        n = self.size
        cells = self.cells
        if move == 1:
            dx, dy = DIRS[self.facing]
            tx, ty = (self.x + dx) % n, (self.y + dy) % n
            if cells[ty * n + tx] not in BLOCKING and not self.predator_at(tx, ty):
                self.x, self.y = tx, ty
            self.energy -= float(c["v2_move_cost"])
            self._count("move")
        elif move in (2, 3):
            self.facing = (self.facing + (-1 if move == 2 else 1)) % 4
            self.energy -= float(c["v2_turn_cost"])
            self._count("turn")
        else:
            self._count("stay")
        here = self.y * n + self.x
        if cells[here] == FOOD:
            cells[here] = EMPTY
            self.energy = min(float(c["v2_max_energy"]), self.energy + float(c["v2_food_energy"]))
            self._count("eat")
        elif cells[here] == TOXIC:
            cells[here] = EMPTY
            self.energy -= float(c["v2_toxic_damage"])
            self._count("eat_toxic")
        dx, dy = DIRS[self.facing]
        front = ((self.y + dy) % n) * n + (self.x + dx) % n
        if interact == 1 and self.carry == EMPTY:
            if cells[here] == SEED:
                self.carry, cells[here] = SEED, EMPTY
                self._count("pickup_seed")
            elif cells[front] in BLOCKING:
                self.carry, cells[front] = cells[front], EMPTY
                self._count("pickup_block")
            else:
                self._count("pickup_nothing")
        elif interact == 2 and self.carry != EMPTY:
            if self.carry == SEED:
                if cells[here] == EMPTY:
                    cells[here] = PLANT
                    self.plants[here] = self.tick + int(c["v2_plant_delay"])
                    self.carry = EMPTY
                    self._count("plant")
            elif cells[front] == EMPTY and not self.predator_at(front % n, front // n):
                cells[front] = self.carry
                self.carry = EMPTY
                self._count("build")
        elif interact == 2:
            self._count("drop_nothing")
        if symbol > 0:
            self.energy -= float(c["v2_emit_cost"])
            self.symbol_log.append({"tick": self.tick, "who": "organism", "symbol": symbol - 1})
            if len(self.symbol_log) > 500:
                del self.symbol_log[:-500]
            self._count("emit_%d" % (symbol - 1))
        self._world_tick()
        died = self.energy <= 0
        direct, self.pending_reward = self.pending_reward, 0.0
        if died:
            reward = float(c["v2_death_penalty"]) + direct
            self.alive = False
        else:
            scale = max(1e-6, float(c["v2_reward_scale"]))
            reward = max(-1.0, min(1.0, (self.energy - e0) / scale)) + direct
        self.last_reward = reward
        if self.human_symbol_left > 0:
            self.human_symbol_left -= 1
        return reward, died

    def _world_tick(self) -> None:
        c, rng, n, cells = self.cfg, self.rng, self.size, self.cells
        # --- ecology (alpha.6): food and toxic are counted separately ----------------
        # Before alpha.6 the regrowth target counted FOOD + TOXIC together, toxic never
        # disappeared, and new growth was toxic with probability v2_toxic_fraction, so
        # toxic slowly filled the whole quota and food went extinct.
        food = toxic = 0
        for v in cells:
            if v == FOOD:
                food += 1
            elif v == TOXIC:
                toxic += 1
        # spoilage: uneaten food disappears (never turns toxic); toxic decays too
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
        # regrowth around patches, driven by the FOOD count only (patches + seasons stay)
        if food < target and (rng.random() < rate or food < floor):
            tries = 6 if food < floor else 1
            for _ in range(tries):
                px, py = self.patches[rng.randrange(len(self.patches))]
                i = self.idx(px + int(rng.gauss(0, 4)), py + int(rng.gauss(0, 4)))
                if cells[i] == EMPTY and i != self.y * n + self.x:
                    cells[i] = FOOD
                    food += 1
                    break
        # background spawn: does not depend on existing food or on patches, so food
        # can never stay extinct even if every patch area is blocked
        bg = float(c.get("v2_food_background_rate", 0.05))
        if food < target and rng.random() < bg * (3.0 if food < floor else 1.0):
            i = self._random_empty()
            if cells[i] == EMPTY and i != self.y * n + self.x:
                cells[i] = FOOD
                food += 1
                self._count("food_background")
        # toxic: spawned at its configured share of the food supply, hard-capped
        if share > 0:
            cap_share = min(0.9, share * float(c.get("v2_toxic_cap_factor", 1.0)))
            allowed = cap_share / (1.0 - cap_share) * max(food, target * 0.5)
            if toxic > allowed + 1:
                # over the cap: remove surplus toxic (oldest-agnostic random choice)
                surplus = int(toxic - allowed)
                idx = [i for i, v in enumerate(cells) if v == TOXIC]
                rng.shuffle(idx)
                for i in idx[:surplus]:
                    cells[i] = EMPTY
                    toxic -= 1
                    self._count("toxic_capped")
            elif toxic < allowed and rng.random() < float(c.get("v2_toxic_spawn_rate", 0.05)):
                i = self._random_empty()
                if cells[i] == EMPTY and i != self.y * n + self.x:
                    cells[i] = TOXIC
                    toxic += 1
        self._food_count = food + toxic
        if self.food_events:
            due = [e for e in self.food_events if e[0] <= self.tick]
            if due:
                self.food_events = [e for e in self.food_events if e[0] > self.tick]
                for _t, i in due:
                    if cells[i] not in BLOCKING:
                        cells[i] = FOOD
                        self._count("scheduled_food")
        # plants ripen into food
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
            # alpha.6: seeds used to pile up for ever (and _random_empty falls back to ANY cell
            # when nothing is empty, overwriting food, stones and wood). Now seeds only go on
            # empty cells, are capped, and slowly disappear if nobody picks them up.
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
        sheltered = None
        if self.predators:
            radius = int(c["v2_predator_radius"])
            for p in self.predators:
                if self.tick % 2:
                    continue
                dx, dy = self.delta(p[0], p[1], self.x, self.y)
                if abs(dx) + abs(dy) <= radius and rng.random() < float(c["v2_predator_approach"]):
                    sx = (dx > 0) - (dx < 0)
                    sy = (dy > 0) - (dy < 0)
                    step = (sx, 0) if abs(dx) >= abs(dy) else (0, sy)
                else:
                    step = DIRS[rng.randrange(4)]
                nx, ny = (p[0] + step[0]) % n, (p[1] + step[1]) % n
                if cells[ny * n + nx] not in BLOCKING:
                    p[0], p[1] = nx, ny
            for p in self.predators:
                dx, dy = self.delta(self.x, self.y, p[0], p[1])
                if abs(dx) + abs(dy) <= 1:
                    if sheltered is None:
                        sheltered = self.sheltered(self.x, self.y)
                    if sheltered:
                        self._count("shelter_blocked_predator")
                    else:
                        self.energy -= float(c["v2_predator_drain"])
                        self._count("predator_contact")
        if self.storm():
            if sheltered is None:
                sheltered = self.sheltered(self.x, self.y)
            if sheltered:
                self._count("storm_sheltered")
            else:
                self.energy -= float(c["v2_storm_drain"])
        if self.level >= 3:
            if sheltered is None:
                sheltered = self.sheltered(self.x, self.y)
            if sheltered:
                self._count("sheltered_ticks")

    # ----------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {"cells": list(self.cells), "level": self.level, "tick": self.tick,
                "predators": [list(p) for p in self.predators], "plants": {str(k): v for k, v in self.plants.items()},
                "presence": list(self.presence) if self.presence else None, "counters": dict(self.counters),
                "org": [self.x, self.y, self.facing, self.energy, self.carry, self.age],
                "symbol_log": self.symbol_log[-100:], "patches": [list(p) for p in self.patches]}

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
        org = d.get("org")
        if org:
            self.x, self.y, self.facing = int(org[0]), int(org[1]), int(org[2])
            self.energy, self.carry, self.age = float(org[3]), int(org[4]), int(org[5])
        self.symbol_log = list(d.get("symbol_log") or [])
        if d.get("patches"):
            self.patches = [tuple(p) for p in d["patches"]]
