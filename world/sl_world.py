"""World interaction physics for the single_learner mode (v0.17).

Pure physics. Nothing here decides what the organism should do; it only
answers "what happens if a body does X here" and "what raw numbers does a
body receive". All of it is spatially indexed (dicts keyed by cell).

* blocks: movable stones / wood lying in the world. They block movement,
  sight and the threat agent. A body can *grab* the block in front of it and
  *place* it in front of itself again (that is how walls get built).
* enclosure: a cell with at least ``shelter_walls`` blocked 4-neighbours is
  enclosed -> no storm/hazard drain there and the threat agent cannot drain.
* seeds: lie on the ground; grab picks one up, place plants it under the
  body. A planted seed becomes food after a delay that depends on terrain.
* threat agents: dumb walkers (random walk; step toward a body within
  ``threat_radius``). They are blocked by blocks and drain energy on contact.
* human: a presence point (set by clicking the map), three pulse patterns,
  and direct pleasure / pain buttons.
* sounds: three emit channels; each emitted sound is logged and drawn.
* vision: ``cast_rays`` returns, per ray, an RGB-like colour of the first
  thing hit and the normalised distance (objects stop the ray).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from world.rich import TERRAIN_BARREN, TERRAIN_FERTILE, TERRAIN_HAZARD

__all__ = ["SingleLearnerWorld", "SL_DEFAULTS", "COLORS", "BLOCK_KINDS", "PATTERNS", "SOUNDS"]

BLOCK_KINDS = ("stone", "wood")
PATTERNS = ("short", "long", "rhythm")
SOUNDS = ("sound_a", "sound_b", "sound_c")
COLORS = {
    "food": (0.2, 0.8, 0.2), "rich": (0.9, 0.8, 0.1), "toxic": (0.6, 0.2, 0.7),
    "stone": (0.5, 0.5, 0.5), "wood": (0.6, 0.4, 0.2), "wall": (0.3, 0.3, 0.3),
    "seed": (0.4, 0.6, 0.3), "plant": (0.1, 0.5, 0.1), "threat": (0.9, 0.1, 0.1),
    "human": (0.2, 0.4, 0.9),
}
SL_DEFAULTS: Dict[str, Any] = {
    "sl_blocks_per_10k": 75,         # stones + wood per 10 000 cells
    "sl_seeds_per_10k": 50,
    "sl_threats_per_10k": 1,
    "sl_seed_respawn_interval": 40,
    "sl_plant_delay_fertile": 120,
    "sl_plant_delay_plain": 300,
    "sl_plant_food": 30,
    "sl_shelter_walls": 2,
    "sl_threat_radius": 6,
    "sl_threat_approach": 0.7,
    "sl_threat_drain": 6.0,
    "sl_threat_move_every": 2,
    "sl_action_threshold": 0.5,
    "sl_sound_cost": 0.2,
    "sl_feed_pleasure": 1.0,
    "sl_feed_energy": 20.0,
    "sl_punish_pain": 1.0,
    "sl_pattern_long_ticks": 20,
    "sl_pattern_rhythm_ticks": 24,
    "sl_world_interaction": True,
}
_DIRS4 = ((0, -1), (1, 0), (0, 1), (-1, 0))


class SingleLearnerWorld:
    def __init__(self, env, rng, params: Optional[Dict[str, Any]] = None) -> None:
        cfg = dict(SL_DEFAULTS)
        cfg.update({k: v for k, v in (params or {}).items() if k in SL_DEFAULTS and v is not None})
        self.cfg = cfg
        self.env = env
        self.rng = rng
        self.seeds: Dict[Tuple[int, int], int] = {}
        self.plants: Dict[Tuple[int, int], Dict[str, int]] = {}
        self.threats: List[Dict[str, int]] = []
        self.presence: Optional[Tuple[int, int]] = None
        self.patterns: Dict[str, Dict[str, int]] = {}
        self.pending_reward = 0.0
        self.sound_log: List[Dict[str, Any]] = []
        self.counters: Dict[str, int] = {}
        self.last_rays: List[Tuple[float, float, float, float, Tuple[int, int]]] = []

    # ------------------------------------------------------------ setup
    def populate(self) -> None:
        env, rng = self.env, self.rng
        cells = env.width * env.height / 10000.0
        if self.cfg["sl_world_interaction"]:
            for _ in range(int(round(self.cfg["sl_blocks_per_10k"] * cells))):
                cell = (rng.randint(0, env.width - 1), rng.randint(0, env.height - 1))
                if cell not in env.objects:
                    env.objects[cell] = rng.choice(BLOCK_KINDS)
            for _ in range(int(round(self.cfg["sl_seeds_per_10k"] * cells))):
                cell = (rng.randint(0, env.width - 1), rng.randint(0, env.height - 1))
                if cell not in env.objects:
                    self.seeds[cell] = self.seeds.get(cell, 0) + 1
            for _ in range(max(0, int(round(self.cfg["sl_threats_per_10k"] * cells)))):
                self.threats.append({"x": rng.randint(0, env.width - 1), "y": rng.randint(0, env.height - 1)})
        env.shelter_check = self.enclosed

    def _count(self, key: str, n: int = 1) -> None:
        self.counters[key] = self.counters.get(key, 0) + n

    # ----------------------------------------------------------- queries
    def is_block(self, cell) -> bool:
        return self.env.objects.get(tuple(cell)) in BLOCK_KINDS or self.env.is_blocked(cell)

    def enclosed(self, pos) -> bool:
        topo = self.env.topology
        walls = 0
        for dx, dy in _DIRS4:
            nx, ny, _hit = topo.step(pos[0], pos[1], dx, dy)
            if self.is_block((nx, ny)):
                walls += 1
        return walls >= int(self.cfg["sl_shelter_walls"])

    def threat_cells(self) -> Dict[Tuple[int, int], int]:
        return {(t["x"], t["y"]): i for i, t in enumerate(self.threats)}

    @staticmethod
    def facing_vector(angle: float) -> Tuple[int, int]:
        dx, dy = math.cos(angle), math.sin(angle)
        return (int(round(dx)), int(round(dy)))

    # ------------------------------------------------------------ human
    def set_presence(self, x, y) -> None:
        self.presence = self.env.normalize_pos((int(x), int(y)))

    def clear_presence(self) -> None:
        self.presence = None

    def pulse_pattern(self, kind: str, tick: int) -> None:
        if kind not in PATTERNS:
            raise ValueError("unknown pattern %r" % kind)
        length = {"short": 1, "long": int(self.cfg["sl_pattern_long_ticks"]),
                  "rhythm": int(self.cfg["sl_pattern_rhythm_ticks"])}[kind]
        self.patterns[kind] = {"start": int(tick), "until": int(tick) + max(1, length)}
        self._count("human_pattern_" + kind)

    def pattern_values(self, tick: int) -> Dict[str, float]:
        out = {}
        for kind in PATTERNS:
            p = self.patterns.get(kind)
            value = 0.0
            if p and p["start"] <= tick < p["until"]:
                value = 1.0
                if kind == "rhythm" and ((tick - p["start"]) % 4) >= 2:
                    value = 0.0
            out[kind] = value
        return out

    def feed(self, organism=None) -> None:
        self.pending_reward += float(self.cfg["sl_feed_pleasure"])
        if organism is not None and organism.alive:
            organism.energy += float(self.cfg["sl_feed_energy"])
        self._count("human_feed")

    def punish(self) -> None:
        self.pending_reward -= float(self.cfg["sl_punish_pain"])
        self._count("human_punish")

    def take_direct_reward(self) -> float:
        value, self.pending_reward = self.pending_reward, 0.0
        return value

    # ------------------------------------------------------------ vision
    def cast_rays(self, organism, eye: Dict[str, Any]) -> List[Tuple[float, float, float, float]]:
        env = self.env
        topo = env.topology
        n = int(eye.get("rays", 10))
        fov = float(eye.get("fov", 2.0))
        reach = float(eye.get("range", 12.0))
        facing = float(getattr(organism, "sl_facing", 0.0) or 0.0)
        threats = self.threat_cells()
        rays = []
        drawn = []
        steps = max(1, int(reach))
        for k in range(n):
            angle = facing if n == 1 else facing - fov / 2.0 + fov * k / (n - 1)
            ca, sa = math.cos(angle), math.sin(angle)
            hit = None
            end = (organism.x, organism.y)
            for t in range(1, steps + 1):
                cell = topo.normalize(int(round(organism.x + ca * t)), int(round(organism.y + sa * t)))
                end = cell
                kind = env.objects.get(cell)
                if kind is not None and (kind in BLOCK_KINDS or env.is_blocked(cell)):
                    hit = (kind if kind in COLORS else "wall", t)
                    break
                if cell in threats:
                    hit = ("threat", t)
                    break
                if self.presence is not None and cell == self.presence:
                    hit = ("human", t)
                    break
                if cell in self.plants:
                    hit = ("plant", t)
                    break
                if cell in self.seeds:
                    hit = ("seed", t)
                    break
                if cell in env.resources:
                    hit = (env.resource_kinds.get(cell, "food"), t)
                    break
            if hit is None:
                rays.append((0.0, 0.0, 0.0, 1.0))
            else:
                r, g, b = COLORS.get(hit[0], COLORS["wall"])
                rays.append((r, g, b, hit[1] / float(steps)))
            drawn.append((angle, end, hit[0] if hit else None))
        self.last_rays = drawn
        return rays

    # ----------------------------------------------------------- sensors
    def sensors(self, organism, tick: int, eye: Dict[str, Any]) -> Dict[str, Any]:
        env = self.env
        topo = env.topology
        here = (organism.x, organism.y)
        carry = getattr(organism, "sl_carry", None)
        out: Dict[str, Any] = {
            "sl_carry_a": 1.0 if carry == "stone" else 0.0,
            "sl_carry_b": 1.0 if carry == "wood" else 0.0,
            "sl_carry_c": 1.0 if carry == "seed" else 0.0,
            "sl_seed_here": 1.0 if here in self.seeds else 0.0,
            "sl_plant_here": 1.0 if here in self.plants else 0.0,
            "sl_enclosed": 1.0 if self.enclosed(here) else 0.0,
            "sl_facing_cos": math.cos(float(getattr(organism, "sl_facing", 0.0) or 0.0)),
            "sl_facing_sin": math.sin(float(getattr(organism, "sl_facing", 0.0) or 0.0)),
        }
        for name, (dx, dy) in zip(("sl_block_n", "sl_block_e", "sl_block_s", "sl_block_w"), _DIRS4):
            nx, ny, _hit = topo.step(here[0], here[1], dx, dy)
            out[name] = 1.0 if self.is_block((nx, ny)) else 0.0
        radius = 10.0
        best = None
        for t in self.threats:
            d = topo.distance(here, (t["x"], t["y"]))
            if d <= radius and (best is None or d < best[0]):
                best = (d, t)
        if best is None:
            out.update({"sl_threat_dx": 0.0, "sl_threat_dy": 0.0, "sl_threat_dist": 1.0})
        else:
            dx, dy = topo.delta(here[0], here[1], best[1]["x"], best[1]["y"])
            out.update({"sl_threat_dx": dx / radius, "sl_threat_dy": dy / radius, "sl_threat_dist": best[0] / radius})
        if self.presence is None:
            out.update({"sl_presence_dx": 0.0, "sl_presence_dy": 0.0, "sl_presence_dist": 1.0, "sl_presence_on": 0.0})
        else:
            half = max(1.0, min(env.width, env.height) / 2.0)
            dx, dy = topo.delta(here[0], here[1], self.presence[0], self.presence[1])
            out.update({"sl_presence_dx": dx / half, "sl_presence_dy": dy / half,
                        "sl_presence_dist": min(1.0, math.hypot(dx, dy) / half), "sl_presence_on": 1.0})
        pats = self.pattern_values(tick)
        out["sl_pattern_a"] = pats["short"]
        out["sl_pattern_b"] = pats["long"]
        out["sl_pattern_c"] = pats["rhythm"]
        out["sl_vision"] = self.cast_rays(organism, eye)
        return out

    # ------------------------------------------------------------ actions
    def act(self, organism, channels: Dict[str, float], move, tick: int) -> None:
        """Physical effects of the extra output channels (no meaning used)."""
        env = self.env
        topo = env.topology
        thr = float(self.cfg["sl_action_threshold"])

        def chan(name):
            try:
                return float(channels.get(name, 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        if move[0] or move[1]:
            organism.sl_facing = math.atan2(move[1], move[0])
        turn = chan("turn")
        if abs(turn) > thr:
            organism.sl_facing = (float(getattr(organism, "sl_facing", 0.0)) + (math.pi / 4.0) * (1 if turn > 0 else -1)) % (2 * math.pi)
            self._count("turn")
        here = (organism.x, organism.y)
        fx, fy = self.facing_vector(float(getattr(organism, "sl_facing", 0.0)))
        front = topo.step(here[0], here[1], fx, fy)[:2] if (fx or fy) else here
        carry = getattr(organism, "sl_carry", None)
        if self.cfg["sl_world_interaction"]:
            if chan("grab") > thr and carry is None:
                if here in self.seeds:
                    self.seeds[here] -= 1
                    if self.seeds[here] <= 0:
                        del self.seeds[here]
                    organism.sl_carry = "seed"
                    self._count("grab_seed")
                elif env.objects.get(front) in BLOCK_KINDS:
                    organism.sl_carry = env.objects.pop(front)
                    self._count("grab_block")
            elif chan("place") > thr and carry is not None:
                if carry == "seed":
                    if here not in self.plants:
                        code = env.terrain_code(here) if getattr(env, "terrain", None) else 0
                        if code in (TERRAIN_BARREN, TERRAIN_HAZARD):
                            delay = None
                        elif code == TERRAIN_FERTILE:
                            delay = int(self.cfg["sl_plant_delay_fertile"])
                        else:
                            delay = int(self.cfg["sl_plant_delay_plain"])
                        if delay is not None:
                            self.plants[here] = {"planted": int(tick), "ready": int(tick) + delay}
                        organism.sl_carry = None
                        self._count("plant")
                elif front != here and front not in env.objects and front not in self.threat_cells():
                    env.objects[front] = carry
                    organism.sl_carry = None
                    self._count("build")
        for name in SOUNDS:
            if chan(name) > thr:
                organism.energy -= float(self.cfg["sl_sound_cost"])
                entry = {"tick": int(tick), "kind": name, "x": organism.x, "y": organism.y}
                self.sound_log.append(entry)
                if len(self.sound_log) > 200:
                    del self.sound_log[:-200]
                self._count(name)

    # -------------------------------------------------------------- tick
    def tick(self, tick: int, organism=None) -> float:
        """Advance plants, seeds and threat agents. Returns threat drain applied."""
        env, rng = self.env, self.rng
        topo = env.topology
        for cell, plant in list(self.plants.items()):
            if tick >= plant["ready"]:
                amount = float(self.cfg["sl_plant_food"])
                env.add_resource(cell, amount, kind="rich")
                for dx, dy in _DIRS4:
                    n = topo.step(cell[0], cell[1], dx, dy)[:2]
                    if not self.is_block(n):
                        env.add_resource(n, amount / 2.0, kind="rich")
                del self.plants[cell]
                self._count("plant_grown")
        if self.cfg["sl_world_interaction"] and tick % max(1, int(self.cfg["sl_seed_respawn_interval"])) == 0:
            cell = (rng.randint(0, env.width - 1), rng.randint(0, env.height - 1))
            if cell not in env.objects:
                self.seeds[cell] = self.seeds.get(cell, 0) + 1
        drain = 0.0
        if tick % max(1, int(self.cfg["sl_threat_move_every"])) == 0:
            for t in self.threats:
                step = (rng.choice((-1, 0, 1)), rng.choice((-1, 0, 1)))
                if organism is not None and organism.alive:
                    d = topo.distance((t["x"], t["y"]), (organism.x, organism.y))
                    if d <= float(self.cfg["sl_threat_radius"]) and rng.random() < float(self.cfg["sl_threat_approach"]):
                        sx, sy = topo.direction(t["x"], t["y"], organism.x, organism.y)
                        step = (int(sx), int(sy))
                nx, ny, _hit = topo.step(t["x"], t["y"], step[0], step[1])
                if not self.is_block((nx, ny)):
                    t["x"], t["y"] = nx, ny
        if organism is not None and organism.alive:
            here = (organism.x, organism.y)
            for t in self.threats:
                if topo.manhattan(here, (t["x"], t["y"])) <= 1:
                    if self.enclosed(here):
                        self._count("shelter_blocked_threat")
                        continue
                    drain += float(self.cfg["sl_threat_drain"])
            if drain:
                organism.energy -= drain
                organism.sl_threat_hits = int(getattr(organism, "sl_threat_hits", 0) or 0) + 1
                self._count("threat_contact")
            if self.enclosed(here):
                self._count("enclosed_ticks")
        return drain

    # ----------------------------------------------------------- persist
    def to_dict(self) -> Dict[str, Any]:
        return {
            "seeds": {"%d,%d" % k: v for k, v in self.seeds.items()},
            "plants": {"%d,%d" % k: dict(v) for k, v in self.plants.items()},
            "threats": [dict(t) for t in self.threats],
            "presence": list(self.presence) if self.presence else None,
            "counters": dict(self.counters),
            "cfg": dict(self.cfg),
        }

    def load(self, data: Dict[str, Any]) -> None:
        data = data or {}

        def cells(d):
            out = {}
            for key, value in (d or {}).items():
                a, b = key.split(",")
                out[(int(a), int(b))] = value
            return out

        self.seeds = cells(data.get("seeds"))
        self.plants = {k: dict(v) for k, v in cells(data.get("plants")).items()}
        self.threats = [dict(t) for t in data.get("threats") or []]
        p = data.get("presence")
        self.presence = (int(p[0]), int(p[1])) if p else None
        self.counters = dict(data.get("counters") or {})
        self.cfg.update(data.get("cfg") or {})
        self.env.shelter_check = self.enclosed
