"""Digital organism.

The organism owns its sensory/motor body and metabolic bookkeeping; cognition
is a black box behind :class:`cognition.contract.CognitiveArchitecture`. The
body never inspects the architecture's internals, so an organism with nodes,
rules, states or nothing at all is equally legal.
"""

import uuid

from cognition.contract import Action, Limits
from cognition.memory import MemorySystem
from cognition.registry import architecture_from_dict, create_default
from cognition.species import species_signature as compute_species_signature
from cognition.versioning import ArchitectureHistory
from core.sandbox import Sandbox
from world.physics import Physics


class Organism:
    HISTORY_LIMIT = 100
    SENSOR_NAMES = (
        "nearest_resource_dist",
        "energy",
        "energy_ratio",
        "age",
        "generation",
        "x",
        "y",
        "nearest_dx",
        "nearest_dy",
        "nearby_resources",
        "nearby_amount",
        "resource_here",
        "mem_predicted_delta",
        "mem_confidence",
        "mem_visits_here",
        "mem_last_ate",
        "time_phase",
        "object_here",
        "object_switch",
        # v0.12 communication / social (physics only; no fitness)
        "nearby_organisms",
        "nearest_organism_dist",
        "nearest_organism_dx",
        "nearest_organism_dy",
        "signal_value",
        "signal_strength",
        "signal_dx",
        "signal_dy",
        "signal_dist",
        "signal_here",
        "signal_here_value",
        "human_value",
        "human_strength",
        "human_dx",
        "human_dy",
        "human_dist",
        "human_broadcast",
        "human_broadcast_strength",
        # v0.13 rich world
        "terrain_fertile",
        "terrain_barren",
        "terrain_hazard",
        "hazard_here",
        "day_phase",
        "night",
        "storm",
        "food_near_food",
        "food_near_rich",
        "food_near_toxic",
        "resource_kind_food",
        "resource_kind_rich",
        "resource_kind_toxic",
        "neighbor_energy_delta",
        # v0.15 prediction / marks / carry / teach
        "pred_err_energy",
        "pred_err_food",
        "mark_value",
        "mark_strength",
        "mark_dx",
        "mark_dy",
        "mark_dist",
        "mark_here",
        "mark_here_value",
        "carrying",
        "teach_in",
    )

    def __init__(
        self,
        x=0,
        y=0,
        energy=100,
        generation=1,
        parent_id=None,
        architecture=None,
        limits=None,
        metabolic_cost=2,
        energy_per_resource=3,
        architecture_history_limit=8,
        parents=None,
        arch_origin=None,
        tick=0,
        memory=None,
        memory_working=8,
        memory_episodes=64,
        memory_archive=32,
    ):
        self.id = str(uuid.uuid4())[:8]
        self.x = int(x)
        self.y = int(y)
        self.energy = energy
        self.age = 0
        self.generation = generation
        self.parents = [
            str(item)
            for item in (parents if parents is not None else ([parent_id] if parent_id else []))
            if item
        ]
        self.parent_id = parent_id if parent_id is not None else (self.parents[0] if self.parents else None)
        self.arch_origin = dict(
            arch_origin
            or {"origin": "created", "parents": list(self.parents), "tick": int(tick)}
        )
        self.alive = True
        self.carrying_amount = 0.0
        self.carrying_kind = None
        self.teach_inbox = 0.0
        self.last_body_events = []

        self.limits = limits or Limits()
        if architecture is None:
            architecture = create_default(limits=self.limits)
        architecture.bind_limits(self.limits)
        self.cognition = architecture

        self.start_energy = max(1.0, float(energy))
        self.metabolic_cost = int(metabolic_cost)
        self.energy_per_resource = int(energy_per_resource)

        self.memory_store = {}
        self.memory = memory or MemorySystem(
            working_capacity=memory_working,
            episodic_capacity=memory_episodes,
            archive_capacity=memory_archive,
        )
        self.history = []
        # v0.9 evolution state: heritable mutation rate (None = use the world law)
        # and lifetime bookkeeping used as a survival-independent fitness.
        self.mutation_rate = None
        self.energy_gained = 0.0
        self.offspring = 0
        self.mutation_log = []
        self.last_action = None
        self.last_learning_error = None
        self.arch_history = ArchitectureHistory(limit=architecture_history_limit)
        self.arch_history.record(self.cognition, reason="birth", generation=self.generation)

    # ------------------------------------------------------------------ body
    @property
    def arch_type(self):
        return getattr(self.cognition, "arch_type", "unknown")

    @property
    def species_signature(self):
        return compute_species_signature(self.cognition)

    def _sense(self, environment):
        """Numeric observation handed to whatever architecture is installed."""
        radius = 5
        nearby = environment.get_nearby_resources((self.x, self.y), radius=radius)
        topo = getattr(environment, "topology", None)
        nearest_pos = None
        nearest_dist = 999.0
        for position in nearby:
            if topo is not None:
                distance = topo.distance((self.x, self.y), position)
            else:
                distance = Physics.distance((self.x, self.y), position)
            if distance < nearest_dist:
                nearest_dist = distance
                nearest_pos = position

        dx = dy = 0.0
        if nearest_pos is not None and nearest_dist > 0:
            if topo is not None:
                dx, dy = topo.direction(self.x, self.y, nearest_pos[0], nearest_pos[1])
            else:
                dx = (nearest_pos[0] - self.x) / max(1.0, abs(nearest_pos[0] - self.x))
                dy = (nearest_pos[1] - self.y) / max(1.0, abs(nearest_pos[1] - self.y))

        here = (self.x, self.y)
        # v0.12: neighbours (other living organisms the world published this tick)
        # v0.16: wrap-aware, read from the per-cell index when the world has one
        near_count = 0
        near_dist = 999.0
        near_dx = near_dy = 0.0
        near_id = None
        sense_radius = float(getattr(environment, "social_radius", 5) or 5)
        for ox, oy, oid, distance in self._neighbors_within(environment, sense_radius):
            near_count += 1
            if distance < near_dist:
                near_dist = distance
                near_id = oid
                if distance > 0:
                    if topo is not None:
                        near_dx, near_dy = topo.direction(self.x, self.y, ox, oy)
                    else:
                        near_dx = (ox - self.x) / max(1.0, abs(ox - self.x))
                        near_dy = (oy - self.y) / max(1.0, abs(oy - self.y))
                else:
                    near_dx = near_dy = 0.0

        signal_sensors = {}
        signals = getattr(environment, "signals", None)
        if signals is not None:
            signal_sensors = signals.sense_at(self.x, self.y, radius=sense_radius)

        sensors = {
            "nearest_resource_dist": float(nearest_dist),
            "energy": float(self.energy),
            "energy_ratio": float(self.energy) / self.start_energy,
            "age": float(self.age),
            "generation": float(self.generation),
            "x": float(self.x),
            "y": float(self.y),
            "nearest_dx": float(dx),
            "nearest_dy": float(dy),
            "nearby_resources": float(len(nearby)),
            "nearby_amount": float(sum(nearby.values())),
            "resource_here": 1.0 if here in environment.resources else 0.0,
            "time_phase": float(self.age % 2),
            "object_here": 1.0 if environment.object_at(here) else 0.0,
            "object_switch": 1.0 if environment.object_at(here) == "switch" else 0.0,
            "nearby_organisms": float(near_count),
            "nearest_organism_dist": float(near_dist),
            "nearest_organism_dx": float(near_dx),
            "nearest_organism_dy": float(near_dy),
            "signal_value": float(signal_sensors.get("signal_value", 0.0)),
            "signal_strength": float(signal_sensors.get("signal_strength", 0.0)),
            "signal_dx": float(signal_sensors.get("signal_dx", 0.0)),
            "signal_dy": float(signal_sensors.get("signal_dy", 0.0)),
            "signal_dist": float(signal_sensors.get("signal_dist", 1.0)),
            "signal_here": float(signal_sensors.get("signal_here", 0.0)),
            "signal_here_value": float(signal_sensors.get("signal_here_value", 0.0)),
            "human_value": float(signal_sensors.get("human_value", 0.0)),
            "human_strength": float(signal_sensors.get("human_strength", 0.0)),
            "human_dx": float(signal_sensors.get("human_dx", 0.0)),
            "human_dy": float(signal_sensors.get("human_dy", 0.0)),
            "human_dist": float(signal_sensors.get("human_dist", 1.0)),
            "human_broadcast": float(signal_sensors.get("human_broadcast", 0.0)),
            "human_broadcast_strength": float(signal_sensors.get("human_broadcast_strength", 0.0)),
        }
        # v0.13 rich-world channels (0 when rich_world is off)
        terrain_name = "plain"
        if hasattr(environment, "terrain_name"):
            terrain_name = environment.terrain_name(here)
        sensors["terrain_fertile"] = 1.0 if terrain_name == "fertile" else 0.0
        sensors["terrain_barren"] = 1.0 if terrain_name == "barren" else 0.0
        sensors["terrain_hazard"] = 1.0 if terrain_name == "hazard" else 0.0
        sensors["hazard_here"] = float(getattr(environment, "local_drain", lambda *_: 0.0)(here))
        phase = float(environment.day_phase()) if hasattr(environment, "day_phase") else float(self.age % 2)
        sensors["day_phase"] = phase
        sensors["night"] = 1.0 if getattr(environment, "is_night", lambda: False)() else 0.0
        sensors["storm"] = 1.0 if getattr(environment, "storm_active", lambda: False)() else 0.0
        by_kind = {"food": 0.0, "rich": 0.0, "toxic": 0.0}
        if hasattr(environment, "get_nearby_resources_by_kind"):
            by_kind.update(environment.get_nearby_resources_by_kind(here, radius=sense_radius))
        sensors["food_near_food"] = float(by_kind.get("food", 0.0)) / 50.0
        sensors["food_near_rich"] = float(by_kind.get("rich", 0.0)) / 50.0
        sensors["food_near_toxic"] = float(by_kind.get("toxic", 0.0)) / 50.0
        kind_here = environment.resource_kind_at(here) if hasattr(environment, "resource_kind_at") else None
        sensors["resource_kind_food"] = 1.0 if kind_here == "food" else 0.0
        sensors["resource_kind_rich"] = 1.0 if kind_here == "rich" else 0.0
        sensors["resource_kind_toxic"] = 1.0 if kind_here == "toxic" else 0.0
        # nearest neighbour energy difference (positive => neighbour richer)
        neighbor_delta = 0.0
        energies = getattr(environment, "organism_energies", None) or {}
        if near_id is not None:
            other_e = float(energies.get(near_id, self.energy))
            neighbor_delta = (other_e - float(self.energy)) / max(1.0, self.start_energy)
        sensors["neighbor_energy_delta"] = max(-3.0, min(3.0, neighbor_delta))
        # day/night visibility: at night signals feel weaker (physics of the medium)
        if sensors["night"] > 0 and hasattr(environment, "night_intensity"):
            dim = 1.0 - 0.5 * float(environment.night_intensity())
            for key in ("signal_strength", "signal_here", "human_strength", "human_broadcast_strength"):
                sensors[key] = float(sensors.get(key, 0.0)) * dim
        # v0.15 ground marks
        mark_sensors = {
            "mark_value": 0.0, "mark_strength": 0.0, "mark_dx": 0.0, "mark_dy": 0.0,
            "mark_dist": 1.0, "mark_here": 0.0, "mark_here_value": 0.0,
        }
        traces = getattr(environment, "traces", None)
        if traces is not None:
            mark_sensors = traces.sense_at(self.x, self.y, radius=sense_radius)
        sensors.update(mark_sensors)
        sensors["carrying"] = 1.0 if float(getattr(self, "carrying_amount", 0.0) or 0.0) > 0 else 0.0
        sensors["teach_in"] = float(getattr(self, "teach_inbox", 0.0) or 0.0)
        sensors["world_width"] = float(getattr(environment, "width", 50) or 50)
        sensors["world_height"] = float(getattr(environment, "height", 50) or 50)
        # prediction errors filled by open_net.observe; placeholders for other brains
        sensors.setdefault("pred_err_energy", 0.0)
        sensors.setdefault("pred_err_food", 0.0)
        # v0.17: a world may add raw extra channels (single_learner only)
        extra = getattr(environment, "extra_sensors", None)
        if callable(extra):
            sensors.update(extra(self))
        return sensors

    def perceive_and_act(self, environment):
        """One full perception -> decision -> action -> learning cycle."""
        if not self.alive:
            return "dead"

        sensors = self._sense(environment)
        prediction = self.memory.predict(sensors)
        sensors.update(
            {
                "mem_predicted_delta": prediction.get("expected_energy_delta", 0.0),
                "mem_confidence": prediction.get("confidence", 0.0),
                "mem_visits_here": float(self.memory.visit_count(self.x, self.y)),
                "mem_last_ate": 1.0 if self.memory.last_result == "ate" else 0.0,
            }
        )
        self.memory.record_visit(self.x, self.y)

        self.cognition.observe(sensors)
        # teach_in is a one-tick physical write; clear after observe so it does not stick
        self.teach_inbox = 0.0
        action = self.cognition.decide()
        self.last_action = action
        # v0.16 observation-only snapshot (signal-response stats); never read by selection
        self.obs_prev_move = getattr(self, "obs_move", None)
        self.obs_move = (0, 0) if action.rest else (int(action.move[0]), int(action.move[1]))
        self.obs_signal = float(sensors.get("signal_strength", 0.0) or 0.0)
        self.obs_human = float(sensors.get("human_strength", 0.0) or 0.0)

        energy_before = self.energy
        result = self.apply_action(action, environment)
        energy_delta = self.energy - energy_before
        prediction_error = energy_delta - float(prediction.get("expected_energy_delta", 0.0))
        self.memory.remember(
            sensors,
            action,
            result,
            energy_delta,
            prediction_error=prediction_error,
            tick=self.age,
        )

        experience = {
            "sensors": sensors,
            "move": action.move,
            "rest": action.rest,
            "result": result,
            "energy_delta": energy_delta,
            "prediction_error": prediction_error,
            "memory": self.memory.stats(),
            "age": self.age,
            "alive": self.alive,
        }
        _learned, error = Sandbox.execute_safely(self.cognition.learn, experience)
        if error:
            self.last_learning_error = Sandbox.summarise_error(error)

        self.history.append((self.age, result))
        if len(self.history) > self.HISTORY_LIMIT:
            del self.history[: len(self.history) - self.HISTORY_LIMIT]
        return result

    def _note_body(self, environment, kind):
        events = getattr(self, "last_body_events", None)
        if events is None:
            self.last_body_events = []
            events = self.last_body_events
        events.append(kind)
        self.last_body_events = events[-12:]
        counts = getattr(environment, "action_counts", None)
        if isinstance(counts, dict):
            counts[kind] = int(counts.get(kind, 0) or 0) + 1

    def _neighbors_within(self, environment, radius):
        """Yield (x, y, id, distance) of other published organisms within radius."""
        topo = getattr(environment, "topology", None)
        cells = getattr(environment, "organism_cells", None)
        me = self.id
        if topo is not None and isinstance(cells, dict):
            for cell, dist in topo.cells_within(self.x, self.y, radius):
                ids = cells.get(cell)
                if not ids:
                    continue
                for oid in ids:
                    if oid != me:
                        yield cell[0], cell[1], oid, dist
            return
        positions = getattr(environment, "organism_positions", None) or ()
        for ox, oy, oid in positions:
            if oid == me:
                continue
            if topo is not None:
                dist = topo.distance((self.x, self.y), (ox, oy))
            else:
                dist = Physics.distance((self.x, self.y), (ox, oy))
            if dist <= radius:
                yield ox, oy, oid, dist

    def _find_adjacent_neighbor(self, environment):
        best = None
        best_dist = 1e9
        for ox, oy, oid, dist in self._neighbors_within(environment, 1.01):
            if dist < best_dist:
                best_dist = dist
                best = (ox, oy, oid, dist)
        return best

    def _lookup_organism(self, environment, oid):
        registry = getattr(environment, "organism_by_id", None) or {}
        return registry.get(oid)

    def apply_action(self, action, environment):
        """Apply the contract action to the world. Metabolism is body-level."""
        self.age += 1
        metabolic = float(self.metabolic_cost)
        if hasattr(environment, "night_intensity") and getattr(environment, "rich_world", False):
            metabolic += float(getattr(environment, "night_metabolism_bonus", 0.0) or 0.0) * float(environment.night_intensity())
        self.energy -= metabolic

        blocked = False
        if not action.rest:
            move_x, move_y = int(action.move[0]), int(action.move[1])
            topo = getattr(environment, "topology", None)
            if topo is not None:
                tx, ty, edge_hit = topo.step(self.x, self.y, move_x, move_y)
            else:
                tx, ty = Physics.clamp_position((self.x + move_x, self.y + move_y), environment.width, environment.height)
                edge_hit = (tx, ty) != (self.x + move_x, self.y + move_y)
            target = (tx, ty)
            stats = getattr(environment, "move_stats", None)
            if move_x or move_y:
                if isinstance(stats, dict):
                    stats["attempted"] = stats.get("attempted", 0) + 1
                    if edge_hit:
                        stats["edge_hit"] = stats.get("edge_hit", 0) + 1
                self.edge_hits = int(getattr(self, "edge_hits", 0) or 0) + (1 if edge_hit else 0)
            if environment.is_blocked(target):
                blocked = True
                if isinstance(stats, dict) and (move_x or move_y):
                    stats["blocked"] = stats.get("blocked", 0) + 1
            else:
                if isinstance(stats, dict) and target != (self.x, self.y):
                    stats["moved"] = stats.get("moved", 0) + 1
                self.x, self.y = target

        here = (self.x, self.y)
        if hasattr(environment, "local_drain"):
            self.energy -= float(environment.local_drain(here))
        if environment.object_at(here) == "switch":
            environment.activate_switch(here, self.age)
        emitted = False
        channels = getattr(action, "channel_values", None) or {}
        try:
            emit_value = float(channels.get("emit", 0.0) or 0.0)
        except (TypeError, ValueError):
            emit_value = 0.0
        emit_threshold = float(getattr(environment, "signal_emit_threshold", 0.33) or 0.33)
        if emit_value > emit_threshold and getattr(environment, "signals", None) is not None:
            cost = float(getattr(environment, "signal_emit_cost", 0.5) or 0.0)
            if cost > 0:
                self.energy -= cost
            color = None
            species = None
            meta = getattr(environment, "signal_emit_meta", None)
            if callable(meta):
                try:
                    color, species = meta(self)
                except Exception:  # noqa: BLE001 - emitter metadata must never kill the body
                    color, species = None, None
            environment.signals.emit(
                self.x,
                self.y,
                emit_value,
                tick=int(getattr(environment, "current_tick", self.age) or self.age),
                source_id=self.id,
                kind="organism",
                duration=getattr(environment, "signal_duration", None),
                color=color,
                species=species,
            )
            emitted = True
            self._note_body(environment, "emit")
            self.memory_store["last_emit_age"] = self.age
            self.memory_store["last_emit_value"] = emit_value

        # v0.15 richer body channels (physics only; thresholds from environment)
        body_threshold = float(getattr(environment, "body_action_threshold", 0.5) or 0.5)
        tick_now = int(getattr(environment, "current_tick", self.age) or self.age)
        did_body = None

        def _chan(name):
            try:
                return float(channels.get(name, 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        # mark / pheromone deposit
        if _chan("mark") > body_threshold and getattr(environment, "traces", None) is not None:
            cost = float(getattr(environment, "mark_cost", 0.4) or 0.0)
            if cost > 0:
                self.energy -= cost
            environment.traces.deposit(self.x, self.y, _chan("mark"), tick=tick_now, source_id=self.id)
            self._note_body(environment, "mark")
            did_body = did_body or "marked"

        # push adjacent neighbour
        if _chan("push") > body_threshold:
            neighbor = self._find_adjacent_neighbor(environment)
            if neighbor is not None:
                ox, oy, oid, _dist = neighbor
                other = self._lookup_organism(environment, oid)
                if other is not None and getattr(other, "alive", False):
                    cost = float(getattr(environment, "push_cost", 0.6) or 0.0)
                    if cost > 0:
                        self.energy -= cost
                    # displace away from pusher (or along mover intent)
                    topo = getattr(environment, "topology", None)
                    if topo is not None:
                        fdx, fdy = topo.direction(self.x, self.y, ox, oy)
                        dx, dy = int(fdx), int(fdy)
                    else:
                        dx = 0 if ox == self.x else (1 if ox > self.x else -1)
                        dy = 0 if oy == self.y else (1 if oy > self.y else -1)
                    if action.move[0] or action.move[1]:
                        dx, dy = int(action.move[0]), int(action.move[1])
                    if topo is not None:
                        tx, ty, _hit = topo.step(other.x, other.y, dx, dy)
                        target = (tx, ty)
                    else:
                        target = Physics.clamp_position((other.x + dx, other.y + dy), environment.width, environment.height)
                    if not environment.is_blocked(target):
                        other.x, other.y = target
                        # slight energy jostle (momentum cost on target too)
                        other.energy -= float(getattr(environment, "push_target_cost", 0.2) or 0.0)
                    self._note_body(environment, "push")
                    did_body = did_body or "pushed"

        # pickup one resource bundle
        if _chan("pickup") > body_threshold and float(getattr(self, "carrying_amount", 0.0) or 0.0) <= 0:
            if here in environment.resources:
                cost = float(getattr(environment, "pickup_cost", 0.3) or 0.0)
                if cost > 0:
                    self.energy -= cost
                available = environment.resources[here]
                taken = min(10, available)
                kind = environment.resource_kind_at(here) if hasattr(environment, "resource_kind_at") else "food"
                environment.remove_resource(here, taken)
                self.carrying_amount = float(taken)
                self.carrying_kind = kind
                self._note_body(environment, "pickup")
                did_body = "picked"

        # drop carried resource
        if _chan("drop") > body_threshold and float(getattr(self, "carrying_amount", 0.0) or 0.0) > 0:
            amount = float(self.carrying_amount)
            kind = self.carrying_kind or "food"
            if hasattr(environment, "add_resource"):
                environment.add_resource(here, amount, kind=kind)
            else:
                environment.resources[here] = environment.resources.get(here, 0) + amount
            self.carrying_amount = 0.0
            self.carrying_kind = None
            self._note_body(environment, "drop")
            did_body = did_body or "dropped"

        # v0.17: extra physical channels of the world (single_learner only)
        extra_act = getattr(environment, "extra_actions", None)
        if callable(extra_act):
            extra_act(self, channels, action.move)

        # share energy with adjacent neighbour (symmetric capability; either side may give)
        if _chan("share") > body_threshold:
            neighbor = self._find_adjacent_neighbor(environment)
            if neighbor is not None:
                _ox, _oy, oid, _d = neighbor
                other = self._lookup_organism(environment, oid)
                amount = float(getattr(environment, "share_energy_amount", 3.0) or 3.0)
                fee = float(getattr(environment, "share_cost", 0.2) or 0.0)
                if other is not None and getattr(other, "alive", False) and self.energy > amount + fee + 1.0:
                    self.energy -= (amount + fee)
                    other.energy += amount
                    self._note_body(environment, "share")
                    did_body = did_body or "shared"

        # teach: write a value into neighbour sensors/STM (energy-cost physical channel)
        if _chan("teach") > body_threshold:
            neighbor = self._find_adjacent_neighbor(environment)
            if neighbor is not None:
                _ox, _oy, oid, _d = neighbor
                other = self._lookup_organism(environment, oid)
                cost = float(getattr(environment, "teach_cost", 0.5) or 0.0)
                if other is not None and getattr(other, "alive", False) and self.energy > cost + 1.0:
                    if cost > 0:
                        self.energy -= cost
                    value = max(-1.0, min(1.0, _chan("teach")))
                    other.teach_inbox = value
                    # if neighbour has STM slots, blend into s0 as physical write
                    brain = getattr(other, "cognition", None)
                    if brain is not None and getattr(brain, "stm_size", 0) > 0:
                        sid = "s0"
                        if sid in getattr(brain, "stm_values", {}):
                            old = float(brain.stm_values.get(sid, 0.0))
                            brain.stm_values[sid] = 0.7 * old + 0.3 * value
                    self._note_body(environment, "teach")
                    did_body = did_body or "taught"


        # auto-eat ground resources unless we just picked them up this tick
        if here in environment.resources and did_body != "picked":
            available = environment.resources[here]
            collected = min(15, available)
            if hasattr(environment, "energy_for_resource"):
                gained = environment.energy_for_resource(here, collected, fallback_per_unit=self.energy_per_resource)
            else:
                gained = collected * self.energy_per_resource
            environment.remove_resource(here, collected)
            self.energy += gained
            if gained > 0:
                self.energy_gained += gained
            self.memory_store["last_fed_age"] = self.age
            self.memory_store["last_food_kind"] = (
                environment.resource_kind_at(here) if hasattr(environment, "resource_kind_at") else "food"
            )
            result = "ate"
        elif did_body:
            result = did_body
        elif emitted:
            result = "emitted"
        elif action.rest:
            result = "rested"
        elif blocked:
            result = "blocked"
        else:
            result = "moved"

        if self.energy <= 0:
            self.alive = False
            result = "died"
        return result

    def execute_action(self, dx, dy, action_val=0.0, environment=None):
        """v0.1 compatibility wrapper around :meth:`apply_action`."""
        return self.apply_action(Action((dx, dy)), environment)

    # ------------------------------------------------------------ cognition
    def replace_architecture(self, architecture, reason="replaced"):
        architecture.bind_limits(self.limits)
        self.cognition = architecture
        self.arch_history.record(architecture, reason=reason, generation=self.generation)
        return self.cognition

    def revert_architecture(self, version):
        """Restore this organism's own architecture as it was at ``version``."""
        architecture = self.arch_history.revert(version, limits=self.limits)
        architecture.bind_limits(self.limits)
        self.cognition = architecture
        self.arch_history.record(architecture, reason="revert_to_%s" % version, generation=self.generation)
        return self.cognition

    def architecture_summary(self):
        summary = dict(self.cognition.describe())
        summary["organism_id"] = self.id
        summary["generation"] = self.generation
        summary["arch_type"] = self.arch_type
        summary["history_versions"] = [entry["version"] for entry in self.arch_history.versions()]
        return summary

    # ------------------------------------------------------------- persist
    def to_dict(self):
        return {
            "id": self.id,
            "x": self.x,
            "y": self.y,
            "energy": self.energy,
            "age": self.age,
            "generation": self.generation,
            "parent_id": self.parent_id,
            "alive": self.alive,
            "cognition": self.cognition.to_dict(),
            "arch_type": self.arch_type,
            "parents": list(self.parents),
            "arch_origin": dict(self.arch_origin),
            "species": self.species_signature,
            "arch_history": self.arch_history.to_dict(),
            "memory_store": self.memory_store,
            "carrying_amount": float(getattr(self, "carrying_amount", 0.0) or 0.0),
            "carrying_kind": getattr(self, "carrying_kind", None),
            "history": self.history,
            "mutation_log": self.mutation_log[-10:],
            "memory": self.memory.to_dict(),
            "metabolic_cost": self.metabolic_cost,
            "energy_per_resource": self.energy_per_resource,
            "start_energy": self.start_energy,
            "mutation_rate": self.mutation_rate,
            "energy_gained": self.energy_gained,
            "offspring": self.offspring,
        }

    @classmethod
    def from_dict(cls, data, limits=None):
        data = data or {}
        architecture = architecture_from_dict(data.get("cognition") or {}, limits=limits)
        try:
            energy = float(data.get("energy", 100))
        except (TypeError, ValueError):
            energy = 100.0
        organism = cls(
            x=data.get("x", 0),
            y=data.get("y", 0),
            energy=energy,
            generation=data.get("generation", 1),
            parent_id=data.get("parent_id"),
            architecture=architecture,
            limits=limits,
            metabolic_cost=data.get("metabolic_cost", 2),
            energy_per_resource=data.get("energy_per_resource", 3),
            parents=data.get("parents"),
            arch_origin=data.get("arch_origin"),
            memory=MemorySystem.from_dict(data.get("memory")) if isinstance(data.get("memory"), dict) else None,
        )
        organism.id = str(data.get("id", organism.id))
        try:
            organism.age = int(data.get("age", 0))
        except (TypeError, ValueError):
            organism.age = 0
        organism.alive = bool(data.get("alive", True))
        memory = data.get("memory_store")
        organism.memory_store = dict(memory) if isinstance(memory, dict) else {}
        try:
            organism.carrying_amount = float(data.get("carrying_amount", 0.0) or 0.0)
        except (TypeError, ValueError):
            organism.carrying_amount = 0.0
        organism.carrying_kind = data.get("carrying_kind")
        organism.teach_inbox = 0.0
        history = data.get("history")
        organism.history = list(history) if isinstance(history, list) else []
        if isinstance(data.get("arch_history"), dict):
            organism.arch_history = ArchitectureHistory.from_dict(data["arch_history"])
        mutation_log = data.get("mutation_log")
        organism.mutation_log = list(mutation_log) if isinstance(mutation_log, list) else []
        try:
            organism.start_energy = max(1.0, float(data.get("start_energy", energy)))
        except (TypeError, ValueError):
            organism.start_energy = max(1.0, energy)
        try:
            rate = data.get("mutation_rate")
            organism.mutation_rate = None if rate is None else float(rate)
            organism.energy_gained = float(data.get("energy_gained", 0.0) or 0.0)
            organism.offspring = int(data.get("offspring", 0) or 0)
        except (TypeError, ValueError):
            organism.mutation_rate, organism.energy_gained, organism.offspring = None, 0.0, 0
        return organism
