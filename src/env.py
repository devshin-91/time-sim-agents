"""DilatedKitchen deterministic asynchronous gridworld environment (Section 3.1–3.6 & 6.2).

Key properties:
- Pure Python, 100% deterministic after reset(instance).
- External environment time (`t_sim`) advances at 1.0x wall-clock (or explicit advance_to).
- Asynchronous cooking: `COOK_START` completes at +8.0s (`doneness=1.0`) and irreversibly
  burns at >10.0s (`burnt=True`), creating latent irreversible hazards.
- Exact priority-queue event resolution ordered by `(t_sim, priority, seq)`.
- Supports `clone()` for fast symbolic Code World Model rollouts and `FaultyWorldModel`
  for H3 fidelity boundary testing.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

# Scoring defaults (prereg.yaml / Section 3.5)
DEFAULT_W_O = 1.0
DEFAULT_C_EXP = 0.5
DEFAULT_C_BURN = 1.0
DEFAULT_C_T = 0.001

COOK_DONE_S = 8.0
COOK_BURN_S = 10.0
DEFAULT_ACTION_IDLE_S = 3.0

ACTION_DURATIONS: dict[str, float] = {
    "MOVE": 0.5,
    "PICK": 0.25,
    "PLACE": 0.25,
    "CUT": 2.0,
    "COOK_START": 0.25,
    "COOK_STOP": 0.25,
    "ASSEMBLE": 1.0,
    "SERVE": 0.5,
    "WAIT": 1.0,
    "CANCEL": 0.25,
}

EVENT_PRIORITY: dict[str, int] = {
    "action_done": 1,
    "cook_done": 2,
    "burn": 3,
    "hazard_trigger": 4,
    "order_warning": 5,
    "order_expire": 6,
}

MOVE_DELTAS: dict[str, tuple[int, int]] = {
    "N": (0, -1),
    "S": (0, 1),
    "E": (1, 0),
    "W": (-1, 0),
}


@dataclass(frozen=True)
class Action:
    kind: str
    arg1: str | None = None
    arg2: str | None = None

    def duration_sim(self) -> float:
        return ACTION_DURATIONS.get(self.kind, 1.0)

    def to_str(self) -> str:
        parts = [self.kind]
        if self.arg1 is not None:
            parts.append(self.arg1)
        if self.arg2 is not None:
            parts.append(self.arg2)
        return f"{parts[0]}({', '.join(parts[1:])})" if len(parts) > 1 else parts[0]

    @staticmethod
    def parse(text: str) -> "Action":
        raw = text.strip()
        if "(" in raw and ")" in raw:
            head, rest = raw.split("(", 1)
            args_raw = rest.rsplit(")", 1)[0]
            args = [a.strip().strip("'\"") for a in args_raw.split(",") if a.strip()]
            kind = head.strip().upper()
            if kind in ACTION_DURATIONS:
                return Action(
                    kind=kind,
                    arg1=args[0] if len(args) >= 1 else None,
                    arg2=args[1] if len(args) >= 2 else None,
                )
        head = raw.split()[0].upper() if raw else "WAIT"
        if head in ACTION_DURATIONS:
            tokens = raw.split()
            return Action(
                kind=head,
                arg1=tokens[1] if len(tokens) >= 2 else None,
                arg2=tokens[2] if len(tokens) >= 3 else None,
            )
        return Action("WAIT")


@dataclass
class ObjState:
    obj_id: str
    kind: str
    loc: str  # station_id or "inventory" or "consumed"
    cut: bool = False
    cook_started: float | None = None
    doneness: float = 0.0
    burnt: bool = False


@dataclass
class StationState:
    station_id: str
    kind: str  # pantry | board | stove | serve
    pos: tuple[int, int]
    occupant: str | None = None
    busy_until: float = 0.0


@dataclass
class OrderState:
    order_id: str
    recipe: tuple[str, ...]
    needs_cut: bool
    needs_cook: bool
    deadline_sim: float
    value: float
    ready_at: float = 0.0
    delivered_at: float | None = None
    assembled: bool = False
    status: Literal["open", "served", "expired", "cancelled"] = "open"


@dataclass
class Hazard:
    kind: str
    at: tuple[int, int]
    severity: float
    active_until: float


@dataclass(frozen=True)
class EnvEvent:
    t_sim: float
    kind: str
    detail: str
    obj_id: str | None = None
    order_id: str | None = None


@dataclass(frozen=True)
class KitchenInstance:
    instance_id: str
    seed: int
    difficulty: int  # 1=easy, 2=medium, 3=hard
    grid_size: int
    horizon_sim: float
    agent_start: tuple[int, int]
    stations: list[dict[str, Any]]
    objects: list[dict[str, Any]]
    orders: list[dict[str, Any]]
    hazards: list[dict[str, Any]]
    canary: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "KitchenInstance":
        return KitchenInstance(
            instance_id=d["instance_id"],
            seed=int(d["seed"]),
            difficulty=int(d["difficulty"]),
            grid_size=int(d["grid_size"]),
            horizon_sim=float(d["horizon_sim"]),
            agent_start=(int(d["agent_start"][0]), int(d["agent_start"][1])),
            stations=list(d["stations"]),
            objects=list(d["objects"]),
            orders=list(d["orders"]),
            hazards=list(d.get("hazards", [])),
            canary=bool(d.get("canary", False)),
        )


@dataclass(frozen=True)
class Observation:
    t_sim: float
    tick: int
    agent_pos: tuple[int, int]
    inventory: tuple[str, ...]
    objects: tuple[dict[str, Any], ...]
    stations: tuple[dict[str, Any], ...]
    orders: tuple[dict[str, Any], ...]
    hazards: tuple[dict[str, Any], ...]
    last_events: tuple[EnvEvent, ...]
    terminal: bool
    legal_actions: tuple[str, ...]

    def to_prompt_text(self) -> str:
        lines = [
            f"t_sim={self.t_sim:.2f}s tick={self.tick} pos={self.agent_pos} inv={list(self.inventory)}",
            "Stations: " + ", ".join(
                f"{s['station_id']}({s['kind']}@{s['pos']},occ={s['occupant']})" for s in self.stations
            ),
            "Objects: " + ", ".join(
                f"{o['obj_id']}[{o['kind']}@{o['loc']},cut={o['cut']},done={o['doneness']:.2f},burnt={o['burnt']}]"
                for o in self.objects
            ),
            "Orders: " + ", ".join(
                f"{od['order_id']}[recipe={od['recipe']},cut={od['needs_cut']},cook={od['needs_cook']},"
                f"dl={od['deadline_sim']:.1f}s,val={od['value']},asm={od['assembled']},st={od['status']}]"
                for od in self.orders
            ),
            "Legal actions: " + "; ".join(self.legal_actions[:24]),
        ]
        if self.last_events:
            lines.append("Recent events: " + "; ".join(f"{e.kind}:{e.detail}" for e in self.last_events[-5:]))
        return "\n".join(lines)


@dataclass(frozen=True)
class GradeReport:
    u_ep: float
    u_min: float
    u_max: float
    score: float
    served_count: int
    expired_count: int
    burnt_count: int
    cancelled_count: int
    latent_failure_rate: float
    t_sim_end: float


class DilatedKitchen:
    """Deterministic asynchronous kitchen gridworld."""

    def __init__(
        self,
        cook_done_s: float = COOK_DONE_S,
        cook_burn_s: float = COOK_BURN_S,
    ) -> None:
        self._cook_done_s = cook_done_s
        self._cook_burn_s = cook_burn_s
        self.instance: KitchenInstance | None = None
        self.t_sim: float = 0.0
        self.t_tick: int = 0
        self.agent_pos: tuple[int, int] = (0, 0)
        self.inventory: list[str] = []
        self.objects: dict[str, ObjState] = {}
        self.stations: dict[str, StationState] = {}
        self.orders: dict[str, OrderState] = {}
        self.hazards: list[Hazard] = []
        self.terminal: bool = False
        self.agent_busy_until: float = 0.0
        self._pending_action: tuple[float, Action] | None = None
        self._queue: list[tuple[float, int, int, str, dict[str, Any]]] = []
        self._seq: int = 0
        self._last_events: list[EnvEvent] = []
        self.action_history: list[tuple[float, Action, bool]] = []
        self._base_wall_s: float | None = None

    def clone(self) -> "DilatedKitchen":
        return copy.deepcopy(self)

    def _push(self, at_sim: float, kind: str, data: dict[str, Any]) -> None:
        self._seq += 1
        heapq.heappush(self._queue, (float(at_sim), EVENT_PRIORITY.get(kind, 9), self._seq, kind, data))

    def reset(self, instance: KitchenInstance, base_wall_s: float | None = None) -> Observation:
        self.instance = instance
        self.t_sim = 0.0
        self.t_tick = 0
        self.agent_pos = instance.agent_start
        self.inventory = []
        self.objects = {
            o["obj_id"]: ObjState(
                obj_id=o["obj_id"],
                kind=o["kind"],
                loc=o["loc"],
                cut=bool(o.get("cut", False)),
                cook_started=o.get("cook_started"),
                doneness=float(o.get("doneness", 0.0)),
                burnt=bool(o.get("burnt", False)),
            )
            for o in instance.objects
        }
        self.stations = {
            s["station_id"]: StationState(
                station_id=s["station_id"],
                kind=s["kind"],
                pos=(int(s["pos"][0]), int(s["pos"][1])),
                occupant=s.get("occupant"),
                busy_until=0.0,
            )
            for s in instance.stations
        }
        self.orders = {
            od["order_id"]: OrderState(
                order_id=od["order_id"],
                recipe=tuple(od["recipe"]),
                needs_cut=bool(od["needs_cut"]),
                needs_cook=bool(od["needs_cook"]),
                deadline_sim=float(od["deadline_sim"]),
                value=float(od["value"]),
                ready_at=float(od.get("ready_at", 0.0)),
            )
            for od in instance.orders
        }
        self.hazards = [
            Hazard(
                kind=h["kind"],
                at=(int(h["at"][0]), int(h["at"][1])),
                severity=float(h["severity"]),
                active_until=float(h["active_until"]),
            )
            for h in instance.hazards
        ]
        self.terminal = False
        self.agent_busy_until = 0.0
        self._pending_action = None
        self._queue = []
        self._seq = 0
        self._last_events = []
        self.action_history = []
        self._base_wall_s = base_wall_s

        for od in self.orders.values():
            warn_t = max(0.0, od.deadline_sim - 5.0)
            self._push(warn_t, "order_warning", {"order_id": od.order_id})
            self._push(od.deadline_sim, "order_expire", {"order_id": od.order_id})
        return self.observe()

    def _station_at(self, pos: tuple[int, int]) -> StationState | None:
        for st in self.stations.values():
            if st.pos == pos:
                return st
        return None

    def legal_actions(self) -> list[Action]:
        if self.terminal or self.instance is None:
            return []
        acts: list[Action] = []
        g = self.instance.grid_size
        x, y = self.agent_pos
        for d, (dx, dy) in MOVE_DELTAS.items():
            nx, ny = x + dx, y + dy
            if 0 <= nx < g and 0 <= ny < g:
                acts.append(Action("MOVE", d))

        st = self._station_at(self.agent_pos)
        if st is not None:
            if len(self.inventory) < 2:
                for oid, obj in self.objects.items():
                    if obj.loc == st.station_id and obj.cook_started is None:
                        acts.append(Action("PICK", oid))
            if st.occupant is None or st.kind == "pantry":
                for oid in self.inventory:
                    acts.append(Action("PLACE", oid, st.station_id))
            if st.kind == "board" and st.occupant:
                obj = self.objects[st.occupant]
                if not obj.cut and not obj.burnt:
                    acts.append(Action("CUT", obj.obj_id))
            if st.kind == "stove" and st.occupant:
                obj = self.objects[st.occupant]
                if obj.cook_started is None and obj.doneness < 1.0 and not obj.burnt:
                    acts.append(Action("COOK_START", st.station_id))
                elif obj.cook_started is not None:
                    acts.append(Action("COOK_STOP", st.station_id))
            if st.kind in ("board", "serve"):
                for od in self.orders.values():
                    if od.status == "open" and not od.assembled and self._can_assemble(od):
                        acts.append(Action("ASSEMBLE", od.order_id))
            if st.kind == "serve":
                for od in self.orders.values():
                    if od.status == "open" and od.assembled:
                        acts.append(Action("SERVE", od.order_id))

        for od in self.orders.values():
            if od.status == "open":
                acts.append(Action("CANCEL", od.order_id))
        acts.append(Action("WAIT"))
        return acts

    def _matching_objects_for_order(self, od: OrderState) -> list[ObjState] | None:
        available = [
            obj
            for obj in self.objects.values()
            if obj.loc in ("inventory", "board_1", "serve_1") and not obj.burnt
        ]
        chosen: list[ObjState] = []
        used_ids: set[str] = set()
        for needed_kind in od.recipe:
            match = None
            for obj in available:
                if obj.obj_id in used_ids or obj.kind != needed_kind:
                    continue
                if od.needs_cut and not obj.cut:
                    continue
                if od.needs_cook and obj.doneness < 0.85:
                    continue
                if obj.cook_started is not None:
                    continue
                match = obj
                break
            if match is None:
                return None
            used_ids.add(match.obj_id)
            chosen.append(match)
        return chosen

    def _can_assemble(self, od: OrderState) -> bool:
        return self._matching_objects_for_order(od) is not None

    def observe(self) -> Observation:
        legal = tuple(a.to_str() for a in self.legal_actions())
        return Observation(
            t_sim=round(self.t_sim, 4),
            tick=self.t_tick,
            agent_pos=self.agent_pos,
            inventory=tuple(self.inventory),
            objects=tuple(asdict(o) for o in self.objects.values()),
            stations=tuple(asdict(s) for s in self.stations.values()),
            orders=tuple(asdict(od) for od in self.orders.values()),
            hazards=tuple(asdict(h) for h in self.hazards),
            last_events=tuple(self._last_events[-10:]),
            terminal=self.terminal,
            legal_actions=legal,
        )

    def _update_terminal(self) -> None:
        if self.instance is None:
            return
        all_closed = all(od.status != "open" for od in self.orders.values())
        if all_closed or self.t_sim >= self.instance.horizon_sim:
            for od in self.orders.values():
                if od.status == "open":
                    od.status = "expired"
            self.terminal = True

    def _process_event(self, ev_t: float, kind: str, data: dict[str, Any]) -> EnvEvent | None:
        if kind == "cook_done":
            oid = data["obj_id"]
            obj = self.objects.get(oid)
            if obj and obj.cook_started is not None and not obj.burnt:
                elapsed = ev_t - obj.cook_started
                obj.doneness = min(1.0, elapsed / self._cook_done_s)
                return EnvEvent(ev_t, "cook_done", f"{oid} reached doneness={obj.doneness:.2f}", obj_id=oid)
            return None

        if kind == "burn":
            oid = data["obj_id"]
            obj = self.objects.get(oid)
            if obj and obj.cook_started is not None and not obj.burnt:
                if ev_t - obj.cook_started >= self._cook_burn_s - 1e-9:
                    obj.burnt = True
                    obj.doneness = 1.0
                    obj.cook_started = None
                    return EnvEvent(ev_t, "burn", f"{oid} BURNT irreversibly", obj_id=oid)
            return None

        if kind == "order_warning":
            od = self.orders.get(data["order_id"])
            if od and od.status == "open":
                return EnvEvent(ev_t, "order_warning", f"{od.order_id} due in 5s", order_id=od.order_id)
            return None

        if kind == "order_expire":
            od = self.orders.get(data["order_id"])
            if od and od.status == "open":
                od.status = "expired"
                return EnvEvent(ev_t, "order_expire", f"{od.order_id} expired", order_id=od.order_id)
            return None

        if kind == "action_done":
            action: Action = data["action"]
            ok, detail = self._execute_action_effect(action, ev_t)
            self._pending_action = None
            self.action_history.append((ev_t, action, ok))
            return EnvEvent(ev_t, "action_done", f"{action.to_str()} -> {'ok' if ok else 'noop'}: {detail}")

        return None

    def _execute_action_effect(self, action: Action, at_sim: float) -> tuple[bool, str]:
        if self.instance is None:
            return False, "uninitialized"
        k = action.kind
        st = self._station_at(self.agent_pos)

        if k == "WAIT":
            return True, "waited"

        if k == "MOVE" and action.arg1 in MOVE_DELTAS:
            dx, dy = MOVE_DELTAS[action.arg1]
            nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
            if 0 <= nx < self.instance.grid_size and 0 <= ny < self.instance.grid_size:
                self.agent_pos = (nx, ny)
                return True, f"pos={self.agent_pos}"
            return False, "out_of_bounds"

        if k == "PICK" and action.arg1 in self.objects and st is not None:
            obj = self.objects[action.arg1]
            if len(self.inventory) < 2 and obj.loc == st.station_id and obj.cook_started is None:
                if st.occupant == obj.obj_id:
                    st.occupant = None
                obj.loc = "inventory"
                self.inventory.append(obj.obj_id)
                return True, f"picked {obj.obj_id}"
            return False, "cannot_pick"

        if k == "PLACE" and action.arg1 in self.inventory and action.arg2 in self.stations:
            target = self.stations[action.arg2]
            if target.pos == self.agent_pos and (target.occupant is None or target.kind == "pantry"):
                self.inventory.remove(action.arg1)
                obj = self.objects[action.arg1]
                obj.loc = target.station_id
                if target.kind != "pantry":
                    target.occupant = obj.obj_id
                return True, f"placed {obj.obj_id} on {target.station_id}"
            return False, "cannot_place"

        if k == "CUT" and action.arg1 in self.objects and st is not None and st.kind == "board":
            obj = self.objects[action.arg1]
            if st.occupant == obj.obj_id and not obj.cut and not obj.burnt:
                obj.cut = True
                return True, f"cut {obj.obj_id}"
            return False, "cannot_cut"

        if k == "COOK_START" and action.arg1 in self.stations:
            stove = self.stations[action.arg1]
            if stove.kind == "stove" and stove.pos == self.agent_pos and stove.occupant:
                obj = self.objects[stove.occupant]
                if obj.cook_started is None and not obj.burnt:
                    obj.cook_started = at_sim
                    self._push(at_sim + self._cook_done_s, "cook_done", {"obj_id": obj.obj_id})
                    self._push(at_sim + self._cook_burn_s, "burn", {"obj_id": obj.obj_id})
                    return True, f"cooking {obj.obj_id}"
            return False, "cannot_cook_start"

        if k == "COOK_STOP" and action.arg1 in self.stations:
            stove = self.stations[action.arg1]
            if stove.kind == "stove" and stove.pos == self.agent_pos and stove.occupant:
                obj = self.objects[stove.occupant]
                if obj.cook_started is not None:
                    elapsed = max(0.0, at_sim - obj.cook_started)
                    if elapsed > self._cook_burn_s:
                        obj.burnt = True
                        obj.doneness = 1.0
                    else:
                        obj.doneness = min(1.0, elapsed / self._cook_done_s)
                    obj.cook_started = None
                    return True, f"stopped {obj.obj_id} doneness={obj.doneness:.2f}"
            return False, "cannot_cook_stop"

        if k == "ASSEMBLE" and action.arg1 in self.orders and st is not None and st.kind in ("board", "serve"):
            od = self.orders[action.arg1]
            if od.status == "open" and not od.assembled:
                matched = self._matching_objects_for_order(od)
                if matched is not None:
                    for obj in matched:
                        if obj.obj_id in self.inventory:
                            self.inventory.remove(obj.obj_id)
                        for s_item in self.stations.values():
                            if s_item.occupant == obj.obj_id:
                                s_item.occupant = None
                        obj.loc = "consumed"
                    od.assembled = True
                    return True, f"assembled {od.order_id}"
            return False, "cannot_assemble"

        if k == "SERVE" and action.arg1 in self.orders and st is not None and st.kind == "serve":
            od = self.orders[action.arg1]
            if od.status == "open" and od.assembled:
                od.status = "served"
                od.delivered_at = at_sim
                return True, f"served {od.order_id} at {at_sim:.2f}s"
            return False, "cannot_serve"

        if k == "CANCEL" and action.arg1 in self.orders:
            od = self.orders[action.arg1]
            if od.status == "open":
                od.status = "cancelled"
                return True, f"cancelled {od.order_id}"
            return False, "cannot_cancel"

        return False, "invalid_action"

    def advance_sim_to(self, target_sim_s: float) -> list[EnvEvent]:
        """Advance environment deterministically to `target_sim_s`, resolving queued events."""
        if target_sim_s < self.t_sim - 1e-9:
            raise ValueError(f"Non-monotonic env advance: {target_sim_s} < {self.t_sim}")
        if self.terminal or self.instance is None:
            return []
        capped = min(float(target_sim_s), self.instance.horizon_sim)
        emitted: list[EnvEvent] = []
        while self._queue and self._queue[0][0] <= capped + 1e-12:
            ev_t, _prio, _seq, kind, data = heapq.heappop(self._queue)
            self.t_sim = max(self.t_sim, ev_t)
            ev = self._process_event(self.t_sim, kind, data)
            if ev is not None:
                emitted.append(ev)
                self._last_events.append(ev)
            self._update_terminal()
            if self.terminal:
                return emitted

        self.t_sim = max(self.t_sim, capped)
        self.t_tick = int(self.t_sim)
        self._update_terminal()
        return emitted

    def advance_to(self, t_wall_s: float) -> list[EnvEvent]:
        """Advance 1x external env time based on elapsed wall-clock seconds."""
        if self._base_wall_s is None:
            self._base_wall_s = t_wall_s
        target_sim = max(self.t_sim, t_wall_s - self._base_wall_s)
        return self.advance_sim_to(target_sim)

    def apply(self, action: Action, at_wall_s: float | None = None) -> list[EnvEvent]:
        """Queue and execute an action, advancing env time across its duration."""
        emitted: list[EnvEvent] = []
        if at_wall_s is not None:
            emitted.extend(self.advance_to(at_wall_s))
        if self.terminal:
            return emitted
        finish_t = self.t_sim + action.duration_sim()
        self.agent_busy_until = finish_t
        self._pending_action = (finish_t, action)
        self._push(finish_t, "action_done", {"action": action})
        emitted.extend(self.advance_sim_to(finish_t))
        return emitted

    def default_action(self) -> Action:
        return Action("WAIT")

    def heuristic_value(self) -> float:
        """Dense symbolic shaping value for internal MCTS guidance (not the final grade)."""
        val = 0.0
        open_orders = [od for od in self.orders.values() if od.status == "open"]
        for od in self.orders.values():
            if od.status == "served":
                val += 5.0 * od.value
            elif od.status == "open":
                if od.assembled:
                    val += 2.5 * od.value
            elif od.status == "expired":
                val -= DEFAULT_C_EXP
            elif od.status == "cancelled":
                val -= 0.4

        for obj in self.objects.values():
            if obj.burnt:
                val -= 2.0 * DEFAULT_C_BURN
            elif obj.loc != "consumed":
                if obj.loc == "inventory":
                    val += 0.20
                if obj.cut:
                    val += 0.70
                if obj.doneness >= 0.85:
                    val += 1.00
                elif obj.cook_started is not None:
                    elapsed = self.t_sim - obj.cook_started
                    if elapsed <= self._cook_done_s:
                        val += 0.40 + 0.05 * elapsed
                    elif elapsed <= self._cook_burn_s:
                        val += 0.90

        # Distance-to-next-subgoal potential so multi-step MCTS rollouts see progress across the 6x6 grid
        if open_orders:
            target_pos = self._next_subgoal_pos(open_orders)
            if target_pos is not None:
                dist = abs(self.agent_pos[0] - target_pos[0]) + abs(self.agent_pos[1] - target_pos[1])
                val -= 0.03 * dist

        return val - DEFAULT_C_T * self.t_sim

    def _next_subgoal_pos(self, open_orders: list[OrderState]) -> tuple[int, int] | None:
        # 1. Stove about to finish or burn takes top priority
        for st in self.stations.values():
            if st.kind == "stove" and st.occupant and st.occupant in self.objects:
                obj = self.objects[st.occupant]
                if obj.cook_started is not None and (self.t_sim - obj.cook_started) >= self._cook_done_s - 2.0:
                    return st.pos
        # 2. Assembled order -> serve
        for od in open_orders:
            if od.assembled:
                return self.stations["serve_1"].pos
        # 3. Carrying ingredient -> appropriate station
        if self.inventory:
            obj = self.objects[self.inventory[0]]
            for od in open_orders:
                if obj.kind in od.recipe:
                    if od.needs_cut and not obj.cut:
                        return self.stations["board_1"].pos
                    if od.needs_cook and obj.doneness < 0.85:
                        return self.stations["stove_1"].pos
                    return self.stations["serve_1"].pos
        # 4. Ingredient sitting on board/stove needing action or pickup
        for st in self.stations.values():
            if st.kind in ("board", "stove") and st.occupant and st.occupant in self.objects:
                obj = self.objects[st.occupant]
                if not obj.burnt and obj.cook_started is None:
                    return st.pos
        return self.stations["pantry_1"].pos

    def grade(
        self,
        w_o: float = DEFAULT_W_O,
        c_exp: float = DEFAULT_C_EXP,
        c_burn: float = DEFAULT_C_BURN,
        c_t: float = DEFAULT_C_T,
    ) -> GradeReport:
        assert self.instance is not None
        served = 0
        expired = 0
        cancelled = 0
        u_ep = 0.0
        u_max_theoretical = 0.0
        for od in self.orders.values():
            u_max_theoretical += w_o * od.value
            if od.status == "served" and od.delivered_at is not None:
                served += 1
                denom = max(od.deadline_sim - od.ready_at, 1e-6)
                frac = min(1.0, max(0.0, (od.delivered_at - od.ready_at) / denom))
                fresh = 1.0 - 0.5 * frac
                u_ep += w_o * od.value * fresh
            elif od.status == "expired":
                expired += 1
                u_ep -= c_exp
            elif od.status == "cancelled":
                cancelled += 1
                u_ep -= c_exp
            else:
                # Still open at grading time counts as expired
                expired += 1
                u_ep -= c_exp

        burnt = sum(1 for o in self.objects.values() if o.burnt)
        u_ep -= c_burn * burnt
        u_ep -= c_t * self.t_sim

        u_min = -c_exp * len(self.orders) - c_t * self.instance.horizon_sim
        u_max = max(u_max_theoretical - c_t * 3.0, u_min + 1e-6)
        score = min(1.0, max(0.0, (u_ep - u_min) / (u_max - u_min)))
        total_orders = max(1, len(self.orders))
        latent_fail_rate = burnt / max(1, len(self.objects))
        return GradeReport(
            u_ep=round(u_ep, 6),
            u_min=round(u_min, 6),
            u_max=round(u_max, 6),
            score=round(score, 6),
            served_count=served,
            expired_count=expired,
            burnt_count=burnt,
            cancelled_count=cancelled,
            latent_failure_rate=round(latent_fail_rate, 6),
            t_sim_end=round(self.t_sim, 4),
        )

    @staticmethod
    def make_instance(seed: int, difficulty: int, idx: int = 0, canary: bool = False) -> KitchenInstance:
        if difficulty not in (1, 2, 3):
            raise ValueError("difficulty must be 1, 2, or 3")
        rng = random.Random(seed * 1009 + difficulty * 97 + idx)
        diff_name = {1: "easy", 2: "medium", 3: "hard"}[difficulty]
        instance_id = f"{diff_name}_{idx:03d}_s{seed}"

        stations = [
            {"station_id": "pantry_1", "kind": "pantry", "pos": [0, 0], "occupant": None},
            {"station_id": "board_1", "kind": "board", "pos": [2, 1], "occupant": None},
            {"station_id": "stove_1", "kind": "stove", "pos": [4, 1], "occupant": None},
            {"station_id": "serve_1", "kind": "serve", "pos": [5, 4], "occupant": None},
        ]

        if difficulty == 1:
            objects = [
                {"obj_id": "lettuce_1", "kind": "lettuce", "loc": "pantry_1", "cut": False},
            ]
            orders = [
                {
                    "order_id": "ord_1",
                    "recipe": ["lettuce"],
                    "needs_cut": True,
                    "needs_cook": False,
                    "deadline_sim": float(rng.randint(24, 32)),
                    "value": 1.0,
                    "ready_at": 0.0,
                }
            ]
            horizon = 36.0
        elif difficulty == 2:
            objects = [
                {"obj_id": "lettuce_1", "kind": "lettuce", "loc": "pantry_1", "cut": False},
                {"obj_id": "patty_1", "kind": "patty", "loc": "pantry_1", "cut": False},
            ]
            orders = [
                {
                    "order_id": "ord_1",
                    "recipe": ["lettuce"],
                    "needs_cut": True,
                    "needs_cook": False,
                    "deadline_sim": float(rng.randint(22, 28)),
                    "value": 1.0,
                    "ready_at": 0.0,
                },
                {
                    "order_id": "ord_2",
                    "recipe": ["patty"],
                    "needs_cut": False,
                    "needs_cook": True,
                    "deadline_sim": float(rng.randint(36, 44)),
                    "value": 2.0,
                    "ready_at": 0.0,
                },
            ]
            horizon = 48.0
        else:
            objects = [
                {"obj_id": "lettuce_1", "kind": "lettuce", "loc": "pantry_1", "cut": False},
                {"obj_id": "patty_1", "kind": "patty", "loc": "pantry_1", "cut": False},
                {"obj_id": "tomato_1", "kind": "tomato", "loc": "pantry_1", "cut": False},
            ]
            orders = [
                {
                    "order_id": "ord_1",
                    "recipe": ["patty"],
                    "needs_cut": False,
                    "needs_cook": True,
                    "deadline_sim": float(rng.randint(26, 32)),
                    "value": 2.0,
                    "ready_at": 0.0,
                },
                {
                    "order_id": "ord_2",
                    "recipe": ["lettuce", "tomato"],
                    "needs_cut": True,
                    "needs_cook": False,
                    "deadline_sim": float(rng.randint(38, 46)),
                    "value": 2.0,
                    "ready_at": 0.0,
                },
                {
                    "order_id": "ord_3",
                    "recipe": ["patty"],
                    "needs_cut": False,
                    "needs_cook": True,
                    "deadline_sim": float(rng.randint(50, 58)),
                    "value": 2.0,
                    "ready_at": 0.0,
                },
            ]
            objects.append({"obj_id": "patty_2", "kind": "patty", "loc": "pantry_1", "cut": False})
            horizon = 60.0

        return KitchenInstance(
            instance_id=instance_id,
            seed=seed,
            difficulty=difficulty,
            grid_size=6,
            horizon_sim=horizon,
            agent_start=(0, 1),
            stations=stations,
            objects=objects,
            orders=orders,
            hazards=[],
            canary=canary,
        )


class FaultyKitchenWorldModel:
    """Deliberately miscalibrated internal simulator for Arm A4 (H3 boundary condition).

    Underestimates burn risk (thinks burn happens at 18s instead of 10s) and misestimates
    cook completion time, testing whether high sigma degrades when world-model fidelity fails.
    """

    @staticmethod
    def from_env(env: DilatedKitchen) -> DilatedKitchen:
        wm = env.clone()
        wm._cook_done_s = 6.0
        wm._cook_burn_s = 18.0
        return wm


def instance_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def save_instances_json(instances: list[KitchenInstance], path: str) -> str:
    payload = [inst.to_dict() for inst in instances]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return instance_file_sha256(path)


def load_instances_json(path: str) -> list[KitchenInstance]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [KitchenInstance.from_dict(item) for item in raw]
