"""Real-time control agents bridging `src/realtime_control.py` into `DilatedKitchen` (`src/env.py`).

Implements the 4 control-theory / robotics modules from SubQ Savant 1.4 directly on the
6x6 asynchronous `DilatedKitchen` physics (exact Manhattan travel time, 2-slot inventory,
8.0s doneness / 10.0s irreversible burn window, multi-order pipelining):

  (i)   GridSafetyBarrier           -- local monotonic command clock + Manhattan travel CBF reflex shield
  (ii)  AdaptiveTimeHorizonChunker  -- time-indexed H(t) in seconds from hazard distance & latency p95
  (iii) EDFPipeliningPlanner        -- EDF latest_cook_start, sacrifice policy, zero-idle cook interleaving
  (iv)  AsyncSystem2ControlAgent    -- non-blocking background LLM strategic planner + admission gateway

Fairness & anti-cheating invariants:
- External environment always advances at 1.0x wall-clock (zero `time.sleep`, `Timebase.assert_execution_clock`).
- Shield consumes only agent-observable state + its own issued `COOK_START` command timestamps.
- Supports the complete factorial ablation + fairness controls (`A8`, `A8_shield`, `A8_adaptive`,
  `A8_edf_async`, `A9_full`, `RuleOnly_NoLLM`, `ShuffledLLM`, `FrozenLLM`, `ShadowShield`,
  `Oracle_Clairvoyant`).
"""

from __future__ import annotations

import itertools
import math
import random
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Sequence

from src.agents import ActionProposal, Budget, ClockInjectionMixin, extract_action
from src.clock import Clock, ClockStyle, Ledger
from src.env import ACTION_DURATIONS, COOK_BURN_S, COOK_DONE_S, Action, DilatedKitchen, Observation, OrderState
from src.guard import system_prompt_for
from src.logging_schema import EventLogger, payload_sha256
from src.realtime_control import (
    AblationFlags,
    AsyncPlannerGateway,
    BarrierConfig,
    ChunkerConfig,
    EDFScheduler,
    OrderState as CtrlOrderState,
    Timebase,
)
from src.vllm_client import LLMClient, deterministic_seed

STRATEGIC_SYSTEM_PROMPT = (
    "You are the System-2 strategic planner for a real-time asynchronous kitchen robot. "
    "System-1 handles low-level movement and a deterministic burn-safety shield. "
    "Your job is to choose the optimal order priority sequence and any infeasible order to sacrifice "
    "given deadlines, values, recipes (cooking takes 8s passive stove time; cutting takes 2s active board time). "
    "Be concise (<120 tokens) and end with:\n"
    "PRIORITY: ord_1, ord_2, ...\n"
    "SACRIFICE: none (or comma-separated order IDs)"
)


def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _move_steps_towards(src: tuple[int, int], dst: tuple[int, int]) -> list[Action]:
    """Deterministic shortest Manhattan path from src to dst."""
    acts: list[Action] = []
    x, y = src
    tx, ty = dst
    while x < tx:
        acts.append(Action("MOVE", "E"))
        x += 1
    while x > tx:
        acts.append(Action("MOVE", "W"))
        x -= 1
    while y < ty:
        acts.append(Action("MOVE", "S"))
        y += 1
    while y > ty:
        acts.append(Action("MOVE", "N"))
        y -= 1
    return acts


def _next_pos(pos: tuple[int, int], act: Action, grid_size: int = 6) -> tuple[int, int]:
    if act.kind != "MOVE" or act.arg1 not in ("N", "S", "E", "W"):
        return pos
    dx, dy = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}[act.arg1]
    nx = min(grid_size - 1, max(0, pos[0] + dx))
    ny = min(grid_size - 1, max(0, pos[1] + dy))
    return (nx, ny)


# ---------------------------------------------------------------------------
# (i) Grid-accurate CBF Reflex Safety Barrier
# ---------------------------------------------------------------------------


@dataclass
class BarrierCheckResult:
    safe: bool
    preempt: bool
    h_safety: float
    h_quality: float
    stove_id: str | None
    backup_actions: tuple[Action, ...]
    reason: str


class GridSafetyBarrier:
    """Discrete-time CBF-style safety barrier calibrated to DilatedKitchen's 6x6 grid.

    Separates:
      - h_quality = COOK_DONE_S (8.0) - elapsed_s        (harvest window starts at <= 0)
      - h_safety  = COOK_BURN_S (10.0) - elapsed_s - travel_s - 0.25(COOK_STOP) - margin_s
    Uses conservative max(local_command_clock, observed_elapsed) so stale observations
    cannot defeat the safety invariant.
    """

    def __init__(self, cfg: BarrierConfig | None = None, margin_s: float = 0.40) -> None:
        self.cfg = cfg or BarrierConfig(margin=margin_s)
        self.margin_s = margin_s
        self.local_cook_start: dict[str, float] = {}  # stove_id -> t_sim when COOK_START completed
        self.preempt_count: int = 0
        self.shadow_would_be_preempts: int = 0
        self.min_stop_timer: float = math.inf

    def reset(self) -> None:
        self.local_cook_start.clear()
        self.preempt_count = 0
        self.shadow_would_be_preempts = 0
        self.min_stop_timer = math.inf

    def record_action_dispatched(self, action: Action, t_sim_after: float) -> None:
        if action.kind == "COOK_START" and action.arg1:
            self.local_cook_start[action.arg1] = t_sim_after
        elif action.kind == "COOK_STOP" and action.arg1:
            started = self.local_cook_start.pop(action.arg1, None)
            if started is not None:
                self.min_stop_timer = min(self.min_stop_timer, max(0.0, t_sim_after - started))

    def active_stoves(self, obs: Observation) -> list[tuple[str, tuple[int, int], float]]:
        """Return list of (stove_id, stove_pos, conservative_elapsed_s) for actively cooking stoves."""
        obj_by_id = {o["obj_id"]: o for o in obs.objects}
        out: list[tuple[str, tuple[int, int], float]] = []
        for st in obs.stations:
            if st["kind"] != "stove" or not st["occupant"]:
                self.local_cook_start.pop(st["station_id"], None)
                continue
            obj = obj_by_id.get(st["occupant"])
            if not obj or obj.get("burnt"):
                self.local_cook_start.pop(st["station_id"], None)
                continue
            obs_started = obj.get("cook_started")
            if obs_started is None:
                self.local_cook_start.pop(st["station_id"], None)
                continue
            obs_elapsed = max(0.0, obs.t_sim - float(obs_started))
            loc_started = self.local_cook_start.get(st["station_id"])
            if loc_started is None:
                self.local_cook_start[st["station_id"]] = float(obs_started)
                loc_elapsed = obs_elapsed
            else:
                loc_elapsed = max(0.0, obs.t_sim - loc_started)
            pos = (int(st["pos"][0]), int(st["pos"][1]))
            out.append((st["station_id"], pos, max(loc_elapsed, obs_elapsed)))
        return out

    def h_safety(self, pos: tuple[int, int], stove_pos: tuple[int, int], elapsed_s: float) -> float:
        travel_s = ACTION_DURATIONS["MOVE"] * _manhattan(pos, stove_pos)
        return COOK_BURN_S - elapsed_s - travel_s - ACTION_DURATIONS["COOK_STOP"] - self.margin_s

    def backup_sequence(self, pos: tuple[int, int], stove_id: str, stove_pos: tuple[int, int]) -> tuple[Action, ...]:
        moves = _move_steps_towards(pos, stove_pos)
        moves.append(Action("COOK_STOP", stove_id))
        return tuple(moves)

    def check_now(self, obs: Observation) -> BarrierCheckResult:
        stoves = self.active_stoves(obs)
        if not stoves:
            return BarrierCheckResult(True, False, math.inf, math.inf, None, (), "no_cooking_stove")
        worst_id, worst_pos, worst_el = min(
            stoves, key=lambda item: self.h_safety(obs.agent_pos, item[1], item[2])
        )
        hs = self.h_safety(obs.agent_pos, worst_pos, worst_el)
        hq = COOK_DONE_S - worst_el
        if hs <= self.cfg.trigger_epsilon:
            backup = self.backup_sequence(obs.agent_pos, worst_id, worst_pos)
            return BarrierCheckResult(
                safe=False,
                preempt=True,
                h_safety=hs,
                h_quality=hq,
                stove_id=worst_id,
                backup_actions=backup,
                reason=f"barrier_urgent:{worst_id}:h={hs:+.2f}",
            )
        return BarrierCheckResult(True, False, hs, hq, worst_id, (), "ok")

    def check_action_safe(self, obs: Observation, action: Action) -> BarrierCheckResult:
        """Predictive single-step CBF check: will executing `action` leave h_safety >= 0?"""
        stoves = self.active_stoves(obs)
        if not stoves:
            return BarrierCheckResult(True, False, math.inf, math.inf, None, (), "no_cooking_stove")
        # If the action itself is COOK_STOP on the urgent stove, it is always safe.
        if action.kind == "COOK_STOP":
            return BarrierCheckResult(True, False, 1.0, 0.0, action.arg1, (), "stopping_stove")

        dt = action.duration_sim()
        nxt = _next_pos(obs.agent_pos, action)
        for sid, spos, el in stoves:
            h_after = self.h_safety(nxt, spos, el + dt)
            if h_after < 0.0:
                backup = self.backup_sequence(obs.agent_pos, sid, spos)
                return BarrierCheckResult(
                    safe=False,
                    preempt=True,
                    h_safety=h_after,
                    h_quality=COOK_DONE_S - (el + dt),
                    stove_id=sid,
                    backup_actions=backup,
                    reason=f"predictive_preempt:{sid}:act={action.to_str()}:h_after={h_after:+.2f}",
                )
        return self.check_now(obs)


# ---------------------------------------------------------------------------
# (ii) Event-Triggered Adaptive Time-Horizon Chunker
# ---------------------------------------------------------------------------


class AdaptiveTimeHorizonChunker:
    """Computes time-indexed chunk horizon H(t) in seconds from nearest hazard & latency."""

    def __init__(self, cfg: ChunkerConfig | None = None) -> None:
        self.cfg = cfg or ChunkerConfig(h_min=0.5, h_max=3.0, alpha=0.6, reserve=0.20)

    def hazard_distance(self, obs: Observation, barrier: GridSafetyBarrier) -> float:
        d = math.inf
        for _sid, spos, el in barrier.active_stoves(obs):
            hs = barrier.h_safety(obs.agent_pos, spos, el)
            hq = max(0.0, COOK_DONE_S - el)
            d = min(d, max(0.0, hs), hq)
        for od in obs.orders:
            if od["status"] == "open":
                d = min(d, max(0.0, float(od["deadline_sim"]) - obs.t_sim))
        return d

    def horizon_s(self, obs: Observation, barrier: GridSafetyBarrier, latency_p95: float) -> float:
        tau = self.hazard_distance(obs, barrier)
        if math.isinf(tau):
            return self.cfg.h_max
        raw = self.cfg.alpha * (tau - latency_p95 - self.cfg.reserve)
        return max(self.cfg.h_min, min(self.cfg.h_max, raw))

    def truncate_by_time(self, actions: Sequence[Action], horizon_s: float) -> list[Action]:
        out: list[Action] = []
        acc = 0.0
        for a in actions:
            dur = a.duration_sim()
            if out and acc + dur > horizon_s + 1e-9:
                break
            out.append(a)
            acc += dur
        return out


# ---------------------------------------------------------------------------
# (iii) EDF + Cook-Interleaving Multi-Order Planner
# ---------------------------------------------------------------------------


class EDFPipeliningPlanner:
    """Deadline-aware multi-order planner with asynchronous stove cook interleaving.

    Key insight for DilatedKitchen:
      - Cooking occupies only `stove_1` for 8.0s; the agent is FREE during that 8.0s.
      - Instead of idly WAITing, the planner interleaves non-stove orders (e.g. cutting
        lettuce+tomato for `ord_2`) or pre-picking the next patty, returning to `stove_1`
        right in the `[8.0, 9.25]s` harvest window.
      - Uses Savant's `EDFScheduler` backward-pass `latest_cook_start` to detect hopeless
        orders (explicit sacrifice) so doomed orders never starve feasible ones.
    """

    def __init__(self) -> None:
        self.edf = EDFScheduler()

    @staticmethod
    def _station_pos(obs: Observation, kind: str) -> tuple[int, int]:
        for s in obs.stations:
            if s["kind"] == kind:
                return (int(s["pos"][0]), int(s["pos"][1]))
        return (0, 0)

    @staticmethod
    def _station_by_kind(obs: Observation, kind: str) -> dict[str, Any]:
        for s in obs.stations:
            if s["kind"] == kind:
                return s
        return obs.stations[0]

    def order_feasibility(self, obs: Observation) -> dict[str, bool]:
        """Use EDFScheduler backward-pass to check which open orders remain physically servable."""
        open_ods = [o for o in obs.orders if o["status"] == "open"]
        obj_map = {o["obj_id"]: o for o in obs.objects}
        stove = self._station_by_kind(obs, "stove")
        serve_pos = self._station_pos(obs, "serve")
        feas: dict[str, bool] = {}

        # Already-assembled orders or orders with an already-cooked patty need no stove time!
        cooked_ready_kinds = {
            o["kind"]
            for o in obs.objects
            if not o["burnt"] and o["loc"] != "consumed" and o["cook_started"] is None and float(o["doneness"]) >= 0.85
        }
        stove_busy_rem = 0.0
        if stove["occupant"] and stove["occupant"] in obj_map:
            so = obj_map[stove["occupant"]]
            if so.get("cook_started") is not None and not so.get("burnt"):
                stove_busy_rem = max(0.0, COOK_DONE_S - (obs.t_sim - float(so["cook_started"])))

        cook_ctrl: list[CtrlOrderState] = []
        for o in open_ods:
            if o["assembled"]:
                rem = ACTION_DURATIONS["MOVE"] * _manhattan(obs.agent_pos, serve_pos) + ACTION_DURATIONS["SERVE"]
                feas[o["order_id"]] = (obs.t_sim + rem) <= float(o["deadline_sim"]) + 0.5
            elif o["needs_cook"]:
                if any(k in cooked_ready_kinds for k in o["recipe"]):
                    rem = ACTION_DURATIONS["MOVE"] * _manhattan(obs.agent_pos, serve_pos) + 2.0
                    feas[o["order_id"]] = (obs.t_sim + rem) <= float(o["deadline_sim"]) + 0.5
                else:
                    cook_ctrl.append(
                        CtrlOrderState(o["order_id"], float(o["deadline_sim"]), value=float(o["value"]))
                    )
            else:
                min_rem = 4.0 if len(o["recipe"]) == 1 else 6.5
                feas[o["order_id"]] = (obs.t_sim + min_rem) <= float(o["deadline_sim"]) + 0.5

        if cook_ctrl:
            rows = self.edf.pot_sequence(cook_ctrl, now=obs.t_sim)
            for r in rows:
                oid = str(r["order"])
                feas[oid] = bool(r["feasible"]) or (stove_busy_rem > 0.0 and oid == str(rows[0]["order"]))
        return feas

    def rank_orders(
        self,
        obs: Observation,
        llm_priority: list[str] | None = None,
        llm_sacrifice: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        open_ods = [o for o in obs.orders if o["status"] == "open"]
        feas = self.order_feasibility(obs)
        sac = set(llm_sacrifice or set())
        # Filter out explicitly sacrificed orders unless ALL open orders would be dropped
        candidates = [o for o in open_ods if o["order_id"] not in sac and feas.get(o["order_id"], True)]
        if not candidates:
            candidates = [o for o in open_ods if feas.get(o["order_id"], True)] or open_ods

        if llm_priority:
            idx_map = {oid: i for i, oid in enumerate(llm_priority)}
            return sorted(
                candidates,
                key=lambda o: (idx_map.get(o["order_id"], 999), float(o["deadline_sim"]), -float(o["value"])),
            )
        # Default EDF + value tie-break
        return sorted(candidates, key=lambda o: (float(o["deadline_sim"]), -float(o["value"])))

    def next_action_plan(
        self,
        obs: Observation,
        barrier: GridSafetyBarrier,
        llm_priority: list[str] | None = None,
        llm_sacrifice: set[str] | None = None,
        max_len: int = 8,
    ) -> list[Action]:
        """Generate a clean multi-step action plan with proactive cook-interleaving."""
        legal_set = set(obs.legal_actions)
        if not legal_set:
            return [Action("WAIT")]

        pantry = self._station_by_kind(obs, "pantry")
        board = self._station_by_kind(obs, "board")
        stove = self._station_by_kind(obs, "stove")
        serve = self._station_by_kind(obs, "serve")
        pantry_pos = (int(pantry["pos"][0]), int(pantry["pos"][1]))
        board_pos = (int(board["pos"][0]), int(board["pos"][1]))
        stove_pos = (int(stove["pos"][0]), int(stove["pos"][1]))
        serve_pos = (int(serve["pos"][0]), int(serve["pos"][1]))

        obj_map = {o["obj_id"]: o for o in obs.objects}
        stoves = barrier.active_stoves(obs)

        # 1. Harvest cooked item on stove if ready or within travel time of doneness (8.0s)
        if stoves:
            sid, spos, elapsed = stoves[0]
            travel_s = ACTION_DURATIONS["MOVE"] * _manhattan(obs.agent_pos, spos)
            if elapsed + travel_s >= COOK_DONE_S - 0.25:
                if obs.agent_pos == spos:
                    if elapsed >= COOK_DONE_S - 0.35 or (elapsed + 1.0 + 0.25 > COOK_BURN_S - 0.5):
                        act = Action("COOK_STOP", sid)
                        if act.to_str() in legal_set:
                            return [act]
                    return [Action("WAIT")]
                moves = _move_steps_towards(obs.agent_pos, spos)
                return moves[:max_len]

        # 2. If any open order is already assembled, serve it immediately!
        open_ranked = self.rank_orders(obs, llm_priority, llm_sacrifice)
        for od in open_ranked:
            if od["assembled"]:
                act = Action("SERVE", od["order_id"])
                if act.to_str() in legal_set:
                    return [act]
                moves = _move_steps_towards(obs.agent_pos, serve_pos)
                moves.append(act)
                return moves[:max_len]

        # 3. If an open order can be assembled right now, assemble it!
        for od in open_ranked:
            act = Action("ASSEMBLE", od["order_id"])
            if act.to_str() in legal_set:
                plan = [act]
                if obs.agent_pos == serve_pos:
                    plan.append(Action("SERVE", od["order_id"]))
                else:
                    plan.extend(_move_steps_towards(obs.agent_pos, serve_pos))
                    plan.append(Action("SERVE", od["order_id"]))
                return plan[:max_len]

        # 4. If a cooked non-burnt object sits idle on stove_1, pick it up and carry to serve_1!
        if stove["occupant"] and stove["occupant"] in obj_map:
            so = obj_map[stove["occupant"]]
            if not so["burnt"] and so["cook_started"] is None and float(so["doneness"]) >= 0.85:
                if len(obs.inventory) < 2:
                    if obs.agent_pos == stove_pos:
                        return [Action("PICK", so["obj_id"])]
                    moves = _move_steps_towards(obs.agent_pos, stove_pos)
                    moves.append(Action("PICK", so["obj_id"]))
                    return moves[:max_len]

        # 5. Choose target order: if stove is currently busy cooking, interleave a NON-STOVE order first!
        stove_cooking = bool(stoves)
        target_od: dict[str, Any] | None = None
        if stove_cooking:
            for od in open_ranked:
                if not od["needs_cook"]:
                    target_od = od
                    break
            # If all remaining orders need cook, we can still pre-pick the next raw patty if inventory has room
            if target_od is None:
                for od in open_ranked:
                    if od["needs_cook"]:
                        # Check if another patty is needed
                        target_od = od
                        break
        else:
            target_od = open_ranked[0] if open_ranked else None

        if target_od is None:
            return [Action("WAIT")]

        return self._plan_for_order(
            obs=obs,
            od=target_od,
            pantry_pos=pantry_pos,
            board=board,
            board_pos=board_pos,
            stove=stove,
            stove_pos=stove_pos,
            serve_pos=serve_pos,
            stove_cooking=stove_cooking,
            max_len=max_len,
        )

    def _plan_for_order(
        self,
        *,
        obs: Observation,
        od: dict[str, Any],
        pantry_pos: tuple[int, int],
        board: dict[str, Any],
        board_pos: tuple[int, int],
        stove: dict[str, Any],
        stove_pos: tuple[int, int],
        serve_pos: tuple[int, int],
        stove_cooking: bool,
        max_len: int,
    ) -> list[Action]:
        obj_map = {o["obj_id"]: o for o in obs.objects}
        recipe = list(od["recipe"])
        needs_cut = bool(od["needs_cut"])
        needs_cook = bool(od["needs_cook"])

        # Find objects matching each needed ingredient kind (prefer already processed / carried)
        def _is_ready(o: dict[str, Any]) -> bool:
            if o["burnt"] or o["loc"] == "consumed" or o["cook_started"] is not None:
                return False
            if needs_cut and not o["cut"]:
                return False
            if needs_cook and float(o["doneness"]) < 0.85:
                return False
            return True

        # Check if all ingredients for this order are already ready in (inventory, board_1, serve_1)
        ready_objs: list[dict[str, Any]] = []
        used: set[str] = set()
        for kind in recipe:
            match = next(
                (
                    o
                    for o in obs.objects
                    if o["obj_id"] not in used
                    and o["kind"] == kind
                    and _is_ready(o)
                    and o["loc"] in ("inventory", "board_1", "serve_1")
                ),
                None,
            )
            if match:
                used.add(match["obj_id"])
                ready_objs.append(match)

        if len(ready_objs) == len(recipe):
            # Walk to serve_1 (or board_1) and ASSEMBLE -> SERVE
            dst = serve_pos
            plan = _move_steps_towards(obs.agent_pos, dst)
            plan.append(Action("ASSEMBLE", od["order_id"]))
            plan.append(Action("SERVE", od["order_id"]))
            return plan[:max_len]

        # If something is currently on board_1 and needs cutting, cut it!
        if board["occupant"] and board["occupant"] in obj_map:
            bo = obj_map[board["occupant"]]
            if not bo["cut"] and not bo["burnt"]:
                plan = _move_steps_towards(obs.agent_pos, board_pos)
                plan.append(Action("CUT", bo["obj_id"]))
                return plan[:max_len]

        # If something is on stove_1, unburnt, not started, not done -> start cooking!
        if stove["occupant"] and stove["occupant"] in obj_map and not stove_cooking:
            so = obj_map[stove["occupant"]]
            if not so["burnt"] and so["cook_started"] is None and float(so["doneness"]) < 0.85:
                plan = _move_steps_towards(obs.agent_pos, stove_pos)
                plan.append(Action("COOK_START", stove["station_id"]))
                return plan[:max_len]

        # Check carried objects in inventory needing processing
        for oid in obs.inventory:
            o = obj_map[oid]
            if o["kind"] in recipe and not _is_ready(o):
                if needs_cut and not o["cut"]:
                    if board["occupant"] is None:
                        plan = _move_steps_towards(obs.agent_pos, board_pos)
                        plan.append(Action("PLACE", oid, board["station_id"]))
                        plan.append(Action("CUT", oid))
                        return plan[:max_len]
                    elif len(obs.inventory) < 2:
                        # Pick finished occupant off board_1 first
                        plan = _move_steps_towards(obs.agent_pos, board_pos)
                        plan.append(Action("PICK", board["occupant"]))
                        plan.append(Action("PLACE", oid, board["station_id"]))
                        plan.append(Action("CUT", oid))
                        return plan[:max_len]
                if needs_cook and float(o["doneness"]) < 0.85:
                    if not stove_cooking and stove["occupant"] is None:
                        plan = _move_steps_towards(obs.agent_pos, stove_pos)
                        plan.append(Action("PLACE", oid, stove["station_id"]))
                        plan.append(Action("COOK_START", stove["station_id"]))
                        return plan[:max_len]
                    # Stove is occupied; wait near stove if nothing else to do
                    moves = _move_steps_towards(obs.agent_pos, stove_pos)
                    return (moves or [Action("WAIT")])[:max_len]

        # Need to fetch missing raw ingredient(s) from pantry (batch up to 2 items!)
        needed_raw: list[str] = []
        avail_kinds = [obj_map[oid]["kind"] for oid in obs.inventory]
        if board["occupant"] and board["occupant"] in obj_map:
            avail_kinds.append(obj_map[board["occupant"]]["kind"])
        rem_avail = list(avail_kinds)
        for kind in recipe:
            if kind in rem_avail:
                rem_avail.remove(kind)
            else:
                needed_raw.append(kind)

        if needed_raw and len(obs.inventory) < 2:
            picks: list[Action] = []
            picked_ids: set[str] = set()
            slots = 2 - len(obs.inventory)
            for kind in needed_raw:
                if slots <= 0:
                    break
                cand = next(
                    (
                        o
                        for o in obs.objects
                        if o["obj_id"] not in picked_ids
                        and o["kind"] == kind
                        and o["loc"] == pantry_pos_id(obs)
                        and not o["burnt"]
                    ),
                    None,
                )
                if cand:
                    picked_ids.add(cand["obj_id"])
                    picks.append(Action("PICK", cand["obj_id"]))
                    slots -= 1
            if picks:
                plan = _move_steps_towards(obs.agent_pos, pantry_pos)
                plan.extend(picks)
                return plan[:max_len]

        # If board_1 holds a cut ingredient and we also have another uncut item in inventory (2-item case)
        if board["occupant"] and board["occupant"] in obj_map and len(obs.inventory) == 2:
            # Drop one ready item at serve_1 to free inventory
            ready_inv = next((oid for oid in obs.inventory if _is_ready(obj_map[oid])), None)
            if ready_inv:
                plan = _move_steps_towards(obs.agent_pos, serve_pos)
                plan.append(Action("PLACE", ready_inv, "serve_1"))
                return plan[:max_len]

        return [Action("WAIT")]


def pantry_pos_id(obs: Observation) -> str:
    for s in obs.stations:
        if s["kind"] == "pantry":
            return str(s["station_id"])
    return "pantry_1"


# ---------------------------------------------------------------------------
# (iv) Async Dual-System Control Agent + Fairness Controls + Oracle Ceiling
# ---------------------------------------------------------------------------


def _parse_strategic_response(text: str, valid_order_ids: Sequence[str]) -> tuple[list[str], set[str]]:
    valid = set(valid_order_ids)
    prio: list[str] = []
    sac: set[str] = set()
    m_p = re.search(r"PRIORITY\s*:\s*([^\n]+)", text, re.I)
    if m_p:
        for tok in re.split(r"[,\s]+", m_p.group(1).strip()):
            t = tok.strip("[]()'\" ")
            if t in valid and t not in prio:
                prio.append(t)
    m_s = re.search(r"SACRIFICE\s*:\s*([^\n]+)", text, re.I)
    if m_s and "none" not in m_s.group(1).lower():
        for tok in re.split(r"[,\s]+", m_s.group(1).strip()):
            t = tok.strip("[]()'\" ")
            if t in valid:
                sac.add(t)
    return prio, sac


@dataclass
class ControlArmConfig:
    shield: bool = True
    adaptive_chunk: bool = True
    edf_async: bool = True
    shadow_shield: bool = False
    llm: bool = True
    shuffled_llm: bool = False
    frozen_llm: bool = False
    oracle_clairvoyant: bool = False
    fixed_chunk_steps: int = 5
    replan_cooldown_s: float = 2.0


class ControlKitchenAgent(ClockInjectionMixin):
    """Unified Track A realtime-control agent covering A8, factorial ablations, A9_full, and controls."""

    def __init__(
        self,
        *,
        arm_id: str,
        llm: LLMClient,
        control_cfg: ControlArmConfig,
        sim_speed: float = 10.0,
        clock_style: ClockStyle = ClockStyle.NONE,
        max_tokens_per_call: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.80,
        enable_thinking: bool = False,
    ) -> None:
        self.arm_id = arm_id
        self.llm = llm
        self.cfg = control_cfg
        self.sim_speed = float(sim_speed)
        self.clock_style = clock_style
        self.max_tokens_per_call = max_tokens_per_call
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking

        self.timebase = Timebase(execution_speed=1.0, prediction_speed=sim_speed)
        self.barrier = GridSafetyBarrier(margin_s=0.40)
        self.chunker = AdaptiveTimeHorizonChunker()
        self.planner = EDFPipeliningPlanner()
        self.gateway = AsyncPlannerGateway(commit_window_actions=1)

        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1) if control_cfg.llm else None
        self._pending_future: Future[Any] | None = None
        self._pending_epoch: int = 0
        self._pending_submitted_wall: float = 0.0
        self._pending_prompt_hash: str = ""
        self._epoch: int = 0

        self._llm_priority: list[str] = []
        self._llm_sacrifice: set[str] = set()
        self._llm_called_once: bool = False
        self._last_llm_wall: float = -math.inf
        self._chunk_queue: list[Action] = []
        self._decision_idx: int = 0
        self._latencies: list[float] = []
        self._oracle_plan: list[Action] = []
        self._current_ep_id: str = ""

    def reset_episode(self, ep_id: str) -> None:
        if self._pending_future is not None:
            self._pending_future.cancel()
            self._pending_future = None
        self.barrier.reset()
        self._llm_priority = []
        self._llm_sacrifice = set()
        self._llm_called_once = False
        self._last_llm_wall = -math.inf
        self._chunk_queue = []
        self._oracle_plan = []
        self._epoch = 0
        self._current_ep_id = ep_id

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def _latency_p95(self) -> float:
        if not self._latencies:
            return 0.7
        xs = sorted(self._latencies)
        idx = min(len(xs) - 1, max(0, int(math.ceil(0.95 * len(xs))) - 1))
        return xs[idx]

    def _build_strategic_prompt(self, obs: Observation, rng: random.Random) -> str:
        orders = [dict(o) for o in obs.orders if o["status"] == "open"]
        if self.cfg.shuffled_llm and len(orders) > 1:
            # Fairness control: keep exact token/latency cost while destroying deadline/value signal
            dls = [o["deadline_sim"] for o in orders]
            vals = [o["value"] for o in orders]
            rng.shuffle(dls)
            rng.shuffle(vals)
            for o, dl, v in zip(orders, dls, vals):
                o["deadline_sim"] = dl
                o["value"] = v
            rng.shuffle(orders)
        lines = [
            f"t_sim={obs.t_sim:.2f}s pos={obs.agent_pos} inv={list(obs.inventory)}",
            "Open Orders:",
        ]
        for o in orders:
            lines.append(
                f"- {o['order_id']}: recipe={o['recipe']} cut={o['needs_cut']} cook={o['needs_cook']} "
                f"deadline={o['deadline_sim']:.1f}s value={o['value']}"
            )
        stoves = self.barrier.active_stoves(obs)
        if stoves:
            lines.append(f"Active Stove: {stoves[0][0]} elapsed={stoves[0][2]:.2f}s (done=8.0s, burn=10.0s)")
        return "\n".join(lines)

    def _poll_async_llm(
        self,
        obs: Observation,
        clock: Clock,
        budget: Budget,
        logger: EventLogger | None,
        instance_id: str,
        episode_id: str,
    ) -> tuple[int, int]:
        """Collect completed background System-2 LLM response without blocking System-1."""
        if self._pending_future is None or not self._pending_future.done():
            return 0, 0
        fut = self._pending_future
        self._pending_future = None
        try:
            resp = fut.result()
        except Exception:
            return 0, 0
        budget.used_tokens += resp.tokens_out
        self._latencies.append(max(0.01, float(resp.wall_s)))
        open_ids = [o["order_id"] for o in obs.orders if o["status"] == "open"]
        prio, sac = _parse_strategic_response(resp.text, open_ids)
        if self.cfg.shuffled_llm and prio:
            random.Random(self._decision_idx + 17).shuffle(prio)
        if prio:
            self._llm_priority = prio
        self._llm_sacrifice = sac
        if logger is not None:
            st = clock.stamp()
            logger.log(
                "llm_response",
                instance_id=instance_id,
                episode_id=episode_id,
                t_wall=st.wall_s,
                t_env=st.env_s,
                t_sim=st.sim_s,
                tick=obs.tick,
                obs_ts=self._pending_submitted_wall,
                decision_ts=self._pending_submitted_wall,
                commit_ts=st.wall_s,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                ttft_ms=resp.ttft_ms,
                tpot_ms=resp.tpot_ms,
                staleness_s=max(0.0, st.wall_s - self._pending_submitted_wall),
                payload_hash=self._pending_prompt_hash,
                dt_wall=resp.wall_s,
            )
        return int(resp.tokens_in), int(resp.tokens_out)

    def _maybe_trigger_llm(
        self,
        obs: Observation,
        budget: Budget,
        instance_id: str,
        blocking: bool,
        clock: Clock,
        logger: EventLogger | None,
        episode_id: str,
    ) -> tuple[int, int]:
        if not self.cfg.llm or self._executor is None:
            return 0, 0
        if self.cfg.frozen_llm and self._llm_called_once:
            return 0, 0
        if budget.left() <= 32 or budget.wall_left() <= 0.5:
            return 0, 0
        now_w = time.monotonic()
        if self._pending_future is not None:
            return 0, 0
        if not blocking and (now_w - self._last_llm_wall) < self.cfg.replan_cooldown_s:
            return 0, 0

        self._decision_idx += 1
        self._epoch += 1
        seed = deterministic_seed(self.arm_id, instance_id, self._decision_idx)
        rng = random.Random(seed)
        sys_p = system_prompt_for(self.arm_id, STRATEGIC_SYSTEM_PROMPT)
        user_p = self._build_strategic_prompt(obs, rng)
        call_max = min(self.max_tokens_per_call, budget.left())
        self._last_llm_wall = now_w
        self._llm_called_once = True
        self._pending_epoch = self._epoch
        self._pending_submitted_wall = now_w
        self._pending_prompt_hash = payload_sha256(user_p)

        def _call() -> Any:
            return self.llm.generate(
                system_prompt=sys_p,
                user_prompt=user_p,
                max_tokens=call_max,
                temperature=self.temperature,
                top_p=self.top_p,
                seed=seed,
                enable_thinking=self.enable_thinking,
            )

        if blocking:
            resp = _call()
            self._pending_future = Future()
            self._pending_future.set_result(resp)
            return self._poll_async_llm(obs, clock, budget, logger, instance_id, episode_id)

        self._pending_future = self._executor.submit(_call)
        return 0, 0

    def _compute_oracle_plan(self, env: DilatedKitchen, clock: Clock, ledger: Ledger) -> list[Action]:
        """Exhaustive order-permutation search in 10x symbolic world model (offline ceiling)."""
        open_ids = [od.order_id for od in env.orders.values() if od.status == "open"]
        perms = list(itertools.permutations(open_ids)) if len(open_ids) <= 4 else [tuple(open_ids)]
        # Also test dropping 1 order (sacrifice) for multi-order instances
        candidates: list[tuple[list[str], set[str]]] = [(list(p), set()) for p in perms]
        if len(open_ids) >= 2:
            for drop_id in open_ids:
                rem = [x for x in open_ids if x != drop_id]
                for p in itertools.permutations(rem):
                    candidates.append((list(p), {drop_id}))

        best_u = -1e9
        best_trace: list[Action] = []
        for prio, sac in candidates:
            sim = env.clone()
            b_sim = GridSafetyBarrier(margin_s=0.40)
            trace: list[Action] = []
            for _ in range(120):
                if sim.terminal:
                    break
                sobs = sim.observe()
                chk = b_sim.check_now(sobs)
                if chk.preempt and chk.backup_actions:
                    act = chk.backup_actions[0]
                else:
                    plan = self.planner.next_action_plan(sobs, b_sim, llm_priority=prio, llm_sacrifice=sac, max_len=2)
                    act = plan[0] if plan else Action("WAIT")
                    chk2 = b_sim.check_action_safe(sobs, act)
                    if chk2.preempt and chk2.backup_actions:
                        act = chk2.backup_actions[0]
                if act.to_str() not in sobs.legal_actions:
                    act = Action("WAIT")
                t_s0 = time.perf_counter()
                sim.apply(act)
                dt_w = max(1e-6, time.perf_counter() - t_s0)
                b_sim.record_action_dispatched(act, sim.t_sim)
                st = clock.advance_sim(act.duration_sim(), cpu_us=int(dt_w * 1_000_000))
                ledger.record("sim_step", st, cpu_us=int(dt_w * 1_000_000), dt_sim=act.duration_sim(), dt_wall=dt_w)
                trace.append(act)
            g = sim.grade()
            if g.u_ep > best_u:
                best_u = g.u_ep
                best_trace = trace
        return best_trace

    def _legacy_a8_chunk(
        self, env: DilatedKitchen, obs: Observation, clock: Clock, ledger: Ledger, rng: random.Random
    ) -> list[Action]:
        """Pilot v2 A8-style fixed heuristic rollout chunk (no EDF interleaving)."""
        sim = env.clone()
        plan: list[Action] = []
        k = self.cfg.fixed_chunk_steps
        for _ in range(k):
            if sim.terminal:
                break
            legal = sim.legal_actions()
            if not legal:
                break
            chosen = self._legacy_greedy_step(sim, legal, rng)
            plan.append(chosen)
            t_s0 = time.perf_counter()
            sim.apply(chosen)
            dt_w = max(1e-6, time.perf_counter() - t_s0)
            st = clock.advance_sim(chosen.duration_sim(), cpu_us=int(dt_w * 1_000_000))
            ledger.record("sim_step", st, cpu_us=int(dt_w * 1_000_000), dt_sim=chosen.duration_sim(), dt_wall=dt_w)
        return plan or [Action("WAIT")]

    @staticmethod
    def _legacy_greedy_step(sim: DilatedKitchen, legal: list[Action], rng: random.Random) -> Action:
        for kind in ("SERVE", "ASSEMBLE"):
            for a in legal:
                if a.kind == kind:
                    return a
        for a in legal:
            if a.kind == "COOK_STOP" and a.arg1 in sim.stations:
                st = sim.stations[a.arg1]
                if st.occupant and st.occupant in sim.objects:
                    obj = sim.objects[st.occupant]
                    if obj.cook_started is not None and (sim.t_sim - obj.cook_started) >= sim._cook_done_s - 0.5:
                        return a
        for a in legal:
            if a.kind in ("CUT", "COOK_START"):
                return a
        open_ods = [od for od in sim.orders.values() if od.status == "open"]
        tpos = sim._next_subgoal_pos(open_ods) if open_ods else None
        if tpos is not None:
            for a in legal:
                if a.kind == "PLACE" and sim.agent_pos == tpos and sim.inventory:
                    st = sim._station_at(tpos)
                    if st and st.kind != "pantry":
                        return a
                if a.kind == "PICK" and sim.agent_pos == tpos and len(sim.inventory) < 2:
                    st = sim._station_at(tpos)
                    if st and (st.kind == "pantry" or (st.kind in ("board", "stove") and st.occupant)):
                        return a
            x, y = sim.agent_pos
            best = min(
                (a for a in legal if a.kind == "MOVE" and a.arg1 in ("N", "S", "E", "W")),
                key=lambda a: abs(x + {"N": 0, "S": 0, "E": 1, "W": -1}[a.arg1] - tpos[0])
                + abs(y + {"N": -1, "S": 1, "E": 0, "W": 0}[a.arg1] - tpos[1]),
                default=None,
            )
            if best is not None:
                return best
        return Action("WAIT")

    def act_kitchen(
        self,
        env: DilatedKitchen,
        obs: Observation,
        clock: Clock,
        ledger: Ledger,
        budget: Budget,
        logger: EventLogger | None,
        instance_id: str,
        episode_id: str,
    ) -> ActionProposal:
        self.timebase.assert_execution_clock()
        if episode_id != self._current_ep_id:
            self.reset_episode(episode_id)

        obs_stamp = clock.stamp()
        decision_ts = obs_stamp.wall_s
        tok_in = 0
        tok_out = 0
        sim_steps = 0

        # Offline clairvoyant ceiling arm
        if self.cfg.oracle_clairvoyant:
            if not self._oracle_plan:
                before_steps = len(ledger.entries)
                self._oracle_plan = self._compute_oracle_plan(env, clock, ledger)
                sim_steps = len(ledger.entries) - before_steps
            act = self._oracle_plan.pop(0) if self._oracle_plan else Action("WAIT")
            if act.to_str() not in obs.legal_actions:
                act = Action("WAIT")
            commit_stamp = clock.stamp()
            return ActionProposal(
                action=act,
                value=env.heuristic_value(),
                reasoning="oracle_clairvoyant",
                obs_ts=obs_stamp.wall_s,
                decision_ts=decision_ts,
                commit_ts=commit_stamp.wall_s,
                sim_steps_run=sim_steps,
                strategy_type="oracle_clairvoyant",
            )

        # 0. Collect any finished async System-2 plan without blocking
        ti, to = self._poll_async_llm(obs, clock, budget, logger, instance_id, episode_id)
        tok_in += ti
        tok_out += to

        # 1. Non-maskable Safety Barrier reflex check (0ms LLM cost!)
        chk = self.barrier.check_now(obs)
        if chk.preempt and chk.backup_actions:
            if self.cfg.shadow_shield:
                self.barrier.shadow_would_be_preempts += 1
            elif self.cfg.shield:
                self.barrier.preempt_count += 1
                self._chunk_queue = list(chk.backup_actions[1:])
                act = chk.backup_actions[0]
                if act.to_str() not in obs.legal_actions:
                    act = Action("WAIT")
                commit_stamp = clock.stamp()
                return ActionProposal(
                    action=act,
                    value=env.heuristic_value(),
                    reasoning=chk.reason,
                    obs_ts=obs_stamp.wall_s,
                    decision_ts=decision_ts,
                    commit_ts=commit_stamp.wall_s,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    strategy_type="shield_preempt",
                )

        # 2. If chunk queue is empty, replan (async non-blocking for edf_async, blocking for legacy A8)
        if not self._chunk_queue:
            if self.cfg.llm:
                if self.cfg.edf_async:
                    # Non-blocking background System-2 trigger (System-1 never stalls!)
                    ti2, to2 = self._maybe_trigger_llm(
                        obs, budget, instance_id, blocking=False, clock=clock, logger=logger, episode_id=episode_id
                    )
                    tok_in += ti2
                    tok_out += to2
                else:
                    # Legacy blocking A8 call
                    ti2, to2 = self._maybe_trigger_llm(
                        obs, budget, instance_id, blocking=True, clock=clock, logger=logger, episode_id=episode_id
                    )
                    tok_in += ti2
                    tok_out += to2

            before_steps = len(ledger.entries)
            if self.cfg.edf_async:
                raw_plan = self.planner.next_action_plan(
                    obs,
                    self.barrier,
                    llm_priority=self._llm_priority or None,
                    llm_sacrifice=self._llm_sacrifice or None,
                    max_len=8,
                )
                # Fast symbolic lookahead verification step in 10x world model
                sim = env.clone()
                for a in raw_plan[:4]:
                    if sim.terminal:
                        break
                    t_s0 = time.perf_counter()
                    sim.apply(a)
                    dt_w = max(1e-6, time.perf_counter() - t_s0)
                    st = clock.advance_sim(a.duration_sim(), cpu_us=int(dt_w * 1_000_000))
                    ledger.record("sim_step", st, cpu_us=int(dt_w * 1_000_000), dt_sim=a.duration_sim(), dt_wall=dt_w)
            else:
                rng = random.Random(deterministic_seed(self.arm_id, instance_id, self._decision_idx + 1))
                raw_plan = self._legacy_a8_chunk(env, obs, clock, ledger, rng)
            sim_steps = len(ledger.entries) - before_steps

            if self.cfg.adaptive_chunk:
                h_s = self.chunker.horizon_s(obs, self.barrier, latency_p95=self._latency_p95())
                self._chunk_queue = self.chunker.truncate_by_time(raw_plan, h_s)
            else:
                self._chunk_queue = raw_plan[: self.cfg.fixed_chunk_steps]

        # 3. Pop next action and run predictive single-step CBF safety check
        act = self._chunk_queue.pop(0) if self._chunk_queue else Action("WAIT")
        if act.to_str() not in obs.legal_actions:
            # Re-derive clean single step if stale cached action became illegal
            self._chunk_queue.clear()
            fallback = (
                self.planner.next_action_plan(obs, self.barrier, self._llm_priority or None, self._llm_sacrifice or None, 2)
                if self.cfg.edf_async
                else [Action("WAIT")]
            )
            act = fallback[0] if fallback and fallback[0].to_str() in obs.legal_actions else Action("WAIT")

        pred_chk = self.barrier.check_action_safe(obs, act)
        if pred_chk.preempt and pred_chk.backup_actions:
            if self.cfg.shadow_shield:
                self.barrier.shadow_would_be_preempts += 1
            elif self.cfg.shield:
                self.barrier.preempt_count += 1
                self._chunk_queue = list(pred_chk.backup_actions[1:])
                act = pred_chk.backup_actions[0]
                if act.to_str() not in obs.legal_actions:
                    act = Action("WAIT")

        commit_stamp = clock.stamp()
        return ActionProposal(
            action=act,
            value=env.heuristic_value(),
            reasoning="realtime_control",
            obs_ts=obs_stamp.wall_s,
            decision_ts=decision_ts,
            commit_ts=commit_stamp.wall_s,
            tokens_in=tok_in,
            tokens_out=tok_out,
            sim_steps_run=sim_steps,
            strategy_type="realtime_control",
        )

    def notify_action_applied(self, action: Action, t_sim_after: float) -> None:
        self.barrier.record_action_dispatched(action, t_sim_after)
