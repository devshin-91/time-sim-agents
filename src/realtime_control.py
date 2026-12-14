"""Realtime control layer for DilatedKitchen-style asynchronous kitchen domains.

This module is a dependency-free reference implementation of the four
controllers described in the accompanying design note:

  (i)   SafetyBarrier            -- discrete-time CBF-style reflex shield
  (ii)  EventTriggeredChunker    -- hazard-aware, time-indexed chunk horizon
  (iii) EDFScheduler             -- deadline-aware, pot-aware pipelining
  (iv)  AsyncPlannerGateway      -- System-2 admission control for System-1

Design contract ("no cheating"):
  * Execution always runs on the external 1x clock.  ``Timebase`` exposes a
    separate 10x prediction clock that may only be used inside a planner's
    model; ``Timebase.assert_execution_clock`` guards the executor path.
  * The shield only consumes agent-observable information: the local
    monotonic clock, the command history it issued, the current pose and the
    (possibly stale) pot observations.  It never reads environment internals.
  * All durations come from the single action table below, shared by every
    arm of the ablation.

The module is intentionally small and side-effect free so that it can be
unit-tested and dropped into ``time-sim-agents/src/`` next to ``env.py``.
Run ``python src/realtime_control.py`` for a worked demo.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 0. Action alphabet -- identical to time-sim-agents/src/env.py
# ---------------------------------------------------------------------------

ACTION_DURATIONS: Dict[str, float] = {
    "MOVE": 0.5,
    "PICK": 0.25,
    "PLACE": 0.25,
    "CUT": 2.0,
    "COOK_START": 0.25,
    "COOK_STOP": 0.25,
    "ASSEMBLE": 1.0,
    "SERVE": 0.5,
    "WAIT": 1.0,
}

# Hazard model of the pot (seconds after COOK_START completes / begins).
DONENESS_AFTER = 8.0
BURN_AFTER = 10.0

# Nominal order chain used by the EDF helper (all values from the table).
PREP_BEFORE_COOK = (
    ACTION_DURATIONS["PICK"]
    + ACTION_DURATIONS["MOVE"]
    + ACTION_DURATIONS["CUT"]
    + ACTION_DURATIONS["MOVE"]
)  # 3.25 s
TAIL_AFTER_COOK_START = (
    ACTION_DURATIONS["COOK_START"]
    + DONENESS_AFTER
    + ACTION_DURATIONS["COOK_STOP"]
    + ACTION_DURATIONS["ASSEMBLE"]
    + ACTION_DURATIONS["SERVE"]
)  # 10.0 s


# ---------------------------------------------------------------------------
# 1. Timebase
# ---------------------------------------------------------------------------


class Timebase:
    """Two clocks, one truth.

    ``execution`` is the external wall clock (always 1.0x).  ``prediction`` is
    the planner's internal simulator speed (10x in the pilot).  Only the
    planner model may read ``prediction``; the executor and the shield must
    read ``execution``.
    """

    def __init__(self, now: float = 0.0, execution_speed: float = 1.0,
                 prediction_speed: float = 10.0) -> None:
        self.now = now
        self.execution_speed = execution_speed
        self.prediction_speed = prediction_speed

    def advance(self, seconds: float, *, predicted: bool = False) -> float:
        if not predicted:
            self.assert_execution_clock()
        self.now += seconds
        return self.now

    def assert_execution_clock(self) -> None:
        if self.execution_speed != 1.0:
            raise RuntimeError(
                "execution clock must be 1.0x; the 10x clock is planner-only"
            )


# ---------------------------------------------------------------------------
# 2. Basic data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Action:
    kind: str
    target: Optional[str] = None
    order_id: Optional[str] = None

    def duration(self) -> float:
        return ACTION_DURATIONS[self.kind]

    def __str__(self) -> str:  # compact logs
        bits = [self.kind]
        if self.target:
            bits.append(self.target)
        if self.order_id:
            bits.append(self.order_id)
        return ":".join(bits)


@dataclass
class PotState:
    pot_id: str
    cooking: bool = False
    started_at: Optional[float] = None  # local monotonic time of COOK_START
    stop_issued: bool = False

    def copy(self) -> "PotState":
        return PotState(self.pot_id, self.cooking, self.started_at, self.stop_issued)


@dataclass
class OrderState:
    order_id: str
    deadline: float
    value: float = 1.0
    expired: bool = False
    served: bool = False
    abandoned: bool = False
    cooking_pot: Optional[str] = None
    stages_done: Tuple[str, ...] = ()


@dataclass
class Snapshot:
    """Immutable-enough view handed from the executor to the controller."""

    now: float
    agent_at: str
    pots: Dict[str, PotState] = field(default_factory=dict)
    orders: Dict[str, OrderState] = field(default_factory=dict)
    observed_pot_timers: Dict[str, float] = field(default_factory=dict)
    queue_seconds: float = 0.0

    def copy(self) -> "Snapshot":
        return Snapshot(
            now=self.now,
            agent_at=self.agent_at,
            pots={k: v.copy() for k, v in self.pots.items()},
            orders=dict(self.orders),
            observed_pot_timers=dict(self.observed_pot_timers),
            queue_seconds=self.queue_seconds,
        )


def travel_time(agent_at: str, target: str) -> float:
    """Time to reach ``target`` from the current station (one MOVE at most)."""
    if agent_at == target:
        return 0.0
    return ACTION_DURATIONS["MOVE"]


# ---------------------------------------------------------------------------
# 3. (i) Safety barrier / reflex shield
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BarrierConfig:
    burn_deadline: float = BURN_AFTER      # hard deadline
    doneness: float = DONENESS_AFTER       # quality target, NOT a stop deadline
    stop_duration: float = ACTION_DURATIONS["COOK_STOP"]
    margin: float = 0.25                  # actuation / model margin
    trigger_epsilon: float = 0.05
    tolerance_observed: float = 0.10


@dataclass(frozen=True)
class Admission:
    accepted: Tuple[Action, ...]
    rejected: Tuple[Action, ...]
    preempt: bool
    reason: str
    cause_pot: Optional[str] = None
    h_end: float = math.inf


class SafetyBarrier:
    """Discrete-time CBF-style filter over the committed action prefix.

    Barrier for pot p::

        h_p(x) = D_burn - tau_p - travel(q, p) - t_stop - margin

    where ``tau_p`` is a *lower bound* on the pot timer maintained from the
    local command clock (never from a stale observation), ``q`` is the agent
    pose and ``t_stop`` is the COOK_STOP duration.  The safe set is
    ``h_p >= 0`` for every pot.  The filter admits an action only if the
    successor state stays in the safe set; otherwise it truncates the chunk
    and hands back the backup sequence (MOVE-to-pot, COOK_STOP).

    The observed pot timer is used only as a *conservative* cross-check:
    ``tau_p = max(local_estimate, observed_timer)``.
    """

    def __init__(self, config: BarrierConfig = BarrierConfig()) -> None:
        self.cfg = config

    # -- estimation ---------------------------------------------------------

    def timer_lower_bound(self, pot: PotState, snap: Snapshot) -> float:
        if pot.started_at is None:
            # Unknown start: assume the worst rather than trusting a stale value.
            return self.cfg.burn_deadline
        local = snap.now - pot.started_at
        observed = snap.observed_pot_timers.get(pot.pot_id, -math.inf)
        return max(local, observed)

    def h(self, pot: PotState, snap: Snapshot) -> float:
        if not pot.cooking:
            return math.inf
        tau = self.timer_lower_bound(pot, snap)
        travel = travel_time(snap.agent_at, pot.pot_id)
        return (self.cfg.burn_deadline - tau - travel
                - self.cfg.stop_duration - self.cfg.margin)

    def next_check_time(self, pot: PotState, snap: Snapshot) -> float:
        """Self-triggered deadline: when h would hit zero if nothing changes."""
        if not pot.cooking or pot.started_at is None:
            return math.inf
        travel = travel_time(snap.agent_at, pot.pot_id)
        return (pot.started_at + self.cfg.burn_deadline - travel
                - self.cfg.stop_duration - self.cfg.margin)

    def most_urgent(self, snap: Snapshot) -> Optional[str]:
        best: Optional[str] = None
        best_h = math.inf
        for pid, pot in snap.pots.items():
            h = self.h(pot, snap)
            if h < best_h:
                best, best_h = pid, h
        if best is not None and best_h <= self.cfg.trigger_epsilon:
            return best
        return None

    # -- backup -------------------------------------------------------------

    def backup_sequence(self, snap: Snapshot, pot_id: str,
                        prefix: Sequence[Action] = ()) -> Tuple[Action, ...]:
        pose = snap.agent_at
        for a in prefix:
            if a.kind == "MOVE" and a.target:
                pose = a.target
        seq: List[Action] = []
        if pose != pot_id:
            seq.append(Action("MOVE", target=pot_id))
        seq.append(Action("COOK_STOP", target=pot_id))
        return tuple(seq)

    # -- predictive prefix check -------------------------------------------

    def admit(self, chunk: Sequence[Action], snap: Snapshot) -> Admission:
        pose = snap.agent_at
        timers: Dict[str, float] = {
            pid: self.timer_lower_bound(pot, snap)
            for pid, pot in snap.pots.items() if pot.cooking
        }
        accepted: List[Action] = []
        for i, action in enumerate(chunk):
            dur = action.duration()
            pose_after = action.target if action.kind == "MOVE" else pose
            # Check every active pot over this action.  h is monotone on the
            # action interval, so the end-of-action value is the minimum.
            for pid, timer in timers.items():
                if action.kind == "COOK_STOP" and action.target == pid:
                    continue
                h_after = (self.cfg.burn_deadline - (timer + dur)
                           - travel_time(pose_after, pid)
                           - self.cfg.stop_duration - self.cfg.margin)
                if h_after < 0.0:
                    return Admission(
                        accepted=tuple(accepted),
                        rejected=tuple(chunk[i:]),
                        preempt=True,
                        reason=f"burn_deadline:pot={pid}:h_after={h_after:+.3f}",
                        cause_pot=pid,
                        h_end=h_after,
                    )
            # Execute the action in the shield's internal model.
            for pid in list(timers):
                timers[pid] += dur
            if action.kind == "COOK_START":
                pid = action.target or "pot"
                # Conservative: the timer is assumed to run from the start of
                # the COOK_START action, not from its completion.
                timers[pid] = dur
            elif action.kind == "COOK_STOP":
                timers.pop(action.target or "pot", None)
            if action.kind == "MOVE":
                pose = action.target or pose
            accepted.append(action)
        h_end = min(
            (self.cfg.burn_deadline - timer - travel_time(pose, pid)
             - self.cfg.stop_duration - self.cfg.margin)
            for pid, timer in timers.items()
        ) if timers else math.inf
        return Admission(tuple(accepted), (), False, "ok", None, h_end)


# ---------------------------------------------------------------------------
# 4. (ii) Event-triggered adaptive chunking
# ---------------------------------------------------------------------------


class TriggerClass(IntEnum):
    SAFETY = 0   # non-maskable
    DEADLINE = 1
    QUALITY = 2
    PLAN = 3


@dataclass(frozen=True)
class Trigger:
    name: str
    klass: TriggerClass
    at: float

    @property
    def maskable(self) -> bool:
        return self.klass != TriggerClass.SAFETY


@dataclass(frozen=True)
class ChunkerConfig:
    h_min: float = 0.5
    h_max: float = 3.0
    alpha: float = 0.6          # fraction of usable hazard slack
    reserve: float = 0.20       # preemption reserve
    hysteresis: float = 0.10
    min_dwell_actions: int = 1
    cooldown: float = 0.5
    commit_window: int = 1


class EventTriggeredChunker:
    """Time-indexed chunk horizon H(t).

    The pilot uses a fixed 5-step horizon.  Five steps is 1.25 s in the best
    case and 10.0 s in the worst case because the action alphabet is
    non-uniform; the hazard window (doneness -> burn) is only 2.0 s.  We
    therefore budget in seconds and convert to a step prefix afterwards.

    ``H(t) = clamp(alpha * (tau_hazard - tau_infer - reserve), H_min, H_max)``
    with ``tau_hazard`` the time to the nearest hazard (burn, order deadline,
    doneness) and ``tau_infer`` the p95 of recent planner latency.  The
    ``tau_infer`` term is the RTC condition ``d <= s`` expressed in seconds:
    the committed chunk must be long enough to cover the next inference, or
    the planner must rely on prefix-preserving asynchronous execution.
    """

    def __init__(self, config: ChunkerConfig, barrier: SafetyBarrier) -> None:
        self.cfg = config
        self.barrier = barrier

    def hazard_distance(self, snap: Snapshot) -> float:
        d = math.inf
        for pid, pot in snap.pots.items():
            if not pot.cooking:
                continue
            tau = self.barrier.timer_lower_bound(pot, snap)
            travel = travel_time(snap.agent_at, pid)
            d = min(d, max(0.0, self.barrier.cfg.doneness - tau))
            d = min(d, self.barrier.cfg.burn_deadline - tau - travel
                    - self.barrier.cfg.stop_duration - self.barrier.cfg.margin)
        for order in snap.orders.values():
            if order.expired or order.served or order.abandoned:
                continue
            d = min(d, max(0.0, order.deadline - snap.now))
        return max(0.0, d)

    def horizon(self, snap: Snapshot, latency_p95: float) -> float:
        tau = self.hazard_distance(snap)
        raw = self.cfg.alpha * (tau - latency_p95 - self.cfg.reserve)
        return min(max(raw, self.cfg.h_min), self.cfg.h_max)

    def truncate(self, plan: Sequence[Action], horizon: float,
                 snap: Snapshot) -> Tuple[Action, ...]:
        out: List[Action] = []
        t = 0.0
        for action in plan:
            if out and t + action.duration() > horizon:
                break
            out.append(action)
            t += action.duration()
            if t >= horizon:
                break
        return tuple(out)

    @staticmethod
    def classify(name: str) -> TriggerClass:
        if name.startswith(("barrier", "burn", "state_mismatch")):
            return TriggerClass.SAFETY
        if name.startswith(("deadline", "order_expiry")):
            return TriggerClass.DEADLINE
        if name.startswith(("pot_ready", "doneness")):
            return TriggerClass.QUALITY
        return TriggerClass.PLAN

    def should_interrupt(self, trigger: Trigger, now: float,
                         last_preempt_at: float,
                         actions_since_preempt: int) -> bool:
        if trigger.klass == TriggerClass.SAFETY:
            return True
        if now - last_preempt_at < self.cfg.cooldown:
            return False
        if actions_since_preempt < self.cfg.min_dwell_actions:
            return False
        return True


# ---------------------------------------------------------------------------
# 5. (iii) EDF + pipelined scheduler
# ---------------------------------------------------------------------------


class EDFScheduler:
    """Deadline-aware helper for pot and agent allocation.

    EDF is optimal for preemptive single-machine scheduling with release
    times and deadlines, but *not* for the precedence-constrained, two-
    resource problem here.  It is therefore used as the priority heuristic
    inside a bounded rollout (see the design note), never as a claimed
    optimum.  The backward pass below gives each order an intermediate
    deadline, following the intermediate-deadline idea used by RED for
    DAG workloads (arXiv:2308.15368).
    """

    def __init__(self, pot_occupancy: float = 8.5,
                 prep: float = PREP_BEFORE_COOK,
                 tail: float = TAIL_AFTER_COOK_START) -> None:
        self.pot_occupancy = pot_occupancy
        self.prep = prep
        self.tail = tail

    def latest_cook_start(self, order: OrderState, now: float,
                          at_pot: bool = False) -> float:
        travel = 0.0 if at_pot else ACTION_DURATIONS["MOVE"]
        return order.deadline - self.tail - travel

    def laxity(self, order: OrderState, now: float,
               at_pot: bool = False) -> float:
        return self.latest_cook_start(order, now, at_pot) - now

    def priority_key(self, order: OrderState, now: float) -> Tuple:
        lax = self.laxity(order, now)
        # 0 = must act now, 1 = normal; tie-break by deadline then value.
        return (0 if lax <= self.prep else 1, order.deadline, -order.value)

    def pot_sequence(self, orders: Iterable[OrderState], now: float
                     ) -> List[Dict[str, object]]:
        """Analytic feasibility check: can the pot serve these orders?

        Each row is ``{order, start, latest, feasible, slack}``.  Infeasible
        orders should be sacrificed explicitly (abandon / stop pot early)
        instead of letting all of them expire.
        """
        live = [o for o in orders if not (o.expired or o.served or o.abandoned)]
        queue = sorted(live, key=lambda o: self.latest_cook_start(o, now))
        pot_free = now
        rows: List[Dict[str, object]] = []
        for order in queue:
            start = max(pot_free, now + self.prep)
            latest = self.latest_cook_start(order, now)
            feasible = start <= latest
            rows.append({
                "order": order.order_id,
                "start": round(start, 3),
                "latest": round(latest, 3),
                "slack": round(latest - start, 3),
                "feasible": feasible,
            })
            if feasible:
                pot_free = start + self.pot_occupancy
            else:
                # A doomed order must not consume the pot.
                pot_free = max(pot_free, now + self.prep)
        return rows


# ---------------------------------------------------------------------------
# 6. (iv) Async dual-system gateway
# ---------------------------------------------------------------------------


@dataclass
class Plan:
    actions: Tuple[Action, ...]
    epoch: int
    created_at: float
    latency: float
    note: str = ""


class AsyncPlannerGateway:
    """Admission control between System 2 (LLM) and System 1 (reflex).

    Rules:
      1. epoch must be newer than the committed plan (no stale plan wins),
      2. the new plan must preserve the already-committed prefix
         (the RTC "freeze the guaranteed prefix" rule, arXiv:2506.07339),
      3. the plan must pass the barrier's predictive prefix check,
      4. the commit window must have elapsed (anti-churn, BRACE-style,
         arXiv:2608.01428).
    """

    def __init__(self, commit_window_actions: int = 1) -> None:
        self.pending: Optional[Plan] = None
        self.committed_epoch = -1
        self.actions_since_switch = 10 ** 9
        self.commit_window_actions = commit_window_actions
        self.latencies: List[float] = []

    def submit(self, plan: Plan) -> None:
        if self.pending is None or plan.epoch > self.pending.epoch:
            self.pending = plan
        self.latencies.append(plan.latency)

    def staleness_bound(self, quantile: float = 0.95) -> float:
        if not self.latencies:
            return 0.0
        xs = sorted(self.latencies)
        idx = min(len(xs) - 1, max(0, int(math.ceil(quantile * len(xs))) - 1))
        return xs[idx]

    def admit(self, plan: Plan, snap: Snapshot, barrier: SafetyBarrier,
              committed_prefix: Sequence[Action]) -> Tuple[bool, str]:
        if plan.epoch <= self.committed_epoch:
            return False, "stale_epoch"
        if not plan.actions:
            return False, "empty_plan"
        prefix = tuple(committed_prefix)
        if tuple(plan.actions[:len(prefix)]) != prefix:
            return False, "prefix_violation"
        admission = barrier.admit(plan.actions, snap)
        if admission.preempt:
            return False, f"barrier_reject:{admission.reason}"
        if self.actions_since_switch < self.commit_window_actions:
            return False, "commit_window"
        return True, "ok"


# ---------------------------------------------------------------------------
# 7. Orchestration
# ---------------------------------------------------------------------------


@dataclass
class AblationFlags:
    shield: bool = True
    adaptive_chunk: bool = True
    edf_async: bool = True
    shadow_shield: bool = False
    llm: bool = True


@dataclass
class ControllerConfig:
    barrier: BarrierConfig = field(default_factory=BarrierConfig)
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)


@dataclass
class Decision:
    dispatch: Tuple[Action, ...]
    preempt: bool = False
    replan: bool = False
    reason: str = ""


@dataclass
class Telemetry:
    now: float
    horizon: float
    hazard: float
    h_min: float
    preempt: bool
    reason: str
    shadow: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "t": round(self.now, 3),
            "H": round(self.horizon, 3),
            "tau_haz": round(self.hazard, 3),
            "h_min": (None if math.isinf(self.h_min) else round(self.h_min, 3)),
            "preempt": self.preempt,
            "reason": self.reason,
            "shadow": self.shadow,
        }


class RealtimeController:
    """System-1 loop: barrier first, then plan admission, then chunking."""

    def __init__(self, config: Optional[ControllerConfig] = None,
                 flags: Optional[AblationFlags] = None) -> None:
        self.cfg = config or ControllerConfig()
        self.flags = flags or AblationFlags()
        self.barrier = SafetyBarrier(self.cfg.barrier)
        self.chunker = EventTriggeredChunker(self.cfg.chunker, self.barrier)
        self.scheduler = EDFScheduler()
        self.gateway = AsyncPlannerGateway(self.cfg.chunker.commit_window)
        self.current_plan: Optional[Plan] = None
        self.committed_prefix: List[Action] = []
        self.last_preempt_at = -math.inf
        self.actions_since_preempt = 10 ** 9
        self.shadow_log: List[Dict[str, object]] = []
        self.telemetry: List[Telemetry] = []

    def tick(self, snap: Snapshot, latency_p95: float = 0.7) -> Decision:
        h_min = min((self.barrier.h(p, snap) for p in snap.pots.values()),
                    default=math.inf)
        # 1. Non-maskable reflex.
        urgent = self.barrier.most_urgent(snap)
        if urgent is not None:
            backup = self.barrier.backup_sequence(snap, urgent)
            if self.flags.shadow_shield:
                self.shadow_log.append({"t": snap.now, "pot": urgent,
                                        "h": h_min,
                                        "backup": [str(a) for a in backup]})
            elif self.flags.shield:
                self.last_preempt_at = snap.now
                self.actions_since_preempt = 0
                self.current_plan = None
                self.committed_prefix = []
                self.telemetry.append(Telemetry(snap.now, 0.0,
                                                self.chunker.hazard_distance(snap),
                                                h_min, True, f"barrier:{urgent}"))
                return Decision(backup, preempt=True, replan=True,
                                reason=f"barrier:{urgent}:h={h_min:+.3f}")
        # 2. Admit a pending System-2 plan.
        if self.flags.edf_async and self.gateway.pending is not None:
            ok, why = self.gateway.admit(self.gateway.pending, snap,
                                         self.barrier,
                                         tuple(self.committed_prefix))
            if ok:
                self.current_plan = self.gateway.pending
                self.gateway.committed_epoch = self.current_plan.epoch
                self.gateway.pending = None
                self.gateway.actions_since_switch = 0
                self.committed_prefix = []
        # 3. Nothing to execute -> ask System 2.
        if self.current_plan is None or not self.current_plan.actions:
            self.telemetry.append(Telemetry(snap.now, 0.0,
                                            self.chunker.hazard_distance(snap),
                                            h_min, False, "no_plan"))
            return Decision((), replan=True, reason="no_plan")
        # 4. Time-indexed horizon.
        tau = self.chunker.hazard_distance(snap)
        horizon = (self.chunker.horizon(snap, latency_p95)
                   if self.flags.adaptive_chunk else self.cfg.chunker.h_max)
        chunk = self.chunker.truncate(self.current_plan.actions, horizon, snap)
        # 5. Predictive barrier filter.
        if self.flags.shield:
            adm = self.barrier.admit(chunk, snap)
        else:
            adm = Admission(tuple(chunk), (), False, "shield_off", None,
                            math.inf)
        dispatch: List[Action] = list(adm.accepted)
        preempt = adm.preempt
        if preempt and adm.cause_pot:
            dispatch.extend(self.barrier.backup_sequence(
                snap, adm.cause_pot, tuple(dispatch)))
        # 6. Consume.
        self.current_plan = Plan(
            actions=self.current_plan.actions[len(dispatch):]
            if not preempt else (),
            epoch=self.current_plan.epoch,
            created_at=self.current_plan.created_at,
            latency=self.current_plan.latency,
        )
        self.committed_prefix.extend(dispatch)
        self.gateway.actions_since_switch += len(dispatch)
        self.actions_since_preempt += len(dispatch)
        self.telemetry.append(Telemetry(snap.now, horizon, tau, h_min,
                                        preempt, adm.reason))
        return Decision(tuple(dispatch), preempt=preempt,
                        replan=preempt or not self.current_plan.actions,
                        reason=adm.reason)


# ---------------------------------------------------------------------------
# 8. Demo
# ---------------------------------------------------------------------------


def _demo() -> None:
    print("== DilatedKitchen realtime-control demo ==")
    now = 6.5
    snap = Snapshot(
        now=now,
        agent_at="prep",
        pots={"pot": PotState("pot", cooking=True, started_at=0.0)},
        orders={
            "o1": OrderState("o1", deadline=16.0),
            "o2": OrderState("o2", deadline=22.0),
            "o3": OrderState("o3", deadline=30.0),
        },
        observed_pot_timers={"pot": 5.8},  # stale observation
    )
    barrier = SafetyBarrier()
    print(f"local timer lower bound = {barrier.timer_lower_bound(snap.pots['pot'], snap):.2f}s "
          f"(observed {snap.observed_pot_timers['pot']}s)")
    print(f"h(pot) = {barrier.h(snap.pots['pot'], snap):+.2f}s "
          f"-> latest safe issue at t={barrier.next_check_time(snap.pots['pot'], snap):.2f}s")

    chunk = tuple(Action("WAIT") for _ in range(5))
    adm = barrier.admit(chunk, snap)
    print(f"admit 5xWAIT @t={now}: accepted={[str(a) for a in adm.accepted]} "
          f"preempt={adm.preempt} reason={adm.reason}")

    chunker = EventTriggeredChunker(ChunkerConfig(), barrier)
    tau = chunker.hazard_distance(snap)
    h = chunker.horizon(snap, latency_p95=0.7)
    print(f"hazard distance tau={tau:.2f}s -> adaptive horizon H={h:.2f}s "
          f"-> truncated plan={[str(a) for a in chunker.truncate(chunk, h, snap)]}")

    sched = EDFScheduler()
    print("pot feasibility (one pot, deadlines 16/22/30):")
    for row in sched.pot_sequence(snap.orders.values(), now=0.0):
        print("  ", json.dumps(row, ensure_ascii=False))

    print("EDF priority keys:")
    for o in sorted(snap.orders.values(), key=lambda o: sched.priority_key(o, 0.0)):
        print(f"   {o.order_id}: latest_cook_start={sched.latest_cook_start(o, 0.0):.2f} "
              f"laxity={sched.laxity(o, 0.0):+.2f} key={sched.priority_key(o, 0.0)}")

    print("\n== controller tick: fixed k=5 chunk vs shield ==")
    ctrl = RealtimeController(flags=AblationFlags(adaptive_chunk=False))
    ctrl.current_plan = Plan(actions=tuple(Action("WAIT") for _ in range(5)),
                             epoch=1, created_at=now, latency=0.7)
    dec = ctrl.tick(snap, latency_p95=0.7)
    print("decision:", [str(a) for a in dec.dispatch],
          "preempt=", dec.preempt, "replan=", dec.replan, "reason=", dec.reason)
    print("telemetry:", [t.to_dict() for t in ctrl.telemetry])


if __name__ == "__main__":
    _demo()
