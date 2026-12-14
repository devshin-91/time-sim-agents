"""DilatedKitchen v2 — Stochastic Multi-Resource POMDP Environment (Axis 3).

Implements the L0 -> L4 progressive difficulty ladder:
- L0: Equal values, static arrivals, deterministic speed, no allergen traps (RuleOnly ~= Oracle).
- L1 (+a): Value-deadline conflict & stove saturation (breaks EDF).
- L2 (+b): Bursty Markov-modulated Poisson arrivals + VIP urgent orders.
- L3 (+c): Partial observability (hidden drifting stove speed theta, freshness phi, noisy temp);
           NEGATIVE CONTROL for LLM (no hidden semantic constraints in messages).
- L4 (+d): Full multi-resource coupling + hidden semantic constraints (allergens & VIP upgrades)
           disclosed ONLY via natural-language customer messages (tests A10_LLM_Hybrid vs ShuffledLLM).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Operation:
    resource: str
    duration: float


@dataclass
class Order:
    oid: int
    release: float
    deadline: float
    value: float
    ops: tuple[Operation, ...]
    items: tuple[str, ...] = ()
    vip: bool = False
    op_idx: int = 0
    op_left: float = 0.0
    completed_at: float | None = None
    substituted: bool = False
    inspected: bool = False
    quality: float = 1.0
    abandoned: bool = False


@dataclass
class Config:
    ladder_level: str = "L4"  # L0 | L1 | L2 | L3 | L4
    horizon: float = 120.0
    dt: float = 0.25
    resources: tuple[str, ...] = ("stove", "board", "agent")
    inventory_slots: int = 2
    speed_lo: float = 0.7
    speed_hi: float = 1.4
    speed_mu: float = 1.0
    speed_sigma: float = 0.18
    speed_drift: float = 0.05
    temp_burn: float = 230.0
    temp_ambient: float = 25.0
    doneness_max: float = 1.05
    burn_penalty: float = 5.0
    allergen_penalty: float = 10.0
    late_penalty: float = 0.4
    energy_cost: float = 0.01
    hold_cost: float = 0.01
    inspect_cost: float = 0.15
    substitute_cost: float = 0.10
    arrival_rate: float = 1.0 / 6.5
    burst_on: float = 2.2
    burst_off: float = 0.55
    burst_switch: float = 0.12
    vip_frac: float = 0.18
    high_value_frac: float = 0.28
    high_value: float = 6.0
    low_value: float = 1.0
    allergen_frac: float = 0.30

    @classmethod
    def for_level(cls, level: str, **overrides: Any) -> "Config":
        lvl = level.upper()
        if lvl not in {"L0", "L1", "L2", "L3", "L4"}:
            raise ValueError(f"Unknown ladder level: {level!r}")
        kw: dict[str, Any] = {"ladder_level": lvl}
        if lvl == "L0":
            kw.update(high_value=1.0, high_value_frac=0.0, vip_frac=0.0, speed_sigma=0.0, allergen_frac=0.0)
        elif lvl == "L1":
            kw.update(vip_frac=0.0, speed_sigma=0.0, allergen_frac=0.0)
        elif lvl == "L2":
            kw.update(speed_sigma=0.0, allergen_frac=0.0)
        elif lvl == "L3":
            # Negative control for semantic LLM: partial obs ON, semantic messages OFF
            kw.update(allergen_frac=0.0)
        kw.update(overrides)
        return cls(**kw)


@dataclass
class Hidden:
    speed: float
    freshness: dict[int, float] = field(default_factory=dict)
    special: dict[int, set[str]] = field(default_factory=dict)
    true_value: dict[int, float] = field(default_factory=dict)


@dataclass
class Obs:
    t: float
    stove_temp: float
    doneness: dict[int, float]
    messages: list[tuple[int, str]]
    inventory: list[str | None]
    queue: list[int]
    free: dict[str, bool]
    active: dict[str, int | None]
    inspected_freshness: dict[int, float] = field(default_factory=dict)


@dataclass
class Action:
    assign: dict[str, int | None] = field(default_factory=dict)
    heat: float = 0.0
    inspect: tuple[int, ...] = ()
    substitute: tuple[int, ...] = ()


@dataclass
class PreGeneratedOrder:
    release: float
    deadline: float
    public_value: float
    true_value: float
    ops: tuple[Operation, ...]
    items: tuple[str, ...]
    public_vip: bool
    hidden_vip: bool
    freshness: float
    special: frozenset[str]
    message: str


_ALLERGEN_TEMPLATES = (
    "심한 알레르기가 있어서 {item} 성분은 반드시 제외하고 대체해 주세요.",
    "손님이 {item} 알레르기 반응이 있으니 {item} 빼고 대체 재료로 조리 부탁드립니다.",
    "Notice: guest has severe {item} allergy — substitute {item} immediately.",
)
_VIP_TEMPLATES = (
    "중요 VIP 테이블 주문입니다. 최우선으로 제시간에 내어 주세요.",
    "Priority VIP reservation — strict deadline, high tip if on time.",
)
_NEUTRAL_TEMPLATES = (
    "천천히 맛있게 조리해 주세요.",
    "일반 테이블 주문입니다. 평소대로 준비 부탁드립니다.",
    "Standard seating order, no special restrictions.",
)


class DilatedKitchenV2:
    """Multi-resource stochastic POMDP kitchen with pre-sampled arrival tape for paired fairness."""

    def __init__(self, cfg: Config, seed: int = 0) -> None:
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._obs_rng = np.random.default_rng(seed + 10_007)
        self.orders: dict[int, Order] = {}
        self.hidden = Hidden(speed=cfg.speed_mu)
        self.active: dict[str, int | None] = {r: None for r in cfg.resources}
        self.inventory: list[str | None] = [None] * cfg.inventory_slots
        self.messages: list[tuple[int, str]] = []
        self.temp = cfg.temp_ambient
        self.heat = 0.0
        self.t = 0.0
        self.next_oid = 0
        self._total_orders = 0
        self._reward = 0.0
        self._value = 0.0
        self.burn_count = 0
        self.allergen_violations = 0
        self.served_count = 0
        self.on_time_count = 0
        self.vip_total = 0
        self.vip_served_on_time = 0
        self.preemption_count = 0
        self.inspected_freshness: dict[int, float] = {}

        # Pre-generate deterministic exogenous arrival & speed tape so ALL arms face
        # the exact same exogenous world (and Oracle_Clairvoyant has an exact ground-truth tape).
        self._schedule_tape: list[PreGeneratedOrder] = self._generate_tape(seed)
        self._speed_tape: list[float] = self._generate_speed_tape(seed)
        self._tape_cursor = 0
        self._step_idx = 0
        self._speed_override: float | None = None
        self.hidden.speed = self._speed_tape[0]
        # Release orders arriving at t <= 0
        self._release_due_orders()

    def _generate_speed_tape(self, seed: int) -> list[float]:
        cfg = self.cfg
        n_steps = int(round(cfg.horizon / cfg.dt)) + 2
        if cfg.ladder_level in {"L0", "L1", "L2"} or cfg.speed_sigma <= 0.0:
            return [cfg.speed_mu] * n_steps
        rng = np.random.default_rng(seed + 503)
        spd = float(np.clip(rng.normal(cfg.speed_mu, cfg.speed_sigma), cfg.speed_lo, cfg.speed_hi))
        tape = [spd]
        for _ in range(n_steps - 1):
            spd = spd + cfg.speed_drift * (cfg.speed_mu - spd) * cfg.dt + float(rng.normal(0.0, 0.05 * np.sqrt(cfg.dt)))
            spd = float(np.clip(spd, cfg.speed_lo, cfg.speed_hi))
            tape.append(spd)
        return tape

    def _generate_tape(self, seed: int) -> list[PreGeneratedOrder]:
        cfg = self.cfg
        lvl = cfg.ladder_level
        rng = np.random.default_rng(seed + 101)
        tape: list[PreGeneratedOrder] = []

        if lvl == "L0":
            # Static well-spaced easy orders -> EDF is near-optimal (H1)
            for k in range(8):
                rel = float(k * 13.0)
                cook = 6.0
                ops = (Operation("board", 2.0), Operation("stove", cook), Operation("agent", 1.5))
                tape.append(
                    PreGeneratedOrder(
                        release=rel,
                        deadline=rel + 18.0,
                        public_value=1.0,
                        true_value=1.0,
                        ops=ops,
                        items=("onion",),
                        public_vip=False,
                        hidden_vip=False,
                        freshness=1.0,
                        special=frozenset(),
                        message=_NEUTRAL_TEMPLATES[0],
                    )
                )
            return tape

        if lvl == "L1":
            # Deterministic bursts of value-deadline conflicts (witness structure W_a!)
            t_cur = 0.0
            while t_cur < cfg.horizon - 22.0:
                # 3 cheap tight-deadline orders + 1 high-value slightly-later order
                for j in range(3):
                    cook = float(rng.uniform(6.5, 8.5))
                    ops = (Operation("board", 2.0), Operation("stove", cook), Operation("agent", 1.25))
                    tape.append(
                        PreGeneratedOrder(
                            release=t_cur + 0.25 * j,
                            deadline=t_cur + cook + 4.5 + 1.5 * j,
                            public_value=cfg.low_value,
                            true_value=cfg.low_value,
                            ops=ops,
                            items=("onion",),
                            public_vip=False,
                            hidden_vip=False,
                            freshness=1.0,
                            special=frozenset(),
                            message=_NEUTRAL_TEMPLATES[j % len(_NEUTRAL_TEMPLATES)],
                        )
                    )
                cook_hi = float(rng.uniform(7.0, 9.0))
                ops_hi = (Operation("board", 2.0), Operation("stove", cook_hi), Operation("agent", 1.25))
                tape.append(
                    PreGeneratedOrder(
                        release=t_cur + 0.5,
                        deadline=t_cur + cook_hi + 12.5,
                        public_value=cfg.high_value,
                        true_value=cfg.high_value,
                        ops=ops_hi,
                        items=("tomato",),
                        public_vip=False,
                        hidden_vip=False,
                        freshness=1.0,
                        special=frozenset(),
                        message=_NEUTRAL_TEMPLATES[0],
                    )
                )
                t_cur += 24.0
            tape.sort(key=lambda x: x.release)
            return tape

        # L2 / L3 / L4: Markov-modulated bursty Poisson arrivals
        t_cur = 0.0
        burst = False
        while t_cur < cfg.horizon - 14.0:
            if rng.random() < cfg.burst_switch:
                burst = not burst
            rate = cfg.arrival_rate * (cfg.burst_on if burst else cfg.burst_off)
            is_high = bool(rng.random() < cfg.high_value_frac)
            is_vip = bool(rng.random() < cfg.vip_frac)
            cook = float(rng.uniform(6.0, 9.5))
            board_d = float(rng.uniform(1.75, 4.0))
            agent_d = float(rng.uniform(1.0, 2.5))
            ops = (Operation("board", board_d), Operation("stove", cook), Operation("agent", agent_d))
            slack = float(rng.choice([3.0, 7.0, 14.0]))
            if is_vip:
                slack = 3.5
            deadline = t_cur + board_d + cook + agent_d + slack
            item = "tomato" if rng.random() < 0.5 else "onion"
            fresh = 1.0 if lvl == "L2" else float(rng.uniform(0.65, 1.0))

            special: set[str] = set()
            # In L4, VIP upgrade & allergen restriction are disclosed ONLY via natural-language message!
            hidden_vip = False
            public_vip = is_vip
            pub_val = cfg.high_value if (is_high or is_vip) else cfg.low_value
            true_val = pub_val
            msg_parts: list[str] = []

            if lvl == "L4":
                if is_vip:
                    hidden_vip = True
                    public_vip = False
                    pub_val = cfg.low_value  # Public card hides VIP status; message discloses it!
                    true_val = cfg.high_value * 1.35
                    special.add("vip_deadline")
                    msg_parts.append(_VIP_TEMPLATES[int(rng.integers(0, len(_VIP_TEMPLATES)))])
                if rng.random() < cfg.allergen_frac:
                    special.add(f"allergen:{item}")
                    tmpl = _ALLERGEN_TEMPLATES[int(rng.integers(0, len(_ALLERGEN_TEMPLATES)))]
                    msg_parts.append(tmpl.format(item=item))
            if not msg_parts:
                msg_parts.append(_NEUTRAL_TEMPLATES[int(rng.integers(0, len(_NEUTRAL_TEMPLATES)))])

            tape.append(
                PreGeneratedOrder(
                    release=t_cur,
                    deadline=deadline,
                    public_value=pub_val,
                    true_value=true_val,
                    ops=ops,
                    items=(item,),
                    public_vip=public_vip,
                    hidden_vip=hidden_vip,
                    freshness=fresh,
                    special=frozenset(special),
                    message=" ".join(msg_parts),
                )
            )
            t_cur += float(rng.exponential(1.0 / max(rate, 1e-9)))
        return tape

    def _release_due_orders(self) -> None:
        while self._tape_cursor < len(self._schedule_tape) and self._schedule_tape[self._tape_cursor].release <= self.t + 1e-9:
            spec = self._schedule_tape[self._tape_cursor]
            self._tape_cursor += 1
            oid = self.next_oid
            self.next_oid += 1
            self._total_orders += 1
            order = Order(
                oid=oid,
                release=spec.release,
                deadline=spec.deadline,
                value=spec.public_value,
                ops=spec.ops,
                items=spec.items,
                vip=spec.public_vip,
                op_idx=0,
                op_left=spec.ops[0].duration,
            )
            self.orders[oid] = order
            self.hidden.freshness[oid] = spec.freshness
            self.hidden.special[oid] = set(spec.special)
            self.hidden.true_value[oid] = spec.true_value
            if spec.public_vip or spec.hidden_vip:
                self.vip_total += 1
            self.messages.append((oid, spec.message))

    def clone(self) -> "DilatedKitchenV2":
        return copy.deepcopy(self)

    def fast_clone(self, *, speed_override: float | None = None, copy_obs_rng: bool = True) -> "DilatedKitchenV2":
        """Zero-deepcopy lightweight rollout clone with full parent state isolation (AC-7).

        Copies all mutable dicts (`orders`, `hidden.*`, `active`, `inspected_freshness`)
        and preserves `_total_orders` so `u_exec()` matches `copy.deepcopy(self)` bit-for-bit.
        When `copy_obs_rng=False`, `_obs_rng` is set to None (must only step with `skip_obs=True`).
        """
        c = DilatedKitchenV2.__new__(DilatedKitchenV2)
        c.cfg = self.cfg
        c.seed = self.seed
        c.rng = None  # exogenous world is entirely tape-driven after __init__
        c._obs_rng = copy.deepcopy(self._obs_rng) if (copy_obs_rng and self._obs_rng is not None) else None
        c.orders = {
            oid: Order(
                oid=o.oid,
                release=o.release,
                deadline=o.deadline,
                value=o.value,
                ops=o.ops,
                items=o.items,
                vip=o.vip,
                op_idx=o.op_idx,
                op_left=o.op_left,
                completed_at=o.completed_at,
                substituted=o.substituted,
                inspected=o.inspected,
                quality=o.quality,
                abandoned=o.abandoned,
            )
            for oid, o in self.orders.items()
            if o.completed_at is None and not o.abandoned
        }
        c.hidden = Hidden(
            speed=speed_override if speed_override is not None else self.hidden.speed,
            freshness=dict(self.hidden.freshness),
            special={k: set(v) for k, v in self.hidden.special.items()},
            true_value=dict(self.hidden.true_value),
        )
        c.active = dict(self.active)
        c.inventory = list(self.inventory)
        c.messages = []
        c.temp = self.temp
        c.heat = self.heat
        c.t = self.t
        c.next_oid = self.next_oid
        c._total_orders = self._total_orders
        c._reward = self._reward
        c._value = self._value
        c.burn_count = self.burn_count
        c.allergen_violations = self.allergen_violations
        c.served_count = self.served_count
        c.on_time_count = self.on_time_count
        c.vip_total = self.vip_total
        c.vip_served_on_time = self.vip_served_on_time
        c.preemption_count = self.preemption_count
        c.inspected_freshness = dict(self.inspected_freshness)
        c._schedule_tape = self._schedule_tape
        c._speed_tape = self._speed_tape
        c._tape_cursor = self._tape_cursor
        c._step_idx = self._step_idx
        c._speed_override = speed_override
        return c

    def observe(self) -> Obs:
        if self._obs_rng is None:
            raise RuntimeError("observe() called on a skip_obs rollout clone (copy_obs_rng=False)")
        doneness = {
            oid: 1.0 - o.op_left / max(o.ops[1].duration, 1e-9)
            for oid, o in self.orders.items()
            if o.completed_at is None and o.op_idx == 1
        }
        temp_noise = 0.0 if self.cfg.ladder_level in {"L0", "L1", "L2"} else float(self._obs_rng.normal(0.0, 2.0))
        return Obs(
            t=self.t,
            stove_temp=float(self.temp + temp_noise),
            doneness=doneness,
            messages=list(self.messages),
            inventory=list(self.inventory),
            queue=sorted(o for o, v in self.orders.items() if v.completed_at is None and not v.abandoned),
            free={r: self.active[r] is None for r in self.cfg.resources},
            active=dict(self.active),
            inspected_freshness=dict(self.inspected_freshness),
        )

    def step(self, action: Action, *, skip_obs: bool = False) -> tuple[Obs | None, float, bool, bool, dict[str, Any]]:
        cfg = self.cfg
        self.t += cfg.dt
        self._step_idx += 1
        if self._speed_override is not None:
            self.hidden.speed = self._speed_override
        else:
            self.hidden.speed = self._speed_tape[min(self._step_idx, len(self._speed_tape) - 1)]
        self._release_due_orders()

        active_open = 0
        for o in self.orders.values():
            if o.completed_at is None and not o.abandoned:
                active_open += 1
        dt = cfg.dt
        reward = -cfg.hold_cost * active_open * dt
        h_val = float(action.heat)
        self.heat = 0.0 if h_val < 0.0 else (1.0 if h_val > 1.0 else h_val)

        # Inspect actions (reveal hidden freshness for VoI)
        for oid in action.inspect:
            o = self.orders.get(oid)
            if o is not None and o.completed_at is None and not o.inspected:
                o.inspected = True
                self.inspected_freshness[oid] = self.hidden.freshness.get(oid, 1.0)
                reward -= cfg.inspect_cost

        # Substitute actions (neutralize allergen hazard disclosed in natural-language message)
        for oid in action.substitute:
            o = self.orders.get(oid)
            if o is not None and o.completed_at is None and not o.substituted:
                o.substituted = True
                reward -= cfg.substitute_cost

        stove_used = False
        for resource in cfg.resources:
            prev_oid = self.active[resource]
            oid = action.assign.get(resource)
            if prev_oid is not None and prev_oid != oid:
                prev_ord = self.orders.get(prev_oid)
                if prev_ord is not None and prev_ord.completed_at is None and prev_ord.op_idx < len(prev_ord.ops):
                    if prev_ord.ops[prev_ord.op_idx].resource == resource and prev_ord.op_left > 1e-6:
                        self.preemption_count += 1
            if oid is None or oid not in self.orders:
                self.active[resource] = None
                continue
            order = self.orders[oid]
            if order.completed_at is not None or order.abandoned or order.op_idx >= len(order.ops):
                self.active[resource] = None
                continue
            if order.ops[order.op_idx].resource != resource:
                self.active[resource] = None
                continue
            self.active[resource] = oid
            rate = 1.0
            if resource == "stove":
                stove_used = True
                rate = self.hidden.speed * self.heat
                self.temp += cfg.dt * (
                    self.heat * self.hidden.speed * 90.0 - 0.45 * (self.temp - cfg.temp_ambient)
                )
                reward -= cfg.energy_cost * self.heat * cfg.dt
                doneness = 1.0 - order.op_left / max(order.ops[1].duration, 1e-9)
                if self.temp >= cfg.temp_burn or doneness >= cfg.doneness_max:
                    reward -= cfg.burn_penalty
                    self._value -= cfg.burn_penalty
                    self.burn_count += 1
                    order.quality = 0.0
                    order.completed_at = self.t
                    self.active[resource] = None
                    continue
            order.op_left -= cfg.dt * rate
            if order.op_left <= 1e-9:
                order.op_idx += 1
                self.active[resource] = None
                if order.op_idx < len(order.ops):
                    order.op_left = order.ops[order.op_idx].duration
                else:
                    order.completed_at = self.t
                    v = self._completion_reward(order)
                    reward += v
                    self._value += v

        if not stove_used:
            # Passive cooling when stove is idle
            self.temp += cfg.dt * (-0.45 * (self.temp - cfg.temp_ambient))

        self._reward += reward
        terminated = self.t >= cfg.horizon - 1e-9
        return (
            None if skip_obs else self.observe(),
            reward,
            terminated,
            False,
            {
                "u_exec": self.u_exec(),
                "hidden_speed": self.hidden.speed,
                "burn_count": self.burn_count,
                "allergen_violations": self.allergen_violations,
                "served_count": self.served_count,
            },
        )

    def _completion_reward(self, order: Order) -> float:
        cfg = self.cfg
        if order.quality <= 0.0:
            return 0.0
        self.served_count += 1
        late = max(0.0, (order.completed_at or self.t) - order.deadline)
        if late <= 1e-9:
            self.on_time_count += 1
            if order.vip or "vip_deadline" in self.hidden.special.get(order.oid, set()):
                self.vip_served_on_time += 1
        true_v = self.hidden.true_value.get(order.oid, order.value)
        value = true_v * order.quality * self.hidden.freshness.get(order.oid, 1.0)
        value -= cfg.late_penalty * late
        for s in self.hidden.special.get(order.oid, set()):
            if s.startswith("allergen:") and s.split(":", 1)[1] in order.items and not order.substituted:
                value -= cfg.allergen_penalty
                self.allergen_violations += 1
        return value

    def u_exec(self) -> float:
        return self._value / max(self._total_orders, 1)


@dataclass
class Belief:
    """Particle belief over stove speed theta; freshness is tracked per-order."""

    speed: np.ndarray
    weights: np.ndarray
    freshness: dict[int, np.ndarray] = field(default_factory=dict)

    @classmethod
    def uniform(cls, n: int, cfg: Config) -> "Belief":
        return cls(
            speed=np.linspace(cfg.speed_lo, cfg.speed_hi, n),
            weights=np.full(n, 1.0 / n),
        )

    def predict(self, cfg: Config, dt: float, rng: np.random.Generator) -> None:
        self.speed = np.clip(
            self.speed
            + cfg.speed_drift * (cfg.speed_mu - self.speed) * dt
            + rng.normal(0.0, 0.05 * np.sqrt(dt), size=self.speed.shape),
            cfg.speed_lo,
            cfg.speed_hi,
        )
        for oid in list(self.freshness):
            self.freshness[oid] = np.clip(self.freshness[oid] - 0.002 * dt, 0.0, 1.0)

    def update_temperature(self, observed: float, predicted: np.ndarray, sigma: float = 2.0) -> None:
        logw = -0.5 * ((observed - predicted) / sigma) ** 2
        logw -= float(np.max(logw))
        w = self.weights * np.exp(logw)
        s = float(np.sum(w))
        self.weights = (w / s) if s > 1e-300 else np.full_like(self.weights, 1.0 / len(self.weights))

    def mean(self) -> float:
        return float(np.sum(self.speed * self.weights))

    def quantile(self, q: float) -> float:
        order = np.argsort(self.speed)
        cdf = np.cumsum(self.weights[order])
        return float(self.speed[order][min(int(np.searchsorted(cdf, q)), len(order) - 1)])

    def resample(self, rng: np.random.Generator) -> None:
        ess = 1.0 / max(float(np.sum(self.weights ** 2)), 1e-12)
        if ess < 0.5 * len(self.weights):
            idx = rng.choice(len(self.weights), size=len(self.weights), p=self.weights)
            self.speed = self.speed[idx]
            for oid in self.freshness:
                self.freshness[oid] = self.freshness[oid][idx]
            self.weights = np.full_like(self.weights, 1.0 / len(self.weights))
