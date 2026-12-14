"""Dual-domain clocks, empirical sigma ledger, and token-matched clock rendering.

Implements Section 5.3 & 6.1 of design-spec.md:
- External env time (`env_s`) ALWAYS advances at 1.0x wall-clock.
- Internal simulation time (`sim_s`) advances monotonically with `advance_sim` or speed `sigma`.
- `Ledger.sigma_hat()` computes empirical sigma from recorded `sim_step` events (never declared).
- `render_clock()` uses fixed-width fields and uniform alphabetic mode tokens for token parity.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import StrEnum
from string import Template
from typing import Callable, Iterable, Protocol, Sequence


class ClockStyle(StrEnum):
    NONE = "none"
    NUM_1X = "num_1x"
    NUM_10X_AMPLE = "num_10x_ample"
    NUM_10X_TIGHT = "num_10x_tight"
    QUALITATIVE = "qualitative"
    PLACEBO = "placebo"


ACTIVE_CLOCK_STYLES: tuple[ClockStyle, ...] = (
    ClockStyle.NUM_1X,
    ClockStyle.NUM_10X_AMPLE,
    ClockStyle.NUM_10X_TIGHT,
    ClockStyle.QUALITATIVE,
    ClockStyle.PLACEBO,
)

# Fixed-width numeric fields + 3-letter pure-alpha mode tags minimize BPE split variance
_CLOCK_TEMPLATE = Template("clock[w] t=$w env=$e sim=$s rem=$r mode=$m")

_MODE_CODES: dict[ClockStyle, str] = {
    ClockStyle.NUM_1X: "rta",
    ClockStyle.NUM_10X_AMPLE: "amp",
    ClockStyle.NUM_10X_TIGHT: "tgh",
    ClockStyle.QUALITATIVE: "urg",
    ClockStyle.PLACEBO: "cal",
}


class TokenizerLike(Protocol):
    def encode(self, text: str) -> Sequence[int]: ...


@dataclass(frozen=True)
class Stamp:
    wall_s: float  # monotonic wall seconds
    env_s: float   # external environment seconds (strictly 1.0x)
    sim_s: float   # internal simulation seconds (monotonic)
    tick: int


@dataclass(frozen=True)
class LedgerEntry:
    source: str
    stamp: Stamp
    dt_sim: float
    dt_wall: float
    cpu_us: int


class Clock:
    """Base dual-domain clock tracking 1x external env time and internal sim time."""

    def __init__(
        self,
        wall_budget_s: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
        deadline_multiplier: float = 1.0,
    ) -> None:
        if wall_budget_s <= 0:
            raise ValueError("wall_budget_s must be positive")
        if deadline_multiplier <= 0:
            raise ValueError("deadline_multiplier must be positive")
        self._time_fn = time_fn
        self._t0 = self._time_fn()
        self._wall_budget_s = float(wall_budget_s)
        self._deadline_multiplier = float(deadline_multiplier)
        self._sim_s = 0.0
        self._tick = 0
        self._last_wall = self._t0

    @property
    def t0(self) -> float:
        return self._t0

    @property
    def wall_budget_s(self) -> float:
        return self._wall_budget_s

    @property
    def effective_deadline_s(self) -> float:
        return self._wall_budget_s * self._deadline_multiplier

    def now_wall(self) -> float:
        w = self._time_fn()
        if w < self._last_wall:
            w = self._last_wall
        self._last_wall = w
        return w

    def env_elapsed(self, wall_s: float | None = None) -> float:
        w = self.now_wall() if wall_s is None else wall_s
        return max(0.0, w - self._t0)

    def remaining_s(self) -> float:
        return max(0.0, self.effective_deadline_s - self.env_elapsed())

    def set_tick(self, tick: int) -> None:
        if tick < self._tick:
            raise ValueError(f"tick must be monotonic ({tick} < {self._tick})")
        self._tick = tick

    def stamp(self) -> Stamp:
        w = self.now_wall()
        e = self.env_elapsed(w)
        # Ensure sim_s is monotonic and at least env_s for base clock
        if self._sim_s < e:
            self._sim_s = e
        return Stamp(wall_s=w, env_s=e, sim_s=self._sim_s, tick=self._tick)

    def advance_sim(self, dt_sim: float, cpu_us: int = 0) -> Stamp:
        if dt_sim < 0:
            raise ValueError("dt_sim must be non-negative")
        if cpu_us < 0:
            raise ValueError("cpu_us must be non-negative")
        w = self.now_wall()
        e = self.env_elapsed(w)
        self._sim_s += dt_sim
        return Stamp(wall_s=w, env_s=e, sim_s=self._sim_s, tick=self._tick)


class WallClock(Clock):
    """1x baseline clock: env_s = wall_s - t0, sim_s tracks env_s."""

    def stamp(self) -> Stamp:
        w = self.now_wall()
        e = self.env_elapsed(w)
        self._sim_s = max(self._sim_s, e)
        return Stamp(wall_s=w, env_s=e, sim_s=self._sim_s, tick=self._tick)


class DilatedClock(Clock):
    """Internal dilated clock: env_s is ALWAYS 1.0x wall_s; sim_s advances by internal steps/speed."""

    def __init__(
        self,
        speed: float = 10.0,
        wall_budget_s: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
        deadline_multiplier: float = 1.0,
    ) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        super().__init__(
            wall_budget_s=wall_budget_s,
            time_fn=time_fn,
            deadline_multiplier=deadline_multiplier,
        )
        self.speed = float(speed)
        self._sim_s = 0.0

    def stamp(self) -> Stamp:
        w = self.now_wall()
        e = self.env_elapsed(w)
        # Monotonic floor: sim_s never decreases
        return Stamp(wall_s=w, env_s=e, sim_s=self._sim_s, tick=self._tick)


class Ledger:
    """Append-only timing ledger computing empirical sigma_hat from recorded events."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._last_by_source: dict[str, Stamp] = {}

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    def record(
        self,
        source: str,
        stamp: Stamp,
        cpu_us: int = 0,
        dt_sim: float | None = None,
        dt_wall: float | None = None,
    ) -> LedgerEntry:
        prev = self._last_by_source.get(source)
        if dt_sim is None:
            dt_sim = 0.0 if prev is None else max(0.0, stamp.sim_s - prev.sim_s)
        if dt_wall is None:
            dt_wall = 0.0 if prev is None else max(0.0, stamp.wall_s - prev.wall_s)
        entry = LedgerEntry(
            source=source,
            stamp=stamp,
            dt_sim=float(dt_sim),
            dt_wall=float(dt_wall),
            cpu_us=int(cpu_us),
        )
        self._entries.append(entry)
        self._last_by_source[source] = stamp
        return entry

    def sigma_hat(self, source: str = "sim_step") -> float:
        """Empirical sigma_hat = sum(dt_sim) / sum(dt_wall) over recorded sim_step entries."""
        sim_total = sum(e.dt_sim for e in self._entries if e.source == source)
        wall_total = sum(e.dt_wall for e in self._entries if e.source == source)
        if wall_total <= 0.0:
            return 0.0
        return sim_total / wall_total

    def cpu_seconds(self) -> float:
        return sum(e.cpu_us for e in self._entries) / 1_000_000.0


def render_clock(
    style: ClockStyle | str,
    stamp: Stamp,
    remaining_s: float,
    placebo_rem_s: float = 273.0,
) -> str:
    """Render fixed-width clock notification string for Track B / A6.

    - `NONE`: returns empty string (no per-turn clock injected).
    - `NUM_1X`: true remaining seconds.
    - `NUM_10X_AMPLE`: remaining seconds shown 10x larger (dilated subjective budget).
    - `NUM_10X_TIGHT`: remaining seconds shown 10x smaller (urgent subjective budget).
    - `QUALITATIVE`: fixed 00000.0 numeric slot with `mode=urg` tag.
    - `PLACEBO`: fixed irrelevant number (`placebo_rem_s`) with `mode=cal` tag.
    """
    st = ClockStyle(style)
    if st == ClockStyle.NONE:
        return ""

    rem = max(0.0, float(remaining_s))
    if st == ClockStyle.NUM_10X_AMPLE:
        display_rem = min(99999.9, rem * 10.0)
    elif st == ClockStyle.NUM_10X_TIGHT:
        display_rem = rem / 10.0
    elif st == ClockStyle.QUALITATIVE:
        display_rem = 0.0
    elif st == ClockStyle.PLACEBO:
        display_rem = min(99999.9, max(0.0, float(placebo_rem_s)))
    else:
        display_rem = min(99999.9, rem)

    return _CLOCK_TEMPLATE.substitute(
        w=f"{min(99999.9, max(0.0, stamp.wall_s)):07.1f}",
        e=f"{min(99999.9, max(0.0, stamp.env_s)):07.1f}",
        s=f"{min(99999.9, max(0.0, stamp.sim_s)):07.1f}",
        r=f"{display_rem:07.1f}",
        m=_MODE_CODES[st],
    )


def assert_clock_token_parity(
    tokenizer: TokenizerLike,
    samples: Iterable[tuple[Stamp, float]],
    max_diff: int = 2,
) -> dict[str, int]:
    """Verify all active clock injection styles stay within `max_diff` tokens."""
    sample_list = list(samples)
    if not sample_list:
        raise ValueError("samples must be non-empty")

    counts: dict[str, int] = {}
    for style in ACTIVE_CLOCK_STYLES:
        counts[style.value] = max(
            len(tokenizer.encode(render_clock(style, stamp, rem)))
            for stamp, rem in sample_list
        )
    lo, hi = min(counts.values()), max(counts.values())
    if hi - lo > max_diff:
        raise AssertionError(
            f"Clock string token parity violated (diff={hi - lo} > {max_diff}): {counts}"
        )
    return counts
