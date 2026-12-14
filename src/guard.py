"""Anti-confounder runtime and static guards (design-spec.md Section 5.1–5.6).

Guards cannot be disabled by CLI flags:
- `forbid_artificial_delay`: patches time.sleep and asyncio.sleep to block fake time dilation.
- `assert_wall_active`: verifies active compute ratio >= 95% of wall budget W.
- `assert_sigma`: verifies measured sigma_hat from sim_step events falls inside [0.8*sigma, 1.2*sigma].
- `assert_tpot_stable`: blocks runs with >10% TPOT drift between before/after calibrations.
- `exclusive_gpu`: acquires FileLock so arms execute strictly sequentially.
- `system_prompt_for`: attaches deterministic per-arm prefix salt to isolate vLLM prefix caches.
- `static_scan_forbidden_delays`: scans runner/agent source files for sleep/throttle patterns.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from filelock import FileLock


class TimeDilationViolation(RuntimeError):
    """Raised whenever artificial delay/throttling is attempted inside an experiment arm."""


class ServerDriftViolation(RuntimeError):
    """Raised when before/after TPOT calibration drifts beyond tolerance."""


class ManipulationCheckFailed(RuntimeError):
    """Raised when empirical sigma_hat fails to match target sigma band."""


@contextmanager
def forbid_artificial_delay(allow_s: float = 0.0) -> Iterator[None]:
    """Block time.sleep and asyncio.sleep > allow_s during arm execution."""
    real_sleep = time.sleep
    real_asleep = asyncio.sleep

    def guarded(seconds: float, *args: Any, **kwargs: Any) -> Any:
        if seconds > allow_s:
            raise TimeDilationViolation(
                f"sleep({seconds}) forbidden: time dilation must come from simulation throughput, not waiting."
            )
        return real_sleep(seconds, *args, **kwargs)

    async def aguarded(seconds: float, *args: Any, **kwargs: Any) -> Any:
        if seconds > allow_s:
            raise TimeDilationViolation(
                f"asyncio.sleep({seconds}) forbidden: time dilation must come from simulation throughput."
            )
        return await real_asleep(seconds, *args, **kwargs)

    time.sleep = guarded  # type: ignore[assignment]
    asyncio.sleep = aguarded  # type: ignore[assignment]
    try:
        yield
    finally:
        time.sleep = real_sleep  # type: ignore[assignment]
        asyncio.sleep = real_asleep  # type: ignore[assignment]


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def assert_wall_active(
    events: Iterable[Any],
    wall_budget_s: float,
    min_ratio: float = 0.95,
) -> float:
    """Verify active LLM/sim/env compute covers >= min_ratio of wall_budget_s."""
    if wall_budget_s <= 0:
        raise ValueError("wall_budget_s must be positive")
    active = 0.0
    for ev in events:
        etype = _get_field(ev, "event_type") or _get_field(ev, "kind")
        if etype in ("llm_response", "sim_step", "action_commit", "env_event", "llm", "sim", "env"):
            dur = _get_field(ev, "duration_s")
            if dur is None:
                dur = _get_field(ev, "dt_wall", 0.0)
            active += max(0.0, float(dur or 0.0))
    ratio = active / wall_budget_s
    if ratio < min_ratio:
        raise AssertionError(
            f"Wall-clock budget underutilized: active={active:.3f}s / W={wall_budget_s:.3f}s "
            f"({ratio:.1%} < {min_ratio:.1%})"
        )
    return ratio


def assert_sigma(
    events: Iterable[Any],
    sigma_target: float,
    lo: float = 0.8,
    hi: float = 1.2,
) -> float:
    """Verify empirical sigma_hat from sim_step events is within [lo, hi] * sigma_target."""
    if sigma_target <= 0:
        raise ValueError("sigma_target must be positive")
    sim_s = 0.0
    wall_s = 0.0
    for ev in events:
        etype = _get_field(ev, "event_type") or _get_field(ev, "kind")
        if etype == "sim_step":
            sim_s += max(0.0, float(_get_field(ev, "dt_sim", 0.0) or 0.0))
            wall_s += max(0.0, float(_get_field(ev, "dt_wall", 0.0) or 0.0))
    sigma_measured = sim_s / max(wall_s, 1e-9)
    if not (lo * sigma_target <= sigma_measured <= hi * sigma_target):
        raise ManipulationCheckFailed(
            f"INVALID(MANIPULATION_FAILED): sigma_hat={sigma_measured:.2f} outside "
            f"[{lo * sigma_target:.2f}, {hi * sigma_target:.2f}] for target {sigma_target}"
        )
    return sigma_measured


def assert_tpot_stable(
    before: Mapping[str, float],
    after: Mapping[str, float],
    tol: float = 0.10,
) -> float:
    """Verify TPOT p50 drift between pre- and post-arm calibration stays within tol."""
    b = float(before["tpot_p50"])
    a = float(after["tpot_p50"])
    if b <= 0:
        raise ValueError("calibration before['tpot_p50'] must be positive")
    drift = abs(a - b) / b
    if drift > tol:
        raise ServerDriftViolation(
            f"INVALID_SERVER_DRIFT: TPOT p50 drifted {drift:.1%} ({b:.2f}ms -> {a:.2f}ms, tol={tol:.0%})"
        )
    return drift


def default_gpu_lock_path() -> str:
    workspace = os.environ.get("WORKSPACE")
    if workspace and os.path.isdir(workspace):
        lock_dir = os.path.join(workspace, "run")
        os.makedirs(lock_dir, exist_ok=True)
        return os.path.join(lock_dir, "gpu.lock")
    return os.path.join(tempfile.gettempdir(), "time_sim_agents_gpu.lock")


@contextmanager
def exclusive_gpu(lock_path: str | None = None, timeout: float = 60.0) -> Iterator[None]:
    """Acquire exclusive file lock so arms never contend on the same GPU."""
    path = lock_path or default_gpu_lock_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with FileLock(path, timeout=timeout):
        yield


def arm_prefix_salt(arm_id: str) -> str:
    """Deterministic 4-character hex salt per arm to block cross-arm vLLM prefix cache sharing."""
    digest = hashlib.sha256(arm_id.encode("utf-8")).hexdigest()[:4]
    return f"salt-{digest}-"


def system_prompt_for(arm_id: str, base_system_prompt: str) -> str:
    """Prepend fixed-length arm salt to base system prompt (same length across all arms)."""
    return arm_prefix_salt(arm_id) + base_system_prompt


def assert_concurrency(server_metrics: Mapping[str, float], max_seqs: int) -> None:
    running = int(server_metrics.get("num_requests_running", 0))
    if running > max_seqs:
        raise AssertionError(f"vLLM concurrency limit exceeded: {running} > {max_seqs}")


def assert_not_noop_baseline(score: float, noop_score: float, eps: float = 1e-6) -> None:
    if score <= noop_score + eps:
        raise AssertionError(
            f"Score {score:.6f} does not beat no-op baseline {noop_score:.6f}"
        )


_FORBIDDEN_CALL_NAMES = frozenset({"sleep", "throttle", "nice_priority"})


def static_scan_forbidden_delays(paths: Iterable[str | Path]) -> list[str]:
    """Static AST check detecting forbidden delay/throttling calls in agent/runner code."""
    violations: list[str] = []
    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            continue
        source = p.read_text(encoding="utf-8")
        lines = source.splitlines()
        tree = ast.parse(source, filename=str(p))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            lineno = getattr(node, "lineno", 0)
            if 1 <= lineno <= len(lines) and "# guard-allow:" in lines[lineno - 1]:
                continue
            func = node.func
            call_name = ""
            if isinstance(func, ast.Attribute):
                call_name = func.attr
            elif isinstance(func, ast.Name):
                call_name = func.id
            if call_name in _FORBIDDEN_CALL_NAMES:
                violations.append(f"{p}:{lineno}: {lines[lineno - 1].strip()}")
            elif call_name == "wait" and isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call):
                # Catches Event().wait(...)
                if isinstance(func.value.func, ast.Name) and func.value.func.id == "Event":
                    violations.append(f"{p}:{lineno}: {lines[lineno - 1].strip()}")
    return violations
