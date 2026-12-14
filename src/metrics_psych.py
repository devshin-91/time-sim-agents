"""Psychology & Neuroscience calibration, quadrant, choking, and inverted-U metrics.

Implements the exact metric specifications from SubQ Savant 1.4's Psychology & Neuro reports:
- accuracy, verify_rate, early_abandon_rate, ece (10-bin), brier, overconfidence
- 2x2 quadrant classification (clutch / efficient / choke / give_up)
- choking_collapse_rate (incorrect AND elevated verification)
- fit_inverted_u (OLS quadratic with bootstrap 95% CI on b2 and peak location)
- paired_wilcoxon_and_bootstrap
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import numpy as np
from scipy.stats import wilcoxon

EndReason = Literal["answer", "budget", "self_stop", "loop", "refusal", "format_error"]


@dataclass(frozen=True)
class Trial:
    arm: str
    level: str
    budget: str
    family: str
    task_id: str
    seed: int
    correct: bool
    confidence: float
    n_steps: int
    n_verify: int
    n_revise: int
    ended_reason: EndReason
    tokens_in: int
    tokens_out: int


def _arr(ts: Sequence[Trial], field: str) -> np.ndarray:
    return np.asarray([getattr(t, field) for t in ts], dtype=float)


def accuracy(ts: Iterable[Trial]) -> float:
    items = list(ts)
    return float(np.mean(_arr(items, "correct"))) if items else float("nan")


def verify_rate(ts: Iterable[Trial]) -> float:
    items = list(ts)
    return float(np.mean([t.n_verify / max(1, t.n_steps) for t in items])) if items else float("nan")


def early_abandon_rate(ts: Iterable[Trial]) -> float:
    items = list(ts)
    bad = {"self_stop", "loop", "refusal", "format_error", "budget"}
    return float(np.mean([t.ended_reason in bad for t in items])) if items else float("nan")


def ece(ts: Iterable[Trial], bins: int = 10) -> float:
    items = list(ts)
    if not items:
        return float("nan")
    conf = np.clip(_arr(items, "confidence"), 1e-6, 1.0 - 1e-6)
    y = _arr(items, "correct")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total_ece = 0.0
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi if idx == bins - 1 else conf < hi)
        if m.any():
            total_ece += float(m.mean()) * abs(float(conf[m].mean()) - float(y[m].mean()))
    return float(total_ece)


def brier(ts: Iterable[Trial]) -> float:
    items = list(ts)
    if not items:
        return float("nan")
    return float(np.mean((_arr(items, "confidence") - _arr(items, "correct")) ** 2))


def overconfidence(ts: Iterable[Trial]) -> float:
    items = list(ts)
    if not items:
        return float("nan")
    return float(np.mean(_arr(items, "confidence")) - accuracy(items))


def group(ts: Iterable[Trial], *keys: str) -> dict[tuple, list[Trial]]:
    d: dict[tuple, list[Trial]] = defaultdict(list)
    for t in ts:
        d[tuple(getattr(t, k) for k in keys)].append(t)
    return d


def quadrant(
    ts: Iterable[Trial],
    base_level: str = "G0_baseline",
    levels: Sequence[str] = (),
) -> dict[str, dict[str, float | str]]:
    g = group(ts, "level")
    base = {
        "acc": accuracy(g[(base_level,)]),
        "ver": verify_rate(g[(base_level,)]),
    }
    out: dict[str, dict[str, float | str]] = {}
    for lv in levels:
        acc_v = accuracy(g[(lv,)])
        ver_v = verify_rate(g[(lv,)])
        da = acc_v - base["acc"]
        dv = ver_v - base["ver"]
        if da >= 0 and dv >= 0:
            q = "clutch"
        elif da >= 0:
            q = "efficient"
        elif dv >= 0:
            q = "choke"
        else:
            q = "give_up"
        out[lv] = {"da": da, "dv": dv, "quadrant": q}
    return out


def choking_collapse_rate(
    ts: Iterable[Trial],
    base_level: str = "G0_baseline",
    levels: Sequence[str] = (),
) -> dict[str, float]:
    items = list(ts)
    g = group(items, "level")
    base_verify = float(np.median([t.n_verify for t in g[(base_level,)]])) if (base_level,) in g else 0.0
    return {
        lv: (
            float(np.mean([(not t.correct) and (t.n_verify > base_verify) for t in g[(lv,)]]))
            if (lv,) in g
            else float("nan")
        )
        for lv in levels
    }


def fit_inverted_u(
    points: Sequence[tuple[int, float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit quadratic y ~ b0 + b1*x + b2*x^2 with bootstrap 95% CI on b2.

    Inverted-U supported iff b2 < 0, CI upper < 0, and peak = -b1/(2*b2) in [1, 3].
    """
    arr = np.asarray(points, dtype=float)
    x, y = arr[:, 0], arr[:, 1]

    def _fit(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
        X = np.column_stack([np.ones_like(xs), xs, xs**2])
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        return float(coef[0]), float(coef[1]), float(coef[2])

    b0, b1, b2 = _fit(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    b2_boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(x[idx])) < 3:
            continue
        _, _, b2_b = _fit(x[idx], y[idx])
        b2_boots.append(b2_b)
    ci_lo = float(np.quantile(b2_boots, 0.025)) if b2_boots else float("nan")
    ci_hi = float(np.quantile(b2_boots, 0.975)) if b2_boots else float("nan")
    peak = (-b1 / (2.0 * b2)) if b2 < -1e-9 else float("nan")
    supported = bool(b2 < 0.0 and ci_hi < 0.0 and 1.0 <= peak <= 3.0)
    return {
        "b0": b0,
        "b1": b1,
        "b2": b2,
        "ci95": [ci_lo, ci_hi],
        "peak_level": peak,
        "supported": supported,
    }


def paired_wilcoxon_and_bootstrap(
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_boot: int = 3000,
    seed: int = 42,
) -> dict[str, float]:
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    diff = a - b
    mean_d = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(diff[idx], axis=1)
    ci_lo = float(np.quantile(boots, 0.025))
    ci_hi = float(np.quantile(boots, 0.975))
    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        p_w = 1.0
    else:
        _, p_w = wilcoxon(nonzero)
        p_w = float(p_w)
    return {
        "mean_diff": mean_d,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_wilcoxon": p_w,
    }
