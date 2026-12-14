"""Primary and secondary evaluation metrics and statistical inference (Section 6.5 & Appendix B).

Implements:
- `anytime_index`: monotone-envelope trapezoid AUC [arXiv:2601.11038].
- `executed_utility`: deadline/fallback joint execution utility [arXiv:2611.11910].
- `separate_summary_overprediction`: bias B = G_sep - G_joint [arXiv:2611.11910].
- `sigma_hat`, `staleness`, `per_token_score`, `per_wall_score`.
- `bootstrap_ci` (paired or unpaired percentile/BCa bootstrap) & `holm_adjust`.
- `required_n_per_cell` (paired power calculation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class Outcome:
    arrival_s: float
    utility_action: float
    utility_fallback: float
    valid: bool = True


def anytime_index(
    budgets: Sequence[float],
    qualities: Sequence[float],
    q_max: float = 1.0,
) -> float:
    """Compute Anytime Index AI in [0, 1] using monotone best-so-far envelope Q*_t = max_{i<=t} Q_i."""
    if len(budgets) != len(qualities) or len(budgets) < 2:
        raise ValueError("budgets and qualities must have equal length >= 2")
    if q_max <= 0:
        raise ValueError("q_max must be positive")
    span = float(budgets[-1]) - float(budgets[0])
    if span <= 0:
        raise ValueError("budgets must strictly increase from first to last")

    q_star: list[float] = []
    best = float("-inf")
    for q in qualities:
        best = max(best, float(q))
        q_star.append(max(0.0, best))

    area = 0.0
    for i in range(1, len(budgets)):
        db = float(budgets[i]) - float(budgets[i - 1])
        if db < 0:
            raise ValueError("budgets must be sorted ascending")
        area += db * 0.5 * (q_star[i] + q_star[i - 1])
    return min(1.0, max(0.0, area / (span * float(q_max))))


def executed_utility(outcomes: Sequence[Outcome], deadline_s: float) -> float:
    """Mean executed utility U_exec = E[ U(a)*1{T<=s} + U(a_fb)*1{T>s} ]."""
    if not outcomes:
        return 0.0
    vals = [
        o.utility_action if (o.valid and o.arrival_s <= deadline_s) else o.utility_fallback
        for o in outcomes
    ]
    return float(sum(vals) / len(vals))


def separate_summary_overprediction(
    pairs: Sequence[tuple[float, float]],
    deadline_s: float,
) -> float:
    """Compute B = G_sep - G_joint where pairs = [(arrival_s, value), ...].

    G_sep   = P(T <= s) * E[v]
    G_joint = E[v * 1{T <= s}]
    Positive B indicates separate summary overestimates true executed value.
    """
    if not pairs:
        return 0.0
    n = len(pairs)
    on_time_rate = sum(1 for t, _ in pairs if t <= deadline_s) / n
    mean_val = sum(v for _, v in pairs) / n
    g_sep = on_time_rate * mean_val
    g_joint = sum(v for t, v in pairs if t <= deadline_s) / n
    return float(g_sep - g_joint)


def _get(ev: Any, key: str, default: Any = 0.0) -> Any:
    if isinstance(ev, Mapping):
        return ev.get(key, default)
    return getattr(ev, key, default)


def sigma_hat(sim_events: Iterable[Any]) -> float:
    """Empirical sigma_hat = sum(dt_sim) / sum(dt_wall) over sim_step events."""
    dt_sim = 0.0
    dt_wall = 0.0
    for ev in sim_events:
        etype = _get(ev, "event_type", None) or _get(ev, "kind", None)
        if etype in (None, "sim_step"):
            dt_sim += max(0.0, float(_get(ev, "dt_sim", 0.0) or 0.0))
            dt_wall += max(0.0, float(_get(ev, "dt_wall", 0.0) or 0.0))
    if dt_wall <= 0.0:
        return 0.0
    return dt_sim / dt_wall


def staleness(obs_ts: float, commit_ts: float) -> float:
    return max(0.0, float(commit_ts) - float(obs_ts))


def per_token_score(score: float, tokens: int) -> float:
    return float(score) / max(1, int(tokens))


def per_wall_score(score: float, wall_s: float) -> float:
    return float(score) / max(1e-6, float(wall_s))


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[np.ndarray], float] = lambda x: float(np.mean(x)),
    n: int = 10_000,
    alpha: float = 0.05,
    paired_with: Sequence[float] | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Paired or unpaired bootstrap confidence interval + two-sided p-value for paired diff."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("values must be non-empty")
    if paired_with is not None:
        other = np.asarray(paired_with, dtype=float)
        if other.shape != arr.shape:
            raise ValueError("paired_with must have the same length as values")
        target = arr - other
    else:
        target = arr

    rng = np.random.default_rng(seed)
    m = target.size
    observed = float(stat(target))
    idx = rng.integers(0, m, size=(n, m))
    samples = np.array([stat(target[row]) for row in idx], dtype=float)
    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))

    # Two-sided bootstrap p-value against 0
    p_le = float(np.mean(samples <= 0.0))
    p_ge = float(np.mean(samples >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "estimate": observed,
        "ci_low": lo,
        "ci_high": hi,
        "p_value_two_sided": p_two,
        "p_value_gt_zero": p_le,
        "p_value_lt_zero": p_ge,
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def required_n_per_cell(
    sigma_d: float,
    delta: float,
    alpha: float = 0.00625,
    power: float = 0.80,
) -> int:
    """Paired sample size formula: ceil(2 * (z_{1-alpha/2} + z_{1-beta})^2 * sigma_d^2 / delta^2)."""
    if sigma_d <= 0 or delta <= 0:
        raise ValueError("sigma_d and delta must be positive")
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    return int(math.ceil(2.0 * ((z_alpha + z_beta) ** 2) * (sigma_d**2) / (delta**2)))
