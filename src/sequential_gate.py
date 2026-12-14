"""Anytime-Valid Sequential E-Process Early-Stopping Gate for GPU-Minimal LLM Evaluation.

Grounded in 2025-2026 anytime-valid sequential evaluation literature:
- Bielakova (2026), "Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth"
- Hsu & Shekhar (2026), "Efficient Sequential Evaluation of Large Language Models" (RIPr / testing-by-betting)
- Waudby-Smith & Ramdas (2024), Empirical-Bernstein / Betting Confidence Sequences

Use Case
--------
During exploratory or optional RunPod arms (e.g., C7-C10, I4, pilot ablations), evaluate
paired binary outcomes d_i = y_arm(i) - y_anchor(i) in {-1, 0, +1} (or bounded utility
differences in [-1, 1]) online as trials complete. Because the wealth process M_t is a
non-negative supermartingale under H0: E[d] <= 0 (or E[d] >= -margin), optional stopping
at ANY block boundary preserves strict Type-I error <= alpha with zero peeking penalty,
halting clearly dominated or broken arms at n=18..36 instead of burning all n=81 trials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SequentialDecision:
    n_observed: int
    mean_diff: float
    e_value_worse: float
    e_value_better: float
    ci_lo: float
    ci_hi: float
    action: str  # "continue" | "stop_dominated" | "stop_superior" | "stop_broken_validity"
    reason: str


def _betting_e_value(xs: Sequence[float], *, null_mean: float = 0.0, direction: int = 1) -> float:
    """Predictable ONS/aGRAPA-style betting e-process for bounded x_i in [-1, 1].

    Tests H0: direction * (E[X] - null_mean) <= 0 against alternative > 0.
    Every bet lambda_t depends strictly on past observations x_1..x_{t-1}, ensuring
    E_H0[M_t] <= 1 at EVERY stopping time (Ville's inequality -> P_H0(sup_t M_t >= 1/alpha) <= alpha).
    """
    wealth = 1.0
    sum_g = 0.0
    sum_g2 = 1.0  # ridge stabilizer
    for x in xs:
        # Map bounded diff in [-1, 1] onto z in [-0.5, 0.5] centered at null_mean
        z = 0.5 * direction * (float(x) - null_mean)
        z = max(-0.5, min(0.5, z))
        # Predictable Kelly / aGRAPA bet fraction capped safely in [0, 0.75]
        lam = max(0.0, min(0.75, sum_g / sum_g2))
        factor = 1.0 + lam * z
        if factor <= 1e-12:
            return 0.0
        wealth *= factor
        # Cap numeric overflow cleanly
        if wealth > 1e12:
            wealth = 1e12
        # Update predictable statistics AFTER observing x_t
        sum_g += z
        sum_g2 += z * z
    return float(wealth)


def empirical_bernstein_cs(xs: Sequence[float], *, alpha: float = 0.05) -> tuple[float, float]:
    """Time-uniform Hoeffding/Empirical-Bernstein confidence sequence for bounded X in [-1, 1]."""
    n = len(xs)
    if n == 0:
        return (-1.0, 1.0)
    mu = sum(xs) / n
    var = sum((x - mu) ** 2 for x in xs) / max(1, n - 1) if n > 1 else 1.0
    # Stitched log-log boundary (time-uniform valid for all n >= 1)
    log_term = math.log(2.0 * (math.log(max(n, 2)) + 1.0) ** 2 / max(alpha, 1e-9))
    rad = math.sqrt(2.0 * var * log_term / n) + (7.0 * log_term) / (3.0 * max(1, n - 1))
    return (max(-1.0, mu - rad), min(1.0, mu + rad))


class AnytimeValidArmGate:
    """Online sequential stopping gate for paired LLM arm comparisons on RunPod."""

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        min_n: int = 18,
        min_valid_rate: float = 0.60,
        futility_margin: float = -0.05,
    ) -> None:
        self.alpha = alpha
        self.min_n = min_n
        self.min_valid_rate = min_valid_rate
        self.futility_margin = futility_margin

    def check(
        self,
        paired_diffs: Sequence[float],
        *,
        valid_flags: Sequence[bool] | None = None,
    ) -> SequentialDecision:
        """Evaluate whether to continue or halt an arm early with anytime-valid guarantees.

        `paired_diffs`: y_candidate(i) - y_anchor(i) in [-1, 1] (e.g., accuracy or normalized utility).
        """
        n = len(paired_diffs)
        mean_d = (sum(paired_diffs) / n) if n > 0 else 0.0
        e_better = _betting_e_value(paired_diffs, null_mean=0.0, direction=+1)
        e_worse = _betting_e_value(paired_diffs, null_mean=self.futility_margin, direction=-1)
        ci_lo, ci_hi = empirical_bernstein_cs(paired_diffs, alpha=self.alpha)

        if n < self.min_n:
            return SequentialDecision(n, mean_d, e_worse, e_better, ci_lo, ci_hi, "continue", f"n={n} < min_n={self.min_n}")

        # Gate 1: Fatal validity / syntax collapse (e.g. broken grammar or parser)
        if valid_flags is not None and len(valid_flags) == n:
            vrate = sum(1 for v in valid_flags if v) / n
            if vrate < self.min_valid_rate:
                return SequentialDecision(
                    n, mean_d, e_worse, e_better, ci_lo, ci_hi,
                    "stop_broken_validity",
                    f"valid_rate={vrate:.1%} < floor={self.min_valid_rate:.1%} at n={n}",
                )

        thresh = 1.0 / max(self.alpha, 1e-9)
        # Gate 2: Anytime-valid proof that candidate is strictly worse than anchor by > |futility_margin|
        if e_worse >= thresh:
            return SequentialDecision(
                n, mean_d, e_worse, e_better, ci_lo, ci_hi,
                "stop_dominated",
                f"anytime-valid dominated (e_worse={e_worse:.1f} >= {thresh:.1f}, mean_diff={mean_d:+.3f})",
            )

        # Gate 3: Anytime-valid proof of superiority (for optional early-declare arms)
        if e_better >= thresh:
            return SequentialDecision(
                n, mean_d, e_worse, e_better, ci_lo, ci_hi,
                "stop_superior",
                f"anytime-valid superior (e_better={e_better:.1f} >= {thresh:.1f}, mean_diff={mean_d:+.3f})",
            )

        return SequentialDecision(n, mean_d, e_worse, e_better, ci_lo, ci_hi, "continue", "evidence_accumulating")
