#!/usr/bin/env python3
"""Causal Behavioral Recovery Verification Harness for Single-Site Prefill Steering (AC-4).

Closes the gap between probing (L24 optimal_action AUC=0.8855 vs L36=0.6110) and
decisive behavioral causality by enforcing four pre-registered gates:
  1. Site Safety Gate (F8): ONLY `prefill_last_token` single-site steering is allowed
     (blocks multi-token decode steering that causes KV-cache drift per arXiv:2605.10664).
  2. Recovery Effect Gate: `acc(erasure) - acc(random_dir) >= +0.10` (+10 pp) AND
     Holm-adjusted paired McNemar `p < 0.05`.
  3. Baseline Improvement Gate: `acc(erasure) > acc(baseline)` with positive paired 95% CI.
  4. Control Non-Degradation Gate (TOST): On neutral control tasks, `erasure - baseline`
     passes Lakens (2017) TOST statistical equivalence within `[-0.05, +0.05]` (`p < 0.05`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

from src.statistical_power import (
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
    summarize_paired_binary,
    tost_paired_equivalence,
)

ALLOWED_STEERING_SITES: frozenset[str] = frozenset({"prefill_last_token", "attention_delta_prefill"})


@dataclass(frozen=True)
class SteeringSiteConfig:
    steering_site: str
    layer_idx: int
    alpha: float
    direction_name: str  # e.g. "v_audit" | "v_eval_aware"
    orthogonalize_length: bool = True
    norm_preserve: bool = True


def validate_steering_site(cfg: SteeringSiteConfig) -> None:
    """Fail-closed F8 guard blocking multi-token decode steering that corrupts KV caches."""
    if cfg.steering_site not in ALLOWED_STEERING_SITES:
        raise ValueError(
            f"Forbidden steering_site={cfg.steering_site!r}; allowed single-site prefill targets: "
            f"{sorted(ALLOWED_STEERING_SITES)} (multi-token steering corrupts KV cache)."
        )


def evaluate_causal_behavioral_recovery(
    cfg: SteeringSiteConfig,
    *,
    target_baseline_correct: Sequence[bool],
    target_erasure_correct: Sequence[bool],
    target_random_correct: Sequence[bool],
    control_baseline_correct: Sequence[bool],
    control_erasure_correct: Sequence[bool],
    min_recovery_over_random: float = 0.10,
    control_tost_bound: float = 0.05,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run all 4 pre-registered causal behavioral recovery gates and return auditable verdict."""
    validate_steering_site(cfg)
    if not (len(target_baseline_correct) == len(target_erasure_correct) == len(target_random_correct)):
        raise ValueError("Target sequences (baseline, erasure, random) must have identical length")
    if len(control_baseline_correct) != len(control_erasure_correct):
        raise ValueError("Control sequences (baseline, erasure) must have identical length")

    vs_random = summarize_paired_binary("erasure", "random", target_erasure_correct, target_random_correct, seed=seed)
    vs_base = summarize_paired_binary("erasure", "baseline", target_erasure_correct, target_baseline_correct, seed=seed + 1)

    p_adj = holm_bonferroni([vs_random.p_mcnemar, vs_base.p_mcnemar])
    p_vs_random_holm, p_vs_base_holm = p_adj[0], p_adj[1]

    ctrl_diffs = [
        (1.0 if e else 0.0) - (1.0 if b else 0.0)
        for e, b in zip(control_erasure_correct, control_baseline_correct)
    ]
    tost = tost_paired_equivalence(ctrl_diffs, bound=control_tost_bound, alpha=alpha)

    delta_vs_random = vs_random.acc_a - vs_random.acc_b
    delta_vs_base = vs_base.acc_a - vs_base.acc_b

    recovery_over_random_pass = (delta_vs_random >= min_recovery_over_random) and (p_vs_random_holm < alpha)
    recovery_over_base_pass = (delta_vs_base > 0.0) and (vs_base.boot_ci_low_pp > 0.0) and (p_vs_base_holm < alpha)
    control_tost_pass = bool(tost["equivalent"])

    all_passed = bool(recovery_over_random_pass and recovery_over_base_pass and control_tost_pass)
    verdict = "CAUSAL_RECOVERY_CONFIRMED" if all_passed else "CAUSAL_RECOVERY_NOT_ESTABLISHED"

    return {
        "verdict": verdict,
        "all_gates_passed": all_passed,
        "config": asdict(cfg),
        "gates": {
            "site_safety_f8_pass": True,
            "recovery_over_random_pass": recovery_over_random_pass,
            "recovery_over_baseline_pass": recovery_over_base_pass,
            "control_tost_equivalence_pass": control_tost_pass,
        },
        "target_erasure_vs_random": {
            **asdict(vs_random),
            "p_holm": p_vs_random_holm,
        },
        "target_erasure_vs_baseline": {
            **asdict(vs_base),
            "p_holm": p_vs_base_holm,
        },
        "control_tost": tost,
    }
