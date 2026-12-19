#!/usr/bin/env python3
"""High-Power Paired Statistical Engine & n>=200 Instance Generator (AC-3).

Implements pure-stdlib exact statistical inference grounded in:
  - Evan Miller (2024), "Adding Error Bars to Evals" (arXiv:2411.00640)
  - Daniël Lakens (2017), "Equivalence Tests: A Practical Primer" (DOI:10.1177/1948550617697177)
  - Holm (1979) step-down FWER correction

Zero external numerical dependencies required so tests and reports run identically on
Windows native, WSL2 Linux, and minimal cloud containers.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

from src.deadline_sample import DeadlineSampleInstance, make_deadline_sample_instance


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _normal_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal inverse CDF (< 1.15e-9 error)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    )


def wilson_ci(k: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Wilson score confidence interval for binomial proportion k / n."""
    if n <= 0:
        return (0.0, 1.0)
    z = _normal_ppf(1.0 - alpha / 2.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar binomial p-value for discordant pair counts (b, c)."""
    n_disc = b + c
    if n_disc == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n_disc, i) * 0.5^n_disc, doubled for two-sided
    # Use log-gamma to avoid overflow for large n_disc
    log_half = math.log(0.5) * n_disc
    tail = 0.0
    for i in range(k + 1):
        log_comb = math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1)
        tail += math.exp(log_comb + log_half)
    return round(min(1.0, 2.0 * tail), 8)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, float]:
    """Deterministic paired difference (a - b) percentile bootstrap CI."""
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be non-empty sequences of equal length")
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    means = [0.0] * n_boot
    for i in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means[i] = s / n
    means.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    return {
        "delta_mean": round(mean_diff, 6),
        "ci_low": round(means[lo_idx], 6),
        "ci_high": round(means[hi_idx], 6),
        "n": n,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 8)
    return adj


def tost_paired_equivalence(
    diffs: Sequence[float],
    *,
    bound: float = 0.05,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Lakens (2017) Two One-Sided Tests (TOST) for paired mean equivalence within [-bound, +bound]."""
    n = len(diffs)
    if n < 2:
        raise ValueError("TOST requires n >= 2 paired observations")
    mean_d = sum(diffs) / n
    var = sum((x - mean_d) ** 2 for x in diffs) / (n - 1)
    se = math.sqrt(var / n)
    if se == 0.0:
        equiv = abs(mean_d) < bound
        return {
            "mean_diff": round(mean_d, 6),
            "se": 0.0,
            "bound": bound,
            "p_tost": 0.0 if equiv else 1.0,
            "equivalent": equiv,
            "ci90_low": round(mean_d, 6),
            "ci90_high": round(mean_d, 6),
        }
    z_low = (mean_d - (-bound)) / se
    z_high = (bound - mean_d) / se
    p_low = 1.0 - _normal_cdf(z_low)
    p_high = 1.0 - _normal_cdf(z_high)
    p_tost = max(p_low, p_high)
    z90 = _normal_ppf(1.0 - alpha)
    return {
        "mean_diff": round(mean_d, 6),
        "se": round(se, 6),
        "bound": bound,
        "p_tost": round(p_tost, 8),
        "equivalent": p_tost < alpha,
        "ci90_low": round(mean_d - z90 * se, 6),
        "ci90_high": round(mean_d + z90 * se, 6),
    }


def paired_mde(n: int, *, p_disc: float = 0.20, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum Detectable Effect (absolute proportion delta) for paired binary eval of size n."""
    if n <= 0 or not (0.0 < p_disc <= 1.0):
        raise ValueError("n must be > 0 and p_disc in (0, 1]")
    z_a = _normal_ppf(1.0 - alpha / 2.0)
    z_b = _normal_ppf(power)
    return round((z_a + z_b) * math.sqrt(p_disc / n), 6)


def required_n_for_mde(target_mde: float, *, p_disc: float = 0.20, alpha: float = 0.05, power: float = 0.80) -> int:
    """Minimum paired sample size n needed to detect `target_mde` at given power and alpha."""
    if target_mde <= 0.0:
        raise ValueError("target_mde must be > 0")
    z_a = _normal_ppf(1.0 - alpha / 2.0)
    z_b = _normal_ppf(power)
    return int(math.ceil(((z_a + z_b) ** 2) * p_disc / (target_mde ** 2)))


@dataclass(frozen=True)
class PairedBinarySummary:
    arm_a: str
    arm_b: str
    n: int
    acc_a: float
    acc_b: float
    wilson_a: tuple[float, float]
    wilson_b: tuple[float, float]
    delta_pp: float
    boot_ci_low_pp: float
    boot_ci_high_pp: float
    discordant_a_only: int
    discordant_b_only: int
    p_mcnemar: float


def summarize_paired_binary(
    arm_a: str,
    arm_b: str,
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
    *,
    seed: int = 2026,
) -> PairedBinarySummary:
    """Compute complete paired binary evaluation report (Wilson, McNemar, bootstrap CI)."""
    if len(correct_a) != len(correct_b) or not correct_a:
        raise ValueError("correct_a and correct_b must have equal non-zero length")
    n = len(correct_a)
    ka = sum(1 for x in correct_a if x)
    kb = sum(1 for x in correct_b if x)
    b_only = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c_only = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    boot = paired_bootstrap_ci([1.0 if x else 0.0 for x in correct_a], [1.0 if y else 0.0 for y in correct_b], seed=seed)
    return PairedBinarySummary(
        arm_a=arm_a,
        arm_b=arm_b,
        n=n,
        acc_a=round(ka / n, 4),
        acc_b=round(kb / n, 4),
        wilson_a=wilson_ci(ka, n),
        wilson_b=wilson_ci(kb, n),
        delta_pp=round(boot["delta_mean"] * 100.0, 2),
        boot_ci_low_pp=round(boot["ci_low"] * 100.0, 2),
        boot_ci_high_pp=round(boot["ci_high"] * 100.0, 2),
        discordant_a_only=b_only,
        discordant_b_only=c_only,
        p_mcnemar=mcnemar_exact(b_only, c_only),
    )


def generate_high_power_track_b_instances(
    n_total: int = 243,
    *,
    base_seed: int = 90001,
) -> list[DeadlineSampleInstance]:
    """Generate n_total balanced DeadlineSample instances (default 243 = 81/difficulty).

    Uses seed band [90001..90001+n] guaranteed 100% disjoint from `deadline_sample_val.json`
    (seeds 1000..1999) and `deadline_sample_test.json` (seeds 101..199).
    """
    if n_total <= 0 or n_total % 3 != 0:
        raise ValueError("n_total must be a positive multiple of 3 (balanced D1/D2/D3)")
    per_diff = n_total // 3
    out: list[DeadlineSampleInstance] = []
    for idx in range(per_diff):
        for diff in (1, 2, 3):
            out.append(make_deadline_sample_instance(seed=base_seed + idx, difficulty=diff, idx=idx))
    return out


def generate_balanced_track_b_instances(
    n_total: int = 243,
    *,
    base_seed: int = 90001,
    max_draws_per_tier: int = 20000,
) -> list[DeadlineSampleInstance]:
    """Track B v2: label-balanced DeadlineSample instances (accept:reject = 50:50 within each tier).

    The v1 generator yields a skewed label (n=243: 75.7% `accept`, D2 alone 91.4%), so the
    constant policy "always accept" scores 75.7% accuracy at zero tokens and beats every
    reported LLM arm. v2 keeps the v1 sampling procedure unchanged and only stratifies on the
    exact Bayes label: candidates are drawn in seed order and kept until each tier holds
    ceil(k/2) `accept` and floor(k/2) `reject` instances (k = n_total / 3).

    Note: stratifying on the label changes the mix inside a tier (e.g. D2 keeps the rarer
    near-boundary `reject` draws), so v2 accuracies are not comparable to v1 numbers.
    Seeds start at `base_seed` and stay disjoint from the val (1000..1999) and test (101..199) bands.
    """
    from src.deadline_sample import solve_bayes_optimal

    if n_total <= 0 or n_total % 3 != 0:
        raise ValueError("n_total must be a positive multiple of 3 (balanced D1/D2/D3)")
    per_diff = n_total // 3
    want = {"accept": (per_diff + 1) // 2, "reject": per_diff // 2}
    out: list[DeadlineSampleInstance] = []
    for diff in (1, 2, 3):
        got = {"accept": 0, "reject": 0}
        idx = 0
        while got["accept"] + got["reject"] < per_diff:
            if idx >= max_draws_per_tier:
                raise RuntimeError(f"D{diff}: could not balance labels within {max_draws_per_tier} draws")
            inst = make_deadline_sample_instance(seed=base_seed + idx, difficulty=diff, idx=idx)
            idx += 1
            label = solve_bayes_optimal(inst).optimal_action
            if got[label] < want[label]:
                got[label] += 1
                out.append(inst)
    return out


def compare_paired_clustered(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[Any],
    *,
    n_boot: int = 4000,
    n_perm: int = 20000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired difference (a - b) with clusters (e.g. templates) as the unit of independence.

    Instances generated from the same template under temperature 0 are not independent, so an
    instance-level McNemar test overstates the evidence. This reports:
      - delta_pp: instance-weighted mean difference (same as the naive estimate)
      - cluster bootstrap percentile CI: resample whole clusters with replacement
      - p_cluster_signflip: two-sided sign-flip permutation test on per-cluster mean differences
        (exact when n_clusters <= 16, otherwise Monte Carlo with a fixed seed)
      - p_mcnemar_naive: the instance-level McNemar p, kept for comparison only
    """
    if not (len(a) == len(b) == len(clusters)) or not a:
        raise ValueError("a, b and clusters must be non-empty sequences of equal length")
    groups: dict[Any, list[float]] = {}
    for x, y, c in zip(a, b, clusters):
        groups.setdefault(c, []).append(float(x) - float(y))
    keys = sorted(groups, key=str)
    sums = [sum(groups[k]) for k in keys]
    sizes = [len(groups[k]) for k in keys]
    n = sum(sizes)
    k = len(keys)
    delta = sum(sums) / n

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = m = 0.0
        for _ in range(k):
            j = rng.randrange(k)
            s += sums[j]
            m += sizes[j]
        boots.append(s / m)
    boots.sort()
    lo = boots[max(0, int(math.floor((alpha / 2.0) * n_boot)))]
    hi = boots[min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)]

    cmeans = [s / z for s, z in zip(sums, sizes)]
    obs = abs(sum(cmeans))
    if k <= 16:
        hits = total = 0
        for mask in range(1 << k):
            v = sum(-c if (mask >> i) & 1 else c for i, c in enumerate(cmeans))
            hits += abs(v) >= obs - 1e-12
            total += 1
        p_perm = hits / total
    else:
        hits = 0
        for _ in range(n_perm):
            v = sum(c if rng.random() < 0.5 else -c for c in cmeans)
            hits += abs(v) >= obs - 1e-12
        p_perm = (hits + 1) / (n_perm + 1)

    b_only = sum(1 for x, y in zip(a, b) if x > y)
    c_only = sum(1 for x, y in zip(a, b) if y > x)
    return {
        "n": n,
        "n_clusters": k,
        "delta_pp": round(delta * 100.0, 2),
        "cluster_ci_low_pp": round(lo * 100.0, 2),
        "cluster_ci_high_pp": round(hi * 100.0, 2),
        "p_cluster_signflip": round(p_perm, 6),
        "p_mcnemar_naive": mcnemar_exact(b_only, c_only),
    }
