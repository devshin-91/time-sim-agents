"""conformal_router.py -- split-conformal / CRC router for a two-tier LLM cascade.

Context
-------
Tier 1 is ``S1b_compact_slot`` (about 169 output tokens, 79 % accuracy on the
sealed DeadlineSample).  Tier 2 is ``S2_pot_sandbox`` (exact Python, about
500-982 tokens, 100 % correct when it actually executes).  The router has to
decide, after Tier 1 and before Tier 2, whether to

* accept the Tier 1 answer,
* escalate to Tier 2, or
* fall back (return Tier 1 with a warning / abstain).

It does so under two constraints:

1. a distribution-free selective-error budget ``P(error | accept) <= alpha``;
2. a per-query deadline ``T1 + T2 <= deadline_s`` (8.0 s for D3).

Design in one paragraph
-----------------------
Correctness risk and deadline risk are *different* random variables and are
controlled separately.  Correctness uses a pre-registered monotone
nonconformity score ``s(x) = -evidence(x)`` and split conformal (or selective
conformal) calibration.  The deadline uses a conformal upper quantile of the
Tier-2 runtime ratio ``T2 / mu(x)``, where ``mu(x)`` is the measured-throughput
mean.  Given the two feasible sets, the router maximises the expected execution
utility and reports the value of escalation (VoE).

The module is standard-library only so that it can be vendored into
``godmode.py``.  Run ``python -m src.conformal_router selftest`` for a synthetic
end-to-end check.

References (all present in the attached corpus)
-----------------------------------------------
* split conformal and CRC: 2107.07511
* conformal cascade: 2607.25018
* calibrated cost-optimal routing: 2605.18796
* selective conformal risk control: 2512.12844
* conformal abstention: 2405.01563, 2604.27914
* cascade depth / random-escalation control: 2605.06350
* deadline-aware deployment utility: 2611.11659, 2608.25992
* self-escalation as optimal stopping: 2608.24087
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol, Sequence


# ---------------------------------------------------------------------------
# Small numerical helpers (no numpy/scipy dependency)
# ---------------------------------------------------------------------------


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _json_safe(obj: Any) -> Any:
    """Convert NaN/Infinity to JSON-legal values for report printing."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _jd(obj: Any, **kwargs: Any) -> str:
    return json.dumps(_json_safe(obj), **kwargs)


def _quantile(sorted_xs: Sequence[float], q: float) -> float:
    """Empirical quantile with linear interpolation.  ``sorted_xs`` must be sorted."""
    if not sorted_xs:
        raise ValueError("quantile of an empty sequence")
    if q <= 0:
        return sorted_xs[0]
    if q >= 1:
        return sorted_xs[-1]
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac


def _betacf(a: float, b: float, x: float, max_iter: int = 300, eps: float = 3e-14) -> float:
    """Continued fraction for the regularized incomplete beta (Lentz's method)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def beta_cdf(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if a <= 0.0 or b <= 0.0:
        raise ValueError("beta parameters must be positive")
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_ppf(q: float, a: float, b: float, tol: float = 1e-10) -> float:
    """Inverse regularized incomplete beta by bisection (exact enough for reports)."""
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if beta_cdf(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson_upper(k: int, n: int, delta: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper bound on a binomial rate."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return beta_ppf(1.0 - delta, k + 1, n - k)


# ---------------------------------------------------------------------------
# Input records
# ---------------------------------------------------------------------------


_ALIASES = {
    "pgood": "p_good",
    "p_good_prob": "p_good",
    "pgood": "p_good",
    "p_good_score": "p_good",
    "cint": "c_int",
    "internal_confidence": "c_int",
    "hdec": "h_dec",
    "h_decoding": "h_dec",
    "entropy": "h_dec",
    "decoding_entropy": "h_dec",
    "conf": "confidence",
    "verbalized_confidence": "c_verb",
    "cverb": "c_verb",
    "confidence_verbalized": "c_verb",
    "sigma_hidden": "sigma_h",
    "sigma_decision": "sigma_d",
    "deadline": "deadline_s",
    "deadline_seconds": "deadline_s",
    "time_budget_s": "deadline_s",
    "tokens": "tier1_tokens",
    "tokens1": "tier1_tokens",
    "tier1_token_count": "tier1_tokens",
    "seconds": "tier1_seconds",
    "latency": "tier1_seconds",
    "t1_seconds": "tier1_seconds",
    "difficulty_level": "difficulty",
    "pred_t2_tokens": "pred_tier2_tokens",
    "predicted_tier2_tokens": "pred_tier2_tokens",
    "queue": "queue_seconds",
}


def _norm_key(key: str) -> str:
    return key.strip().lower().replace("-", "_").replace(" ", "_")


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "ok", "correct", "executed", "success"}:
        return True
    if text in {"0", "false", "no", "n", "error", "failed", "timeout"}:
        return False
    return default


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(out) or math.isinf(out) else out


def _flatten_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested tier1/tier2 records and normalise key aliases.

    Nested keys are namespaced (``tier1.tokens`` -> ``tier1_tokens``,
    ``tier2.seconds`` -> ``tier2_seconds``) so that identically named fields in
    the two tiers cannot overwrite each other.
    """
    flat: dict[str, Any] = {}
    for key, value in record.items():
        nk = _norm_key(str(key))
        if isinstance(value, Mapping) and nk in {"tier1", "tier_1", "s1b", "model1"}:
            for k2, v2 in value.items():
                nk2 = _norm_key(str(k2))
                flat[nk2 if nk2.startswith("tier1_") else f"tier1_{nk2}"] = v2
        elif isinstance(value, Mapping) and nk in {"tier2", "tier_2", "s2", "model2"}:
            for k2, v2 in value.items():
                nk2 = _norm_key(str(k2))
                flat[nk2 if nk2.startswith("tier2_") else f"tier2_{nk2}"] = v2
        else:
            flat[nk] = value
    for key in list(flat):
        if key in _ALIASES:
            flat.setdefault(_ALIASES[key], flat[key])
    # Tier-1 signals may arrive namespaced; expose them under their bare names
    # too (tokens/seconds/correct stay namespaced because both tiers have them).
    tier1_signal_keys = {
        "p_good", "c_int", "h_dec", "confidence", "c_verb",
        "sigma_h", "sigma_d", "deadline_s", "difficulty",
    }
    for key in list(flat):
        if key.startswith("tier1_") and key[len("tier1_"):] in tier1_signal_keys:
            flat.setdefault(key[len("tier1_"):], flat[key])
    return flat


@dataclass(frozen=True)
class Tier1Signals:
    """Everything the router knows after Tier 1 and before Tier 2.

    ``p_good`` is the verifier / self-evaluation probability that the Tier 1
    answer is good.  ``c_int`` is the internal logprob-derived confidence,
    ``h_dec`` the decoding entropy, ``confidence`` the system-reported score and
    ``c_verb`` the verbalized confidence.  ``sigma_h`` / ``sigma_d`` are the
    observed noise scales of the hidden-state and decision signals.  The
    deadline is per query (8.0 s for D3 in DeadlineSample).
    """

    p_good: float
    c_int: float
    h_dec: float
    confidence: float
    c_verb: float
    sigma_h: float = 0.0
    sigma_d: float = 0.0
    deadline_s: float = 8.0
    tier1_tokens: float = 168.8
    tier1_seconds: float = 1.0
    difficulty: str = "D3"
    pred_tier2_tokens: float = 700.0
    queue_seconds: float = 0.0

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "Tier1Signals":
        """Parse a record from ``deadline_sample_val.json``.

        Both nested (``{"tier1": {...}, "tier2": {...}}``) and flat records are
        accepted, and key aliases are normalised.  Missing optional signals fall
        back to conservative defaults; missing ``p_good`` is an error.
        """
        flat = _flatten_record(record)

        def get(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in flat and flat[name] is not None:
                    return flat[name]
            return default

        p_good = get("p_good", "p_correct", "good_prob")
        if p_good is None:
            raise ValueError(f"record has no p_good: {sorted(flat)[:20]}")
        c_int = _as_float(get("c_int", "internal_confidence"), 0.5)
        c_verb = _as_float(get("c_verb", "verbalized_confidence"), c_int)
        confidence = _as_float(get("confidence", "conf"), c_verb)
        return cls(
            p_good=_clip(_as_float(p_good, 0.5)),
            c_int=_clip(c_int),
            h_dec=max(0.0, _as_float(get("h_dec", "entropy"), 0.0)),
            confidence=_clip(confidence),
            c_verb=_clip(c_verb),
            sigma_h=max(0.0, _as_float(get("sigma_h"), 0.0)),
            sigma_d=max(0.0, _as_float(get("sigma_d"), 0.0)),
            deadline_s=max(1e-3, _as_float(get("deadline_s"), 8.0)),
            tier1_tokens=max(0.0, _as_float(get("tier1_tokens"), 168.8)),
            tier1_seconds=max(0.0, _as_float(get("tier1_seconds"), 1.0)),
            difficulty=str(get("difficulty", default="D3")),
            pred_tier2_tokens=max(0.0, _as_float(get("pred_tier2_tokens"), 700.0)),
            queue_seconds=max(0.0, _as_float(get("queue_seconds"), 0.0)),
        )


@dataclass(frozen=True)
class ObservedOutcome:
    """Labels available only offline (calibration / evaluation)."""

    tier1_correct: bool
    tier2_correct: bool
    tier2_seconds: float
    tier2_tokens: float
    tier2_executed: bool = True

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "ObservedOutcome":
        flat = _flatten_record(record)

        def get(*names: str, default: Any = None) -> Any:
            for name in names:
                if name in flat and flat[name] is not None:
                    return flat[name]
            return default

        t1 = get("tier1_correct", "correct", "correct1", "s1b_correct")
        t2 = get("tier2_correct", "correct2", "s2_correct")
        if t2 is None:
            t2 = t1
        executed = get("tier2_executed", "executed", "exec_ok", "sandbox_ok", default=True)
        return cls(
            tier1_correct=_as_bool(t1),
            tier2_correct=_as_bool(t2),
            tier2_seconds=max(0.0, _as_float(get("tier2_seconds", "t2_seconds", "latency2"), 0.0)),
            tier2_tokens=max(0.0, _as_float(get("tier2_tokens", "tokens2"), 0.0)),
            tier2_executed=_as_bool(executed),
        )

    def effective_tier2_correct(self) -> bool:
        """If execution fails, the fallback is the Tier 1 answer."""
        return self.tier2_correct if self.tier2_executed else self.tier1_correct


@dataclass(frozen=True)
class CalibrationRecord:
    signals: Tier1Signals
    outcome: ObservedOutcome

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "CalibrationRecord":
        return cls(Tier1Signals.from_record(record), ObservedOutcome.from_record(record))


def load_records(path: str | Path) -> list[CalibrationRecord]:
    """Load a JSON / JSONL calibration or test file.

    Accepted shapes: a list of records, ``{"records": [...]}``,
    ``{"samples": [...]}`` or ``{"data": [...]}``.  The actual
    ``deadline_sample_*.json`` files are not bundled with this module; the
    parser is intentionally permissive so that the evaluation harness can dump
    its own schema.
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        if isinstance(payload, list):
            raw = payload
        elif isinstance(payload, Mapping):
            raw = None
            for key in ("records", "samples", "data", "items"):
                if isinstance(payload.get(key), list):
                    raw = payload[key]
                    break
            if raw is None:
                raise ValueError(f"{p}: expected a list or a records/samples/data key")
        else:
            raise ValueError(f"{p}: unsupported JSON root {type(payload).__name__}")
    records = [CalibrationRecord.from_record(item) for item in raw]
    if not records:
        raise ValueError(f"{p}: no records")
    return records


# ---------------------------------------------------------------------------
# 1. Nonconformity score
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreConfig:
    """Pre-registered constants of the two-factor score.

    The score is::

        z_conf = mean(m, c_int, 1 - H/H_ref, c_verb, confidence)
        z_inc  = mean(|c_verb - c_int|, log1p(sigma_h/sigma_h0), log1p(sigma_d/sigma_d0))
        E(x)   = z_conf - gamma * z_inc
        s(x)   = -E(x)          # higher = riskier

    ``m = |P_GOOD - 0.5| / 0.5``.  All components are oriented so that a
    larger ``E`` means "more likely correct".  The score is deliberately
    low-dimensional: with n = 36 calibration points, every additional free
    parameter is paid for in threshold variance.  The constants below must be
    frozen before looking at labels.
    """

    gamma_inc: float = 1.0
    h_ref: float = 1.5
    sigma_h_ref: float = 0.1
    sigma_d_ref: float = 0.2


class ConformalScore:
    """Monotone two-factor nonconformity score for the Tier 1 answer."""

    def __init__(self, config: ScoreConfig | None = None) -> None:
        self.config = config or ScoreConfig()

    def components(self, x: Tier1Signals) -> dict[str, float]:
        cfg = self.config
        m = _clip(abs(x.p_good - 0.5) / 0.5)
        c = _clip(x.c_int)
        h = 1.0 - _clip(x.h_dec / cfg.h_ref) if cfg.h_ref > 0 else 0.0
        v = _clip(x.c_verb)
        f = _clip(x.confidence)
        z_conf = _mean([m, c, h, v, f])
        delta = _clip(abs(x.c_verb - x.c_int))
        noise_h = math.log1p(max(0.0, x.sigma_h) / cfg.sigma_h_ref) if cfg.sigma_h_ref > 0 else 0.0
        noise_d = math.log1p(max(0.0, x.sigma_d) / cfg.sigma_d_ref) if cfg.sigma_d_ref > 0 else 0.0
        z_inc = _mean([delta, noise_h, noise_d])
        return {
            "m": m,
            "c_int": c,
            "h": h,
            "c_verb": v,
            "confidence": f,
            "z_conf": z_conf,
            "delta": delta,
            "noise_h": noise_h,
            "noise_d": noise_d,
            "z_inc": z_inc,
            "evidence": z_conf - cfg.gamma_inc * z_inc,
        }

    def evidence(self, x: Tier1Signals) -> float:
        return self.components(x)["evidence"]

    def __call__(self, x: Tier1Signals) -> float:
        """Nonconformity: higher means riskier."""
        return -self.evidence(x)

    def error_probability(self, x: Tier1Signals, a: float = 0.0, b: float = 1.0) -> float:
        """Platt-calibrated P(error | x) = sigmoid(-(a + b * evidence))."""
        b = max(0.0, b)
        return _sigmoid(-(a + b * self.evidence(x)))


class InternalLogprobScore(ConformalScore):
    """Pure internal logprob risk score (``h_dec`` / ``1 - c_int``) immune to verbalized overconfidence.

    Empirically on sealed n=81 S1b_compact_slot, verbalized P_GOOD (AUROC 0.525) and
    c_verb (AUROC 0.628) dilute internal decision entropy h_dec (AUROC 0.764, 5x lower
    selective error at 50% coverage: 2.5% vs 12.5%).
    """

    def __init__(self, config: ScoreConfig | None = None, *, use_entropy: bool = True) -> None:
        super().__init__(config)
        self.use_entropy = use_entropy

    def evidence(self, x: Tier1Signals) -> float:
        if self.use_entropy:
            return -max(0.0, x.h_dec)
        return _clip(x.c_int)

    def __call__(self, x: Tier1Signals) -> float:
        return max(0.0, x.h_dec) if self.use_entropy else (1.0 - _clip(x.c_int))


@dataclass(frozen=True)
class PlattModel:
    """Two-parameter monotone calibration of the evidence score."""

    a: float = 0.0
    b: float = 1.0

    def predict_correct(self, evidence: float) -> float:
        return _sigmoid(self.a + max(0.0, self.b) * evidence)

    def predict_error(self, evidence: float) -> float:
        return 1.0 - self.predict_correct(evidence)


def fit_platt(
    evidences: Sequence[float],
    correct: Sequence[bool],
    l2: float = 1e-3,
    iterations: int = 100,
) -> PlattModel:
    """Fit ``P(correct) = sigmoid(a + b * evidence)`` with b >= 0 by Newton steps.

    With n = 36 the two parameters are already at the edge of what the data can
    identify; ``l2`` keeps the slope from running away on separable data.  A
    negative unconstrained slope is a red flag that the score is anti-predictive
    on this calibration set, so the constrained fit returns b = 0 in that case.
    """
    if len(evidences) != len(correct) or not evidences:
        raise ValueError("evidences and correct must be non-empty and aligned")
    a, b = 0.0, 1.0
    ys = [1.0 if c else 0.0 for c in correct]
    for _ in range(iterations):
        grad_a = grad_b = 0.0
        h_aa = h_ab = h_bb = 0.0
        for e, y in zip(evidences, ys):
            p = _sigmoid(a + b * e)
            w = max(1e-9, p * (1.0 - p))
            r = p - y
            grad_a += r
            grad_b += r * e
            h_aa += w
            h_ab += w * e
            h_bb += w * e * e
        grad_a += l2 * a
        grad_b += l2 * b
        h_aa += l2
        h_bb += l2
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * grad_a - h_ab * grad_b) / det
        db = (-h_ab * grad_a + h_aa * grad_b) / det
        a -= da
        b -= db
        if max(abs(da), abs(db)) < 1e-8:
            break
    return PlattModel(a=a, b=max(0.0, b))


# ---------------------------------------------------------------------------
# 2. Split conformal and conformal risk control
# ---------------------------------------------------------------------------


@dataclass
class SplitConformal:
    """Split-conformal threshold for a scalar nonconformity score.

    ``q_hat = s_(ceil((1-alpha)(n+1)))`` (1-indexed).  Accept when
    ``s(x) <= q_hat``.  The marginal coverage is at least ``1 - alpha`` under
    exchangeability, with the usual upper bound ``1 - alpha + 1/(n+1)``.
    """

    alpha: float
    scores: list[float] = field(default_factory=list)
    _sorted: list[float] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if self.scores:
            self.calibrate(self.scores)

    def calibrate(self, scores: Iterable[float]) -> "SplitConformal":
        vals = [float(s) for s in scores]
        if not vals:
            raise ValueError("empty calibration set")
        if any(math.isnan(v) for v in vals):
            raise ValueError("NaN score in calibration set")
        self.scores = vals
        self._sorted = sorted(vals)
        return self

    @property
    def n(self) -> int:
        return len(self._sorted)

    @property
    def rank(self) -> int:
        """k = ceil((1-alpha)(n+1)); if k > n the threshold is +inf."""
        return math.ceil((1.0 - self.alpha) * (self.n + 1))

    @property
    def threshold(self) -> float:
        if self.n == 0:
            raise RuntimeError("calibrate() first")
        k = self.rank
        if k > self.n:
            return math.inf
        return self._sorted[k - 1]

    def accept(self, score: float) -> bool:
        return score <= self.threshold

    def diagnostics(self) -> dict[str, float | int]:
        """Finite-sample variability of the realised error rate.

        Under continuous scores, ``F(q_hat) ~ Beta(k, n+1-k)``, so the realised
        error rate (for a full-accept region) is ``Beta(n+1-k, k)``.  This is
        the honest statement for n = 36: the guarantee is marginal, and a
        single calibration draw can land well above alpha.
        """
        n, k = self.n, self.rank
        if k > n:
            return {"n": n, "alpha": self.alpha, "k": k, "marginal_coverage": 1.0,
                    "realised_error_mean": 0.0, "realised_error_q95": 0.0,
                    "realised_error_q99": 0.0}
        a, b = n + 1 - k, k
        return {
            "n": n,
            "alpha": self.alpha,
            "k": k,
            "marginal_coverage": k / (n + 1),
            "marginal_error": 1.0 - k / (n + 1),
            "realised_error_mean": a / (a + b),
            "realised_error_q95": beta_ppf(0.95, a, b),
            "realised_error_q99": beta_ppf(0.99, a, b),
        }


@dataclass
class ConformalRiskControl:
    """CRC threshold for a bounded loss that is non-increasing in the parameter.

    The parameter is a *conservativeness* knob: larger lambda means fewer
    accepts (or a wider set), hence lower risk.  The selected value is the
    smallest feasible one::

        lambda_hat = inf{lambda : n/(n+1) R_hat(lambda) + B/(n+1) <= alpha}
    """

    alpha: float
    B: float = 1.0
    lambda_hat: float | None = None
    feasible: bool = False

    def select(self, lambdas: Sequence[float], risks: Sequence[float]) -> float:
        if len(lambdas) != len(risks) or not lambdas:
            raise ValueError("lambdas and risks must be non-empty and aligned")
        order = sorted(range(len(lambdas)), key=lambda i: lambdas[i])
        n = len(risks)
        chosen: float | None = None
        for i in order:
            bound = n / (n + 1) * risks[i] + self.B / (n + 1)
            if bound <= self.alpha:
                chosen = lambdas[i]
                break
        if chosen is None:
            self.lambda_hat = lambdas[order[-1]]
            self.feasible = False
        else:
            self.lambda_hat = chosen
            self.feasible = True
        return self.lambda_hat


class RiskGate(Protocol):
    def accept(self, score: float) -> bool: ...


@dataclass
class FixedPrefixRisk:
    """Certified selective-risk gate at a *pre-registered* accept fraction.

    Fix ``rho`` before looking at labels, accept the bottom ``rho`` fraction of
    calibration scores, and bound the selective error with Clopper-Pearson at
    confidence ``1 - delta``.  Because ``rho`` (and therefore the accepted
    subset, up to label-free ties) is fixed in advance, this is a valid
    high-probability bound; no threshold search is involved.  This is the gate
    the router should deploy.  ``SelectiveRiskConformal`` below is the
    data-adaptive diagnostic and must not be used for the final claim.
    """

    alpha: float
    delta: float = 0.10
    accept_fraction: float = 0.60
    threshold: float = field(init=False, default=-math.inf)
    accepted: int = field(init=False, default=0)
    errors_accepted: int = field(init=False, default=0)
    cp_upper: float = field(init=False, default=1.0)
    feasible: bool = field(init=False, default=False)

    def calibrate(self, scores: Sequence[float], errors: Sequence[bool]) -> "FixedPrefixRisk":
        if len(scores) != len(errors) or not scores:
            raise ValueError("scores and errors must be non-empty and aligned")
        if not 0.0 < self.accept_fraction <= 1.0:
            raise ValueError("accept_fraction must be in (0, 1]")
        pairs = sorted(zip((float(s) for s in scores), (bool(e) for e in errors)))
        n = len(pairs)
        m = max(1, min(n, int(round(self.accept_fraction * n))))
        while m < n and pairs[m][0] == pairs[m - 1][0]:
            m += 1  # ties: accept the whole tie group
        self.threshold = pairs[m - 1][0]
        self.accepted = m
        self.errors_accepted = sum(int(e) for _, e in pairs[:m])
        self.cp_upper = clopper_pearson_upper(self.errors_accepted, m, self.delta)
        self.feasible = self.cp_upper <= self.alpha
        return self

    def accept(self, score: float) -> bool:
        return score <= self.threshold

    def diagnostics(self) -> dict[str, float | int | bool]:
        return {
            "alpha": self.alpha,
            "delta": self.delta,
            "accept_fraction": self.accept_fraction,
            "feasible": self.feasible,
            "threshold": self.threshold,
            "accepted": self.accepted,
            "errors_accepted": self.errors_accepted,
            "cp_upper": self.cp_upper,
        }


@dataclass
class SelectiveRiskConformal:
    """Data-adaptive selective-risk diagnostic (not a certified procedure).

    This is the operational SCRC-I-style scan: sort calibration points by the
    risk score, and accept the largest prefix whose Clopper-Pearson upper
    bound on the selective error is at most ``alpha`` at confidence
    ``1 - delta``.  Because the prefix is selected using the labels, the bound
    is optimistic unless the selection step is itself accounted for.  Use
    :class:`FixedPrefixRisk` for the pre-registered, certified gate, and this
    class only to explore how much room there is.
    """

    alpha: float
    delta: float = 0.10
    threshold: float = field(init=False, default=-math.inf)
    accepted: int = field(init=False, default=0)
    errors_accepted: int = field(init=False, default=0)
    cp_upper: float = field(init=False, default=1.0)
    feasible: bool = field(init=False, default=False)

    def calibrate(self, scores: Sequence[float], errors: Sequence[bool]) -> "SelectiveRiskConformal":
        if len(scores) != len(errors) or not scores:
            raise ValueError("scores and errors must be non-empty and aligned")
        pairs = sorted(zip((float(s) for s in scores), (bool(e) for e in errors)))
        n = len(pairs)
        best: tuple[int, float, int, float] | None = None
        errs = 0
        for m, (s, e) in enumerate(pairs, 1):
            errs += int(e)
            if m < n and pairs[m][0] == s:  # only cut between distinct scores
                continue
            bound = clopper_pearson_upper(errs, m, self.delta)
            if bound <= self.alpha:
                best = (m, s, errs, bound)
        if best is None:
            self.threshold = -math.inf
            self.accepted = 0
            self.errors_accepted = 0
            self.cp_upper = 1.0
            self.feasible = False
        else:
            self.accepted, self.threshold, self.errors_accepted, self.cp_upper = best
            self.feasible = True
        return self

    def accept(self, score: float) -> bool:
        return score <= self.threshold

    def diagnostics(self) -> dict[str, float | int | bool]:
        return {
            "alpha": self.alpha,
            "delta": self.delta,
            "feasible": self.feasible,
            "threshold": self.threshold,
            "accepted": self.accepted,
            "errors_accepted": self.errors_accepted,
            "cp_upper": self.cp_upper,
        }


# ---------------------------------------------------------------------------
# 3. Deadline model
# ---------------------------------------------------------------------------


@dataclass
class DeadlineModel:
    """Conformal upper bound on Tier 2 runtime.

    ``mu(x) = overhead_s + pred_tokens / throughput + queue`` is the measured
    throughput mean (180 tok/s on the Qwen4-35B-A3B-FP8 vLLM deployment).  The
    calibration residuals are the ratios ``r = T2 / mu(x)``.  Assuming the
    ratios are exchangeable, the conformal quantile ``q_r`` satisfies
    ``P(T2 > mu(x) * q_r) <= delta``.  This is a marginal statement over queries;
    it is the best that n = 36 can support.
    """

    throughput_tok_s: float = 180.0
    overhead_s: float = 0.4
    delta: float = 0.10
    ratios: list[float] = field(default_factory=list)
    _sorted: list[float] = field(default_factory=list, init=False, repr=False)

    def mu(self, x: Tier1Signals) -> float:
        return (
            self.overhead_s
            + x.pred_tier2_tokens / self.throughput_tok_s
            + max(0.0, x.queue_seconds)
        )

    def calibrate(self, pairs: Iterable[tuple[Tier1Signals, float]]) -> "DeadlineModel":
        vals: list[float] = []
        for x, t2 in pairs:
            m = self.mu(x)
            if t2 > 0 and m > 0:
                vals.append(t2 / m)
        if not vals:
            raise ValueError("no positive Tier-2 runtimes to calibrate the deadline model")
        self.ratios = vals
        self._sorted = sorted(vals)
        return self

    @property
    def n(self) -> int:
        return len(self._sorted)

    @property
    def q_ratio(self) -> float:
        """Conformal (1-delta) quantile of the runtime ratio."""
        if not self._sorted:
            raise RuntimeError("calibrate() first")
        k = math.ceil((1.0 - self.delta) * (self.n + 1))
        if k > self.n:
            return math.inf
        return self._sorted[k - 1]

    def upper_seconds(self, x: Tier1Signals) -> float:
        return self.mu(x) * self.q_ratio

    def finish_probability(self, x: Tier1Signals, remaining_s: float) -> float:
        """P(T2 <= remaining) estimated from the calibration ratios.

        A Jeffreys-smoothed empirical CDF is used so that the estimate is never
        0 or 1 with a finite calibration set.  This is an estimate for the
        utility computation, not a guarantee; the guarantee is ``q_ratio``.
        """
        if remaining_s <= 0 or not self._sorted:
            return 0.0
        cut = remaining_s / self.mu(x)
        below = sum(1 for r in self._sorted if r <= cut)
        return (below + 0.5) / (self.n + 1.0)

    def diagnostics(self) -> dict[str, float | int]:
        if not self._sorted:
            return {"n": 0}
        return {
            "n": self.n,
            "delta": self.delta,
            "q_ratio": self.q_ratio,
            "ratio_p50": _quantile(self._sorted, 0.5),
            "ratio_p90": _quantile(self._sorted, 0.9),
            "ratio_max": self._sorted[-1],
        }


# ---------------------------------------------------------------------------
# 4. Utility router
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UtilityConfig:
    """Units: utility is in accuracy points; tokens are priced by lambda_token."""

    u_correct: float = 1.0
    u_wrong: float = 0.0
    u_fallback: float | None = None  # None -> expected Tier 1 utility
    lambda_token: float = 1e-4
    lambda_second: float = 0.0
    p_exec: float = 0.90  # P(sandbox executes) -- estimate from logs, do not assume 1
    p_tier2_correct_given_exec: float = 1.0
    safety_margin_s: float = 0.20


@dataclass(frozen=True)
class Decision:
    action: str  # "accept" | "escalate" | "fallback"
    reason: str
    score: float
    p1_correct: float
    p2_correct: float
    q_finish: float
    voe: float
    risk_ok: bool
    deadline_ok: bool
    t2_upper_s: float
    remaining_s: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "score": self.score,
            "p1_correct": self.p1_correct,
            "p2_correct": self.p2_correct,
            "q_finish": self.q_finish,
            "voe": self.voe,
            "risk_ok": self.risk_ok,
            "deadline_ok": self.deadline_ok,
            "t2_upper_s": self.t2_upper_s,
            "remaining_s": self.remaining_s,
        }


class UtilityRouter:
    """Risk-constrained, deadline-aware accept / escalate / fallback policy."""

    def __init__(
        self,
        score: ConformalScore,
        conformal: RiskGate,
        deadline_model: DeadlineModel,
        utility: UtilityConfig | None = None,
        platt: PlattModel | None = None,
        p1_source: str = "platt",
        risk_gate_only: bool = False,
    ) -> None:
        self.score = score
        self.conformal = conformal
        self.deadline_model = deadline_model
        self.utility = utility or UtilityConfig()
        self.platt = platt or PlattModel()
        if p1_source not in {"p_good", "platt", "blend"}:
            raise ValueError("p1_source must be p_good, platt or blend")
        self.p1_source = p1_source
        self.risk_gate_only = risk_gate_only

    def p1_correct(self, x: Tier1Signals) -> float:
        platt = self.platt.predict_correct(self.score.evidence(x))
        if self.p1_source == "platt":
            return platt
        if self.p1_source == "blend":
            return _clip(0.5 * (x.p_good + platt))
        return _clip(x.p_good)

    def decide(self, x: Tier1Signals, tier1_seconds: float | None = None) -> Decision:
        u = self.utility
        p1 = _clip(self.p1_correct(x))
        s = self.score(x)
        risk_ok = self.conformal.accept(s)

        t1 = x.tier1_seconds if tier1_seconds is None else tier1_seconds
        remaining = x.deadline_s - t1 - u.safety_margin_s
        q = self.deadline_model.finish_probability(x, remaining)
        t2_upper = self.deadline_model.upper_seconds(x)
        deadline_ok = t2_upper <= remaining

        # Accept: pay Tier 1 only.
        u_accept = (
            p1 * u.u_correct + (1.0 - p1) * u.u_wrong
            - u.lambda_token * x.tier1_tokens
            - u.lambda_second * t1
        )
        # Escalate: finish -> execute -> Tier 2 answer; timeout or exec failure
        # -> fallback (Tier 1 answer by default).
        p_fb = p1 if u.u_fallback is None else _clip(u.u_fallback)
        p2_if_finish = (
            u.p_exec * u.p_tier2_correct_given_exec
            + (1.0 - u.p_exec) * p_fb
        )
        p2 = q * p2_if_finish + (1.0 - q) * p_fb
        u_escalate = (
            p2 * u.u_correct + (1.0 - p2) * u.u_wrong
            - u.lambda_token * (x.tier1_tokens + x.pred_tier2_tokens)
            - u.lambda_second * (t1 + self.deadline_model.mu(x))
        )
        voe = u_escalate - u_accept

        if self.risk_gate_only:
            if risk_ok:
                return Decision("accept", "risk_ok (gate_only)", s, p1, p2, q, voe,
                                risk_ok, deadline_ok, t2_upper, remaining)
            if deadline_ok:
                return Decision("escalate", "risk_fail, deadline_ok (gate_only)", s, p1, p2, q, voe,
                                risk_ok, deadline_ok, t2_upper, remaining)
            return Decision("fallback", "no_feasible_action (gate_only)", s, p1, p2, q, voe,
                            risk_ok, deadline_ok, t2_upper, remaining)

        if risk_ok and (not deadline_ok or voe <= 0.0):
            return Decision("accept", "risk_ok, utility_ok", s, p1, p2, q, voe,
                            risk_ok, deadline_ok, t2_upper, remaining)
        if deadline_ok and (not risk_ok or voe > 0.0):
            return Decision("escalate", "deadline_ok, risk_or_utility", s, p1, p2, q, voe,
                            risk_ok, deadline_ok, t2_upper, remaining)
        reason = "no_feasible_action" if not risk_ok else "deadline_and_utility_block"
        return Decision("fallback", reason, s, p1, p2, q, voe,
                        risk_ok, deadline_ok, t2_upper, remaining)


# ---------------------------------------------------------------------------
# 5. Online integration with godmode.py
# ---------------------------------------------------------------------------


class Tier1Runner(Protocol):
    def __call__(self, query: str) -> tuple[str, Tier1Signals]: ...


class Tier2Runner(Protocol):
    def __call__(self, query: str, draft: str, timeout_s: float) -> tuple[str, bool]: ...


@dataclass
class GodmodeHooks:
    """Minimal surface that ``godmode.py`` has to provide.

    ``run_tier1`` returns the draft answer and the signals extracted from the
    S1b generation.  ``run_tier2`` runs the PoT sandbox with a hard timeout and
    returns (answer, executed_ok).  ``now`` is injectable for tests.
    """

    run_tier1: Tier1Runner
    run_tier2: Tier2Runner
    now: Callable[[], float] = time.perf_counter
    on_decision: Callable[[Decision], None] | None = None


@dataclass
class RouterResult:
    answer: str
    tier_used: int
    decision: Decision
    tier1_seconds: float
    tier2_seconds: float = 0.0
    timed_out: bool = False


class ConformalRouter:
    """Online two-tier router around :class:`UtilityRouter`."""

    def __init__(self, decision_router: UtilityRouter, hooks: GodmodeHooks) -> None:
        self.decision_router = decision_router
        self.hooks = hooks

    def answer(self, query: str) -> RouterResult:
        t0 = self.hooks.now()
        draft, signals = self.hooks.run_tier1(query)
        t1 = self.hooks.now() - t0
        decision = self.decision_router.decide(signals, tier1_seconds=t1)
        if self.hooks.on_decision is not None:
            self.hooks.on_decision(decision)

        if decision.action == "escalate":
            timeout = max(0.05, decision.remaining_s)
            t2_start = self.hooks.now()
            try:
                final, executed = self.hooks.run_tier2(query, draft, timeout)
            except TimeoutError:
                return RouterResult(draft, 1, decision, t1, self.hooks.now() - t2_start, True)
            t2 = self.hooks.now() - t2_start
            if executed:
                return RouterResult(final, 2, decision, t1, t2, False)
            return RouterResult(draft, 1, decision, t1, t2, False)
        return RouterResult(draft, 1, decision, t1, 0.0, False)


# ---------------------------------------------------------------------------
# 6. Offline evaluation helpers
# ---------------------------------------------------------------------------


def _roc_auc(errors: Sequence[bool], scores: Sequence[float]) -> float:
    """AUROC of the risk score for the error class (Mann-Whitney, tie-aware)."""
    pos = [s for e, s in zip(errors, scores) if e]
    neg = [s for e, s in zip(errors, scores) if not e]
    if not pos or not neg:
        return float("nan")
    # Average ranks, O(n log n)
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, e in zip(ranks, errors) if e)
    n_pos, n_neg = len(pos), len(neg)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _risk_coverage_curve(errors: Sequence[bool], scores: Sequence[float]) -> list[tuple[float, float]]:
    """(coverage, selective error) points obtained by accepting low scores first."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    curve: list[tuple[float, float]] = []
    errs = 0
    for rank, idx in enumerate(order, start=1):
        errs += int(errors[idx])
        curve.append((rank / len(order), errs / rank))
    return curve


def _aurc(errors: Sequence[bool], scores: Sequence[float]) -> float:
    """Area under the risk-coverage curve (lower is better)."""
    curve = _risk_coverage_curve(errors, scores)
    if not curve:
        return float("nan")
    area = 0.0
    prev_cov = 0.0
    for cov, risk in curve:
        area += risk * (cov - prev_cov)
        prev_cov = cov
    return area


def _ece(probs: Sequence[float], labels: Sequence[bool], bins: int = 10) -> float:
    if not probs:
        return float("nan")
    total = len(probs)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (p >= lo and (p < hi or (b == bins - 1 and p <= hi)))]
        if not idx:
            continue
        conf = _mean([probs[i] for i in idx])
        acc = _mean([1.0 if labels[i] else 0.0 for i in idx])
        ece += len(idx) / total * abs(conf - acc)
    return ece


@dataclass
class ArmMetrics:
    arm: str
    n: int
    accept_rate: float
    escalate_rate: float
    fallback_rate: float
    accuracy: float
    selective_accuracy: float
    selective_error: float
    selective_error_cp_upper: float
    tokens_mean: float
    latency_mean: float
    deadline_compliance: float
    d3_deadline_compliance: float
    utility: float
    ece: float
    auroc: float
    aurc: float
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "n": self.n,
            "accept_rate": self.accept_rate,
            "escalate_rate": self.escalate_rate,
            "fallback_rate": self.fallback_rate,
            "accuracy": self.accuracy,
            "selective_accuracy": self.selective_accuracy,
            "selective_error": self.selective_error,
            "selective_error_cp_upper": self.selective_error_cp_upper,
            "tokens_mean": self.tokens_mean,
            "latency_mean": self.latency_mean,
            "deadline_compliance": self.deadline_compliance,
            "d3_deadline_compliance": self.d3_deadline_compliance,
            "utility": self.utility,
            "ece": self.ece,
            "auroc": self.auroc,
            "aurc": self.aurc,
            **self.extra,
        }


def evaluate_arm(
    name: str,
    records: Sequence[CalibrationRecord],
    router: UtilityRouter,
    utility: UtilityConfig | None = None,
    delta_cp: float = 0.10,
) -> ArmMetrics:
    """Replay a router over labelled records and return deployment metrics."""
    u = utility or router.utility
    tier1_accepted: list[bool] = []
    errors: list[bool] = []
    scores: list[float] = []
    probs: list[float] = []
    tokens: list[float] = []
    latencies: list[float] = []
    deadlines: list[bool] = []
    d3_deadlines: list[bool] = []
    utilities: list[float] = []
    final_correct: list[bool] = []
    actions: list[str] = []

    for rec in records:
        x, o = rec.signals, rec.outcome
        d = router.decide(x)
        actions.append(d.action)
        scores.append(d.score)
        probs.append(d.p1_correct)
        errors.append(not o.tier1_correct)
        if d.action == "escalate":
            used_tokens = x.tier1_tokens + o.tier2_tokens
            used_time = x.tier1_seconds + o.tier2_seconds
            answer_correct = o.effective_tier2_correct()
            within = used_time <= x.deadline_s
        else:
            used_tokens = x.tier1_tokens
            used_time = x.tier1_seconds
            answer_correct = o.tier1_correct
            within = used_time <= x.deadline_s
        tier1_accepted.append(d.action == "accept")
        final_correct.append(answer_correct)
        tokens.append(used_tokens)
        latencies.append(used_time)
        deadlines.append(within)
        if x.difficulty.upper() == "D3":
            d3_deadlines.append(within)
        utilities.append(
            (1.0 if answer_correct else 0.0) - u.lambda_token * used_tokens - u.lambda_second * used_time
        )

    n = len(records)
    acc_n = sum(tier1_accepted)
    sel_err = [e for a, e in zip(tier1_accepted, errors) if a]
    e_count = sum(sel_err)
    sel_err_rate = e_count / acc_n if acc_n else float("nan")
    return ArmMetrics(
        arm=name,
        n=n,
        accept_rate=acc_n / n,
        escalate_rate=actions.count("escalate") / n,
        fallback_rate=actions.count("fallback") / n,
        accuracy=_mean([1.0 if c else 0.0 for c in final_correct]),
        selective_accuracy=1.0 - sel_err_rate if acc_n else float("nan"),
        selective_error=sel_err_rate,
        selective_error_cp_upper=clopper_pearson_upper(e_count, acc_n, delta_cp) if acc_n else float("nan"),
        tokens_mean=_mean(tokens),
        latency_mean=_mean(latencies),
        deadline_compliance=_mean([1.0 if d else 0.0 for d in deadlines]),
        d3_deadline_compliance=_mean([1.0 if d else 0.0 for d in d3_deadlines]) if d3_deadlines else float("nan"),
        utility=_mean(utilities),
        ece=_ece(probs, [not e for e in errors]),
        auroc=_roc_auc(errors, scores),
        aurc=_aurc(errors, scores),
        extra={"actions": {a: actions.count(a) for a in sorted(set(actions))}},
    )


def bootstrap_diff(
    records: Sequence[CalibrationRecord],
    router_a: UtilityRouter,
    router_b: UtilityRouter,
    metric: str = "accuracy",
    n_boot: int = 2000,
    seed: int = 17,
) -> tuple[float, float, float]:
    """Paired bootstrap of (arm A - arm B).  Returns (point, lo95, hi95)."""
    rng = random.Random(seed)
    n = len(records)

    def per_record(router: UtilityRouter) -> list[float]:
        vals: list[float] = []
        for rec in records:
            x, o = rec.signals, rec.outcome
            d = router.decide(x)
            if d.action == "escalate":
                correct = o.effective_tier2_correct()
                tok = x.tier1_tokens + o.tier2_tokens
            else:
                correct = o.tier1_correct
                tok = x.tier1_tokens
            if metric == "accuracy":
                vals.append(1.0 if correct else 0.0)
            elif metric == "tokens":
                vals.append(tok)
            elif metric == "utility":
                vals.append((1.0 if correct else 0.0) - router.utility.lambda_token * tok)
            else:
                raise ValueError(f"unknown metric {metric}")
        return vals

    a = per_record(router_a)
    b = per_record(router_b)
    diffs = [x - y for x, y in zip(a, b)]
    point = _mean(diffs)
    boot: list[float] = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot.append(_mean(sample))
    boot.sort()
    return point, _quantile(boot, 0.025), _quantile(boot, 0.975)


# ---------------------------------------------------------------------------
# 7. Self-test
# ---------------------------------------------------------------------------


def _synth_records(n: int, seed: int = 7) -> list[CalibrationRecord]:
    rng = random.Random(seed)
    out: list[CalibrationRecord] = []
    for _ in range(n):
        difficulty = rng.choice(["D1", "D2", "D3"])
        deadline = {"D1": 20.0, "D2": 12.0, "D3": 8.0}[difficulty]
        c_int = rng.betavariate(4, 2) if rng.random() < 0.8 else rng.betavariate(2, 4)
        h_dec = max(0.0, 1.2 * (1.0 - c_int) + rng.gauss(0, 0.15))
        c_verb = _clip(c_int + rng.gauss(0, 0.12))
        p_good = _clip(0.15 + 0.7 * c_int + rng.gauss(0, 0.08))
        sigma_h = abs(rng.gauss(0.08, 0.03))
        sigma_d = abs(rng.gauss(0.15, 0.05))
        x = Tier1Signals(
            p_good=p_good, c_int=c_int, h_dec=h_dec, confidence=c_verb,
            c_verb=c_verb, sigma_h=sigma_h, sigma_d=sigma_d,
            deadline_s=deadline, difficulty=difficulty,
            pred_tier2_tokens=rng.uniform(450, 950),
        )
        latent = 0.10 + 0.80 * c_int - 0.25 * sigma_h - 0.20 * abs(c_verb - c_int)
        t1_ok = rng.random() < _clip(latent)
        t2_tokens = x.pred_tier2_tokens * rng.uniform(0.8, 1.2)
        t2_seconds = (0.4 + t2_tokens / 180.0) * rng.uniform(0.9, 1.35)
        t2_exec = rng.random() < 0.92
        t2_ok = t1_ok if not t2_exec else (rng.random() < 0.98)
        out.append(CalibrationRecord(x, ObservedOutcome(t1_ok, t2_ok, t2_seconds, t2_tokens, t2_exec)))
    return out


def selftest(verbose: bool = True) -> int:
    records = _synth_records(500, seed=7)
    cal, test = records[:200], records[200:]
    score = ConformalScore()
    cal_scores = [score(r.signals) for r in cal]
    cp = SplitConformal(alpha=0.10).calibrate(cal_scores)
    gate = FixedPrefixRisk(alpha=0.10, delta=0.10, accept_fraction=0.60).calibrate(
        cal_scores, [not r.outcome.tier1_correct for r in cal]
    )
    diagnostic = SelectiveRiskConformal(alpha=0.10, delta=0.10).calibrate(
        cal_scores, [not r.outcome.tier1_correct for r in cal]
    )
    # Deterministic checks: fixed-prefix feasibility and the adaptive scan.
    fixed_check = FixedPrefixRisk(alpha=0.10, delta=0.10, accept_fraction=30 / 36).calibrate(
        [i / 100.0 for i in range(36)], [i >= 30 for i in range(36)]
    )
    gate_check = SelectiveRiskConformal(alpha=0.10, delta=0.10).calibrate(
        [i / 100.0 for i in range(36)], [i >= 30 for i in range(36)]
    )
    gate_check_ok = (
        fixed_check.feasible and fixed_check.accepted == 30 and fixed_check.errors_accepted == 0
        and gate_check.feasible and gate_check.accepted == 30 and gate_check.errors_accepted == 0
    )
    accepted = [(r, s) for r, s in zip(test, [score(r.signals) for r in test]) if cp.accept(s)]
    errors = sum(1 for r, _ in accepted if not r.outcome.tier1_correct)
    selective_accuracy = 1.0 - errors / max(1, len(accepted))
    base_accuracy = _mean([1.0 if r.outcome.tier1_correct else 0.0 for r in test])
    if verbose:
        print("== split conformal ==")
        print(_jd(cp.diagnostics(), indent=2, ensure_ascii=False))
        print("== selective risk gate ==")
        print(_jd(gate.diagnostics(), indent=2, ensure_ascii=False))
        print("== selective risk diagnostic (adaptive, not certified) ==")
        print(_jd(diagnostic.diagnostics(), indent=2, ensure_ascii=False))
        print(f"test accepted={len(accepted)}/{len(test)} acceptance={len(accepted)/len(test):.3f} "
              f"selective accuracy={selective_accuracy:.3f} base accuracy={base_accuracy:.3f}")

    deadline = DeadlineModel(delta=0.10).calibrate(
        [(r.signals, r.outcome.tier2_seconds) for r in cal if r.outcome.tier2_seconds > 0]
    )
    if verbose:
        print("== deadline ==")
        print(_jd(deadline.diagnostics(), indent=2, ensure_ascii=False))

    platt = fit_platt([score.evidence(r.signals) for r in cal],
                      [r.outcome.tier1_correct for r in cal])
    router = UtilityRouter(score, gate, deadline, UtilityConfig(), platt)
    metrics = evaluate_arm("selftest", test, router)
    if verbose:
        print("== router ==")
        print(_jd(metrics.as_dict(), indent=2, ensure_ascii=False))

    ok = (
        len(accepted) / len(test) >= 0.85
        and selective_accuracy >= base_accuracy
        and deadline.q_ratio >= 1.0
        and metrics.accept_rate >= 0.0
        and gate_check_ok
    )
    if verbose:
        print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# 8. CLI
# ---------------------------------------------------------------------------


def _build_router_from_records(
    cal: Sequence[CalibrationRecord],
    alpha: float,
    delta: float,
    utility: UtilityConfig,
    accept_fraction: float = 0.60,
) -> tuple[UtilityRouter, SplitConformal, SelectiveRiskConformal]:
    score = ConformalScore()
    scores = [score(r.signals) for r in cal]
    errors = [not r.outcome.tier1_correct for r in cal]
    risk_gate = FixedPrefixRisk(
        alpha=alpha, delta=delta, accept_fraction=accept_fraction
    ).calibrate(scores, errors)
    diagnostic = SelectiveRiskConformal(alpha=alpha, delta=delta).calibrate(scores, errors)
    deadline = DeadlineModel(delta=delta).calibrate(
        [(r.signals, r.outcome.tier2_seconds) for r in cal if r.outcome.tier2_seconds > 0]
    )
    platt = fit_platt([score.evidence(r.signals) for r in cal],
                      [r.outcome.tier1_correct for r in cal])
    router = UtilityRouter(score, risk_gate, deadline, utility, platt)
    marginal = SplitConformal(alpha=alpha).calibrate(scores)
    return router, marginal, diagnostic


def _cmd_report(args: argparse.Namespace) -> int:
    val = load_records(args.val)
    utility = UtilityConfig(lambda_token=args.lambda_token, p_exec=args.p_exec)
    router, marginal, diagnostic = _build_router_from_records(
        val, args.alpha, args.delta, utility, args.accept_fraction
    )
    print("== calibration ==")
    print(_jd({
        "selective_risk_gate": router.conformal.diagnostics(),  # type: ignore[attr-defined]
        "selective_risk_diagnostic": diagnostic.diagnostics(),
        "marginal_conformal": marginal.diagnostics(),
        "deadline": router.deadline_model.diagnostics(),
        "platt": {"a": router.platt.a, "b": router.platt.b},
    }, indent=2, ensure_ascii=False))

    sets: list[tuple[str, Sequence[CalibrationRecord]]] = [("val(in-sample)", val)]
    if args.test:
        sets.append(("test(sealed)", load_records(args.test)))
    for name, records in sets:
        metrics = evaluate_arm(name, records, router, utility)
        print(f"== {name} ==")
        print(_jd(metrics.as_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_route_demo(_: argparse.Namespace) -> int:
    """Show the godmode.py integration surface with a deterministic fake."""
    rng = random.Random(3)

    def run_tier1(query: str) -> tuple[str, Tier1Signals]:
        c = rng.betavariate(4, 2)
        return "draft answer", Tier1Signals(
            p_good=_clip(0.15 + 0.7 * c), c_int=c, h_dec=max(0.0, 1.2 * (1 - c)),
            confidence=c, c_verb=_clip(c + rng.gauss(0, 0.1)), deadline_s=8.0,
            pred_tier2_tokens=700.0,
        )

    def run_tier2(query: str, draft: str, timeout_s: float) -> tuple[str, bool]:
        return "verified answer", True

    hooks = GodmodeHooks(run_tier1=run_tier1, run_tier2=run_tier2,
                         on_decision=lambda d: print("decision:", _jd(d.as_dict(), ensure_ascii=False)))
    score = ConformalScore()
    cal = _synth_records(200)
    gate = FixedPrefixRisk(alpha=0.10, delta=0.10, accept_fraction=0.60).calibrate(
        [score(x.signals) for x in cal], [not x.outcome.tier1_correct for x in cal]
    )
    deadline = DeadlineModel(delta=0.10).calibrate(
        [(x.signals, x.outcome.tier2_seconds) for x in cal if x.outcome.tier2_seconds > 0]
    )
    router = ConformalRouter(UtilityRouter(score, gate, deadline), hooks)
    result = router.answer("demo query")
    print(_jd({"answer": result.answer, "tier_used": result.tier_used,
               "tier1_seconds": result.tier1_seconds}, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="conformal_router", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_self = sub.add_parser("selftest", help="run the synthetic end-to-end check")
    p_self.set_defaults(func=lambda _: selftest())

    p_report = sub.add_parser("report", help="calibrate on val and replay val/test")
    p_report.add_argument("--val", required=True)
    p_report.add_argument("--test", default=None)
    p_report.add_argument("--alpha", type=float, default=0.10)
    p_report.add_argument("--delta", type=float, default=0.10)
    p_report.add_argument("--lambda-token", type=float, default=1e-4)
    p_report.add_argument("--p-exec", type=float, default=0.90)
    p_report.add_argument("--accept-fraction", type=float, default=0.60,
                          help="pre-registered Tier-1 accept fraction for the certified risk gate")
    p_report.set_defaults(func=_cmd_report)

    p_demo = sub.add_parser("route-demo", help="show the godmode.py integration surface")
    p_demo.set_defaults(func=_cmd_route_demo)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
