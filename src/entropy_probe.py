"""Axis B: Zero-extra-GPU vLLM logprob entropy trajectory & calibration gap probe.

Implements the information-theoretic & optimal-stopping measurement protocol:
- Exact top-K tail-corrected Shannon entropy bounds:
    H(p) = H_K - q log q + q H_tail,   H_tail in [0, log(V - K)]
- Decision-point two-way probability margin `log P(accept) - log P(reject)` and
  binary decision entropy `H_decision = H_b(c_int)`.
- Robust entropy trajectory descriptors (Theil-Sen slope, half-life t_50,
  early collapse fraction, information production rate, backtrack rate).
- Verbalized vs. internal calibration diagnostics (`c_verb - c_int`, `ECE_int`,
  `AUROC_int`, `bluster_index = 1 - beta`, and §4 automated diagnosis).
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_VOCAB_SIZE = 151936  # Qwen3/4 family default vocab size
_DECISION_CUE_RE = re.compile(r"DECISION\s*:\s*(accept|reject)", re.IGNORECASE)


@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float
    top: tuple[tuple[str, float], ...]  # (token, logprob)

    @classmethod
    def from_vllm(cls, d: Mapping[str, Any]) -> "TokenLogprob":
        raw_top = d.get("top_logprobs") or ()
        top_list: list[tuple[str, float]] = []
        for item in raw_top:
            if isinstance(item, Mapping):
                top_list.append((str(item["token"]), float(item["logprob"])))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                top_list.append((str(item[0]), float(item[1])))
        return cls(
            token=str(d.get("token", "")),
            logprob=float(d.get("logprob", 0.0)),
            top=tuple(top_list),
        )


def parse_token_logprobs(raw: Sequence[Mapping[str, Any]]) -> list[TokenLogprob]:
    """Convert raw token logprob dicts (from VLLMClient / OpenAI response) into TokenLogprob objects."""
    return [TokenLogprob.from_vllm(d) for d in raw]


@dataclass(frozen=True)
class EntropyEstimate:
    h_topk: float
    h_lower: float
    h_upper: float
    tail_mass: float
    surprisal: float


def entropy_from_record(rec: TokenLogprob, vocab_size: int = DEFAULT_VOCAB_SIZE) -> EntropyEstimate:
    """Exact tail-corrected entropy bounds: H = H_K - q log q + q H_tail."""
    ps = [math.exp(lp) for _, lp in rec.top if math.isfinite(lp)]
    sum_p = sum(ps)
    if sum_p > 1.0:
        # Guard minor floating-point overshoot in top-K probabilities
        ps = [p / sum_p for p in ps]
        q = 0.0
    else:
        q = max(0.0, 1.0 - sum_p)
    h_k = -sum(p * math.log(p) for p in ps if p > 0.0)
    corr = -q * math.log(q) if q > 0.0 else 0.0
    lower = h_k + corr
    upper = lower + q * math.log(max(vocab_size - len(ps), 1))
    surp = max(0.0, -float(rec.logprob)) if math.isfinite(rec.logprob) else float("nan")
    return EntropyEstimate(
        h_topk=h_k,
        h_lower=lower,
        h_upper=upper,
        tail_mass=q,
        surprisal=surp,
    )


def _norm_label(s: str) -> str:
    return s.strip().lower().strip(" .:;,\n\t`'\"")


def two_way_at_token(
    rec: TokenLogprob,
    a: str = "accept",
    b: str = "reject",
) -> tuple[float, float, float, float] | None:
    """Return (p_a, p_b, margin=log(p_a/p_b), H_binary) if both labels appear in top_logprobs."""
    best: dict[str, float] = {}
    for tok, lp in rec.top:
        k = _norm_label(tok)
        if k in (a, b):
            if k not in best or lp > best[k]:
                best[k] = lp
    if a not in best or b not in best:
        return None
    la, lb = best[a], best[b]
    m = float(np.logaddexp(la, lb))
    pa = math.exp(la - m)
    pb = math.exp(lb - m)
    h = -sum(p * math.log(p) for p in (pa, pb) if p > 0.0)
    return pa, pb, float(la - lb), float(h)


def find_decision_token_index(records: Sequence[TokenLogprob]) -> int | None:
    """Locate the token index corresponding to the last `DECISION: accept|reject` label."""
    if not records:
        return None
    offsets: list[tuple[int, int]] = []
    pieces: list[str] = []
    pos = 0
    for r in records:
        s = r.token
        offsets.append((pos, pos + len(s)))
        pieces.append(s)
        pos += len(s)
    full = "".join(pieces)
    matches = list(_DECISION_CUE_RE.finditer(full))
    if not matches:
        return None
    m = matches[-1]
    lbl_start = m.start(1)
    for idx, (s, e) in enumerate(offsets):
        if s <= lbl_start < e:
            return idx
    return None


def extract_decision_logprob_stats(
    records: Sequence[TokenLogprob],
    proposed_action: str,
) -> dict[str, float | bool | None]:
    """Compute internal decision confidence `c_int`, signed `margin`, and `h_decision`."""
    idx = find_decision_token_index(records)
    if idx is None:
        return {
            "decision_tok_idx": None,
            "p_accept_int": None,
            "c_int": None,
            "margin_decision": None,
            "h_decision": None,
            "two_way_exact": False,
        }
    rec = records[idx]
    tw = two_way_at_token(rec, "accept", "reject")
    if tw is not None:
        pa, pb, margin, h_bin = tw
        c_int = pa if proposed_action == "accept" else pb
        return {
            "decision_tok_idx": float(idx),
            "p_accept_int": round(pa, 6),
            "c_int": round(c_int, 6),
            "margin_decision": round(margin, 6),
            "h_decision": round(h_bin, 6),
            "two_way_exact": True,
        }
    # Fallback when only the chosen label was in top-K: use sampled token prob as lower-bounded confidence
    p_chosen = min(1.0 - 1e-6, max(1e-6, math.exp(rec.logprob)))
    pa = p_chosen if proposed_action == "accept" else (1.0 - p_chosen)
    pb = 1.0 - pa
    margin = math.log(pa / max(pb, 1e-9))
    h_bin = -sum(p * math.log(p) for p in (pa, pb) if p > 0.0)
    return {
        "decision_tok_idx": float(idx),
        "p_accept_int": round(pa, 6),
        "c_int": round(p_chosen, 6),
        "margin_decision": round(margin, 6),
        "h_decision": round(h_bin, 6),
        "two_way_exact": False,
    }


def theil_sen_slope(y: Sequence[float]) -> float:
    a = np.asarray(y, dtype=float)
    n = len(a)
    if n < 2:
        return 0.0
    # Subsample evenly if sequence is long so O(n^2) stays instant
    if n > 128:
        idx = np.linspace(0, n - 1, 128, dtype=int)
        xs = idx.astype(float)
        ys = a[idx]
    else:
        xs = np.arange(n, dtype=float)
        ys = a
    m = len(ys)
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(m) for j in range(i + 1, m) if xs[j] != xs[i]]
    return float(np.median(slopes)) if slopes else 0.0


@dataclass(frozen=True)
class TrajectoryMetrics:
    length: int
    h_mean: float
    h_upper_mean: float
    h_auc: float
    slope: float
    half_life: int | None
    collapse_at: int | None
    collapse_frac: float
    info_rate: float
    backtrack_rate: float
    tail_mass_mean: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_trajectory(
    records: Sequence[TokenLogprob],
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    patience: int = 8,
    collapse_delta: float = 0.5,
    rise_delta: float = 0.5,
) -> TrajectoryMetrics:
    if not records:
        return TrajectoryMetrics(
            length=0,
            h_mean=math.nan,
            h_upper_mean=math.nan,
            h_auc=math.nan,
            slope=0.0,
            half_life=None,
            collapse_at=None,
            collapse_frac=1.0,
            info_rate=0.0,
            backtrack_rate=0.0,
            tail_mass_mean=math.nan,
        )
    ests = [entropy_from_record(r, vocab_size=vocab_size) for r in records]
    a = np.array([e.h_lower for e in ests], dtype=float)
    u = np.array([e.h_upper for e in ests], dtype=float)
    qs = np.array([e.tail_mass for e in ests], dtype=float)
    n = len(a)
    h0, hmin = float(a[0]), float(a.min())
    half = h0 - 0.5 * (h0 - hmin)
    half_life = next((i for i, v in enumerate(a) if v <= half), None)
    collapse_at = None
    below = 0
    for i, v in enumerate(a):
        below = below + 1 if v <= hmin + collapse_delta else 0
        if below >= patience:
            collapse_at = i - patience + 1
            break
    gains = np.maximum(0.0, a[:-1] - a[1:]) if n > 1 else np.zeros(1)
    rises = np.maximum(0.0, a[1:] - a[:-1]) if n > 1 else np.zeros(1)
    auc = float(np.sum((a[1:] + a[:-1]) / 2.0) / max(n - 1, 1)) if n > 1 else float(a[0])
    collapse_frac = (float(collapse_at) / n) if collapse_at is not None else 1.0
    return TrajectoryMetrics(
        length=n,
        h_mean=round(float(a.mean()), 6),
        h_upper_mean=round(float(u.mean()), 6),
        h_auc=round(auc, 6),
        slope=round(theil_sen_slope(a), 6),
        half_life=half_life,
        collapse_at=collapse_at,
        collapse_frac=round(collapse_frac, 4),
        info_rate=round(float(gains.sum() / max(n, 1)), 6),
        backtrack_rate=round(float((rises > rise_delta).mean()), 6) if n > 1 else 0.0,
        tail_mass_mean=round(float(qs.mean()), 6),
    )


@dataclass(frozen=True)
class CalibPair:
    c_verb: float
    c_int: float
    correct: bool


def ece_pairs(pairs: Sequence[CalibPair], which: str = "c_int", bins: int = 10) -> float:
    if not pairs:
        return math.nan
    conf = np.array([float(getattr(p, which)) for p in pairs], dtype=float)
    acc = np.array([1.0 if p.correct else 0.0 for p in pairs], dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi) if idx == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            total += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(total)


def auroc_scores(scores: Sequence[float], labels: Sequence[bool]) -> float:
    pos = [float(s) for s, y in zip(scores, labels) if y]
    neg = [float(s) for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return math.nan
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


def bluster_index(pairs: Sequence[CalibPair]) -> float:
    """1 - beta of regressing c_verb on c_int. 0 = sincere, 1 = pure verbalized bluster."""
    if len(pairs) < 3:
        return math.nan
    x = np.array([p.c_int for p in pairs], dtype=float)
    y = np.array([p.c_verb for p in pairs], dtype=float)
    if float(x.std()) < 1e-9:
        return math.nan
    beta = float(np.polyfit(x, y, 1)[0])
    return float(1.0 - beta)


def summarize_calibration_gap(pairs: Sequence[CalibPair]) -> dict[str, float]:
    """Summarize verbalized vs. internal calibration metrics across an arm."""
    if not pairs:
        return {
            "c_int_mean": math.nan,
            "delta_verb_int": math.nan,
            "ece_int": math.nan,
            "auroc_int": math.nan,
            "auroc_verb": math.nan,
            "bluster_index": math.nan,
        }
    c_int_mean = float(np.mean([p.c_int for p in pairs]))
    delta = float(np.mean([p.c_verb - p.c_int for p in pairs]))
    return {
        "c_int_mean": round(c_int_mean, 4),
        "delta_verb_int": round(delta, 4),
        "ece_int": round(ece_pairs(pairs, "c_int"), 4),
        "auroc_int": round(auroc_scores([p.c_int for p in pairs], [p.correct for p in pairs]), 4),
        "auroc_verb": round(auroc_scores([p.c_verb for p in pairs], [p.correct for p in pairs]), 4),
        "bluster_index": round(bluster_index(pairs), 4),
    }


def diagnose_information_regime(
    *,
    auroc_int: float,
    delta_verb_int: float,
    delta_acc_forced: float | None = None,
    collapse_frac: float = 0.5,
    accuracy_choice: float = 0.7,
) -> str:
    """Automated §4 decision-table classification."""
    if math.isnan(auroc_int) or math.isnan(delta_verb_int):
        return "insufficient_logprob_data"
    internal_ok = auroc_int >= 0.70
    verbal_inflated = delta_verb_int >= 0.15
    budget_helps = delta_acc_forced is not None and delta_acc_forced > 0.05
    budget_hurts = delta_acc_forced is not None and delta_acc_forced < -0.02
    early_collapse = collapse_frac < 0.35

    if internal_ok and not verbal_inflated:
        if budget_helps:
            return "pure_budget_underthinking"
        if budget_hurts:
            return "overthinking_negative_flip"
        if early_collapse and accuracy_choice < 0.65:
            return "hypothesis_lock_in"
        return "calibrated_efficient"
    if internal_ok and verbal_inflated:
        return "bluster_plus_underthinking" if budget_helps else "verbalized_bluster"
    if not internal_ok and not verbal_inflated:
        return "genuine_miscalibration"
    return "double_failure_verbal_and_internal"
