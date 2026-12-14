"""Latent decoding, role-inverted DoLa, orthogonal subspace ITI, and conformal hybrid routing (Axis 4).

Sections
--------
io        : cache loading / schema validation (`activations.npz`)
streams   : 4-stream Hyper-Connection mixing and minimum-norm intervention synthesis
            (Qwen4-35B-A3B-FP8 verified layout: S=4 streams x d=2048 = 8192 total)
readout   : calibrated linear/MLP probes (L24 zero-token readout)
calib     : Platt / isotonic / split-conformal commit sets
contrast  : role-inverted DoLa (`m_res = m24 - lam * r`) and partial-correlation sign test
steer     : conditional orthogonal projection ITI with Gaussian depth schedule
route     : conformal 3-tier hybrid gate over T0 (L24 0-tok) / T1 (S1b) / T2 (CFG-S2)
audit     : random-direction bands (G1), sign flip (G2), label shuffle (G3), OOD (G4), LOCO (G5)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence

import numpy as np


# ======================================================================================
# 1. io — cache loading & schema validation
# ======================================================================================


class SchemaError(ValueError):
    """Raised when an activations cache is missing required keys or has invalid shape."""


@dataclass(frozen=True)
class Activations:
    h: np.ndarray  # (n, L, S, d) or (n, L, d)
    y_good: np.ndarray  # (n,) int8 {0, 1}
    y_prop: np.ndarray | None = None
    trial_id: np.ndarray | None = None
    category: np.ndarray | None = None
    difficulty: np.ndarray | None = None
    split: np.ndarray | None = None
    layers: np.ndarray | None = None

    def layer(self, layer_idx: int) -> np.ndarray:
        """Return (n, S, d) or (n, d) states at layer `layer_idx`."""
        if self.layers is not None:
            matches = np.where(self.layers == layer_idx)[0]
            if len(matches) == 0:
                raise KeyError(f"Layer {layer_idx} not in cached layers {self.layers.tolist()}")
            pos = int(matches[0])
        else:
            if layer_idx < 0 or layer_idx >= self.h.shape[1]:
                raise IndexError(f"Layer index {layer_idx} out of bounds for L={self.h.shape[1]}")
            pos = layer_idx
        return self.h[:, pos]


def _pick_key(data: Mapping[str, Any], aliases: Sequence[str]) -> np.ndarray | None:
    for k in aliases:
        if k in data:
            return np.asarray(data[k])
    return None


def load_activations(
    path: str | Path,
    *,
    layers: Sequence[int] | None = None,
    dtype: Any = np.float32,
) -> Activations:
    p = Path(path)
    if not p.exists():
        raise SchemaError(f"Activations file not found: {p}")
    raw = np.load(p, allow_pickle=True)
    h = _pick_key(raw, ("h", "activations", "hidden", "resid"))
    y_good = _pick_key(raw, ("y_good", "label", "y", "optimal_action"))
    if h is None:
        raise SchemaError(f"{p}: missing required hidden-state key (h/activations/hidden/resid)")
    if y_good is None:
        raise SchemaError(f"{p}: missing required label key (y_good/label/y)")
    if h.ndim not in (3, 4):
        raise SchemaError(f"{p}: h must be 3D (n,L,d) or 4D (n,L,S,d), got shape {h.shape}")
    if y_good.ndim != 1 or len(y_good) != h.shape[0]:
        raise SchemaError(f"{p}: y_good length {y_good.shape} does not match n={h.shape[0]}")

    h = h.astype(dtype, copy=False)
    y_good = y_good.astype(np.int8, copy=False)
    cached_layers = _pick_key(raw, ("layers", "layer_indices"))
    if cached_layers is not None:
        cached_layers = cached_layers.astype(np.int32, copy=False)
    if layers is not None:
        if cached_layers is not None:
            idxs = [int(np.where(cached_layers == l)[0][0]) for l in layers]
            h = h[:, idxs]
            cached_layers = np.asarray(layers, dtype=np.int32)
        else:
            h = h[:, list(layers)]
            cached_layers = np.asarray(layers, dtype=np.int32)

    return Activations(
        h=h,
        y_good=y_good,
        y_prop=_pick_key(raw, ("y_prop", "proposed_action")),
        trial_id=_pick_key(raw, ("trial_id", "instance_id")),
        category=_pick_key(raw, ("category", "condition")),
        difficulty=_pick_key(raw, ("difficulty",)),
        split=_pick_key(raw, ("split",)),
        layers=cached_layers,
    )


# ======================================================================================
# 2. streams — 4-stream Hyper-Connection algebra & minimum-norm allocation
# ======================================================================================


@dataclass(frozen=True)
class StreamLayout:
    """Hyper-Connection stream readout & minimum-norm intervention synthesis.

    Qwen4-35B-A3B-FP8 verified geometry: n_streams=4, hidden=2048 (total 8192).
    """

    n_streams: int = 4
    hidden: int = 2048
    mix: np.ndarray | None = None  # R: (d, S*d); None -> identity on stream 0
    reg: float = 1e-6

    def _R(self) -> np.ndarray:
        if self.mix is not None:
            return np.asarray(self.mix, dtype=np.float64)
        R = np.zeros((self.hidden, self.n_streams * self.hidden), dtype=np.float64)
        R[:, : self.hidden] = np.eye(self.hidden, dtype=np.float64)
        return R

    def mix_state(self, s: np.ndarray) -> np.ndarray:
        """Compute mixed readout h = R s for s with trailing dim S*d (or (..., S, d))."""
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim >= 2 and arr.shape[-2] == self.n_streams and arr.shape[-1] == self.hidden:
            arr = arr.reshape(*arr.shape[:-2], self.n_streams * self.hidden)
        R = self._R()
        return arr @ R.T

    def allocate(self, delta: np.ndarray) -> np.ndarray:
        """Minimum-norm stream perturbation ds minimizing ||ds||^2 s.t. R ds = delta.

        Closed form: ds* = R^T (R R^T + reg I)^-1 delta.
        """
        R = self._R()
        d = R.shape[0]
        gram = R @ R.T + self.reg * np.eye(d, dtype=np.float64)
        delta_arr = np.asarray(delta, dtype=np.float64)
        if delta_arr.ndim == 1:
            z = np.linalg.solve(gram, delta_arr)
            return R.T @ z
        # Batch (..., d)
        flat = delta_arr.reshape(-1, d).T  # (d, N)
        z = np.linalg.solve(gram, flat)
        return (R.T @ z).T.reshape(*delta_arr.shape[:-1], R.shape[1])

    def collateral(
        self,
        delta: np.ndarray,
        ds: np.ndarray,
        preserve: Sequence[np.ndarray] = (),
    ) -> dict[str, float]:
        """Measure reconstruction error ||R ds - delta||_2 and leakage onto preserved directions."""
        R = self._R()
        residual = (R @ np.asarray(ds, dtype=np.float64)) - np.asarray(delta, dtype=np.float64)
        l2 = float(np.linalg.norm(residual))
        leak = 0.0
        for u in preserve:
            u_arr = np.asarray(u, dtype=np.float64)
            u_norm = float(np.linalg.norm(u_arr))
            if u_norm > 0:
                leak += abs(float(np.dot(u_arr / u_norm, residual)))
        return {"l2_residual": l2, "preserve_leakage": leak, "total_collateral": l2 + leak}


# ======================================================================================
# 3. readout & calib — Zero-token L24 calibrated readout + split conformal
# ======================================================================================


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def binary_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Tie-aware Mann-Whitney ROC-AUC (no sklearn required)."""
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = float(np.sum(ranks[y == 1]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece_val += (float(np.sum(mask)) / len(y)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece_val)


def _fit_logistic_l2_primal(
    X: np.ndarray,
    y: np.ndarray,
    *,
    C: float = 1.0,
    max_iter: int = 80,
) -> tuple[np.ndarray, float]:
    """Primal Newton/IRLS solver for L2-regularized binary logistic regression (O(d^3))."""
    n, d = X.shape
    if n == 0:
        return np.zeros(d, dtype=np.float64), 0.0
    lam = 1.0 / max(C, 1e-8)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    yf = y.astype(np.float64)
    for _ in range(max_iter):
        z = X @ w + b
        p = _sigmoid(z)
        W = np.clip(p * (1.0 - p), 1e-6, 0.25)
        g_w = X.T @ (p - yf) + lam * w
        g_b = float(np.sum(p - yf))
        H_ww = (X.T * W) @ X + lam * np.eye(d, dtype=np.float64)
        H_wb = X.T @ W
        H_bb = float(np.sum(W)) + 1e-8
        H = np.empty((d + 1, d + 1), dtype=np.float64)
        H[:d, :d] = H_ww
        H[:d, d] = H_wb
        H[d, :d] = H_wb
        H[d, d] = H_bb
        g = np.concatenate([g_w, [g_b]])
        step = np.linalg.solve(H, g)
        w -= step[:d]
        b -= float(step[d])
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return w, b


def _fit_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    *,
    C: float = 1.0,
    max_iter: int = 80,
) -> tuple[np.ndarray, float]:
    """Exact L2-regularized binary logistic regression via Newton / IRLS.

    When d > n, applies a single reduced QR factorization X^T = Q R (Representer
    Theorem: optimal w* lies in row(X), so ||Q theta||_2 = ||theta||_2) to reduce
    per-iteration Hessian solve from O(d^3) to O(n^3) with exact mathematical equivalence.
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if n == 0:
        return np.zeros(d, dtype=np.float64), 0.0
    if d > n:
        Q, R = np.linalg.qr(X.T, mode="reduced")  # Q: (d, n), R: (n, n)
        theta, b = _fit_logistic_l2_primal(R.T, y, C=C, max_iter=max_iter)
        return Q @ theta, b
    return _fit_logistic_l2_primal(X, y, C=C, max_iter=max_iter)


@dataclass(frozen=True)
class ConformalSet:
    qhat: float
    delta: float

    def sets(self, p: np.ndarray) -> np.ndarray:
        """Boolean prediction set matrix (n, 2) for classes [0, 1]."""
        p1 = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
        p0 = 1.0 - p1
        thresh = 1.0 - self.qhat
        return np.stack([p0 >= thresh, p1 >= thresh], axis=-1)

    def commit_mask(self, p: np.ndarray) -> np.ndarray:
        """Commit iff conformal prediction set is a singleton (|C(x)| == 1)."""
        return np.sum(self.sets(p), axis=-1) == 1


@dataclass(frozen=True)
class ReadoutConfig:
    kind: Literal["linear", "mlp"] = "linear"
    pca_dim: int | None = 64
    C: float = 1.0
    calib: Literal["platt", "none"] = "platt"
    delta: float = 0.05


class Readout:
    """Zero-token L24 calibrated linear readout with fold-isolated PCA + Platt + Conformal."""

    def __init__(self, config: ReadoutConfig | None = None) -> None:
        self.config = config or ReadoutConfig()
        self._mean: np.ndarray | None = None
        self._proj: np.ndarray | None = None
        self._w: np.ndarray | None = None
        self._b: float = 0.0
        self._platt_a: float = 1.0
        self._platt_b: float = 0.0

    def _transform(self, X: np.ndarray) -> np.ndarray:
        Xc = np.asarray(X, dtype=np.float64) - self._mean
        if self._proj is not None:
            return Xc @ self._proj
        return Xc

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Readout":
        X64 = np.asarray(X, dtype=np.float64)
        self._mean = np.mean(X64, axis=0)
        Xc = X64 - self._mean
        if self.config.pca_dim is not None and self.config.pca_dim < min(X64.shape):
            _, _, vt = np.linalg.svd(Xc, full_matrices=False)
            self._proj = vt[: self.config.pca_dim].T
            Z = Xc @ self._proj
        else:
            self._proj = None
            Z = Xc
        self._w, self._b = _fit_logistic_l2(Z, np.asarray(y, dtype=np.int8), C=self.config.C)
        self._platt_a, self._platt_b = 1.0, 0.0
        return self

    def raw_scores(self, X: np.ndarray) -> np.ndarray:
        assert self._w is not None and self._mean is not None
        return self._transform(X) @ self._w + self._b

    def calibrate(self, X: np.ndarray, y: np.ndarray) -> "Readout":
        """Fit Platt scaling on held-out calibration fold (never reuse training fold!)."""
        if self.config.calib == "none":
            return self
        s = self.raw_scores(X)[:, None]
        w_p, b_p = _fit_logistic_l2(s, np.asarray(y, dtype=np.int8), C=100.0)
        self._platt_a = max(0.0, float(w_p[0]))
        self._platt_b = float(b_p)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        s = self.raw_scores(X)
        return _sigmoid(self._platt_a * s + self._platt_b)

    def conformal(self, X: np.ndarray, y: np.ndarray, *, delta: float | None = None) -> ConformalSet:
        d = self.config.delta if delta is None else delta
        p1 = self.predict_proba(X)
        y_arr = np.asarray(y, dtype=np.int8)
        p_true = np.where(y_arr == 1, p1, 1.0 - p1)
        scores = np.sort(1.0 - p_true)
        n = len(scores)
        k = min(n, max(1, math.ceil((n + 1) * (1.0 - d))))
        qhat = float(scores[k - 1])
        return ConformalSet(qhat=qhat, delta=d)


# ======================================================================================
# 4. contrast — Role-Inverted DoLa (`m_res = m24 - lam * r`) & partial correlation test
# ======================================================================================


@dataclass(frozen=True)
class LayerContrast:
    trusted: int = 24
    suspect: int = 36
    lam: float = 0.0
    apc_from: int = 24
    apc_alpha: float = 0.1
    jsd_gate: float | None = None
    slope: float = 1.0
    intercept: float = 0.0

    def residual(self, m24: np.ndarray, m36: np.ndarray) -> np.ndarray:
        return np.asarray(m36, dtype=np.float64) - (self.intercept + self.slope * np.asarray(m24, dtype=np.float64))

    def margin(self, m24: np.ndarray, m36: np.ndarray) -> np.ndarray:
        return np.asarray(m24, dtype=np.float64) - self.lam * self.residual(m24, m36)

    def fit_residual(self, m24: np.ndarray, m36: np.ndarray) -> "LayerContrast":
        x = np.asarray(m24, dtype=np.float64)
        y = np.asarray(m36, dtype=np.float64)
        vx = float(np.var(x))
        slope = float(np.cov(x, y, ddof=0)[0, 1] / vx) if vx > 1e-12 else 1.0
        intercept = float(np.mean(y) - slope * np.mean(x))
        return LayerContrast(
            trusted=self.trusted,
            suspect=self.suspect,
            lam=self.lam,
            apc_from=self.apc_from,
            apc_alpha=self.apc_alpha,
            jsd_gate=self.jsd_gate,
            slope=slope,
            intercept=intercept,
        )


def optimal_lambda(
    m24: np.ndarray,
    m36: np.ndarray,
    y: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Estimate optimal residual contrast lambda* and partial correlation rho(y, m36 | m24) with 95% CI.

    Theory (Section 3.3): lambda* > 0 iff rho(y, m36 | m24) < 0 (role-inverted DoLa valid).
    """
    x24 = np.asarray(m24, dtype=np.float64)
    x36 = np.asarray(m36, dtype=np.float64)
    ys = np.where(np.asarray(y) > 0, 1.0, -1.0)

    def _fit_once(a24: np.ndarray, a36: np.ndarray, ay: np.ndarray) -> tuple[float, float]:
        lc = LayerContrast().fit_residual(a24, a36)
        r = lc.residual(a24, a36)
        # Partial out m24 from y as well for partial correlation
        vy24 = float(np.var(a24))
        by = float(np.cov(a24, ay, ddof=0)[0, 1] / vy24) if vy24 > 1e-12 else 0.0
        ry = ay - (float(np.mean(ay)) + by * (a24 - float(np.mean(a24))))
        vr = float(np.var(r))
        vry = float(np.var(ry))
        if vr <= 1e-12 or vry <= 1e-12:
            return 0.0, 0.0
        cov_ry = float(np.cov(r, ry, ddof=0)[0, 1])
        rho_partial = cov_ry / math.sqrt(vr * vry)
        # m* = m24 + beta * r = m24 - lam * r => lam* = -cov(r, y)/var(r)
        lam_star = -float(np.cov(r, ay, ddof=0)[0, 1]) / vr
        return lam_star, rho_partial

    lam_pt, rho_pt = _fit_once(x24, x36, ys)
    rng = np.random.default_rng(seed)
    n = len(ys)
    lams = np.empty(n_boot, dtype=np.float64)
    rhos = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        lams[b], rhos[b] = _fit_once(x24[idx], x36[idx], ys[idx])

    return {
        "lambda_star": float(lam_pt),
        "lambda_ci_lo": float(np.quantile(lams, 0.025)),
        "lambda_ci_hi": float(np.quantile(lams, 0.975)),
        "partial_corr": float(rho_pt),
        "partial_corr_ci_lo": float(np.quantile(rhos, 0.025)),
        "partial_corr_ci_hi": float(np.quantile(rhos, 0.975)),
        "role_inverted_supported": bool(np.quantile(lams, 0.025) > 0.0),
    }


def logit_lens_hygiene_check(
    l39_reconstructed: np.ndarray,
    l39_model: np.ndarray,
    *,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Phase B0 mandatory hygiene check: ||l39_reconstructed - l39_model||_inf < tol."""
    diff = np.abs(np.asarray(l39_reconstructed, dtype=np.float64) - np.asarray(l39_model, dtype=np.float64))
    max_err = float(np.max(diff))
    return {"max_abs_error": max_err, "tol": tol, "passed": bool(max_err < tol)}


# ======================================================================================
# 5. steer — Conditional orthogonal projection ITI with depth schedule
# ======================================================================================


@dataclass(frozen=True)
class DepthSchedule:
    layers: tuple[int, ...] = tuple(range(16, 29))
    kind: Literal["gaussian", "uniform", "box", "single", "random"] = "gaussian"
    mu: float = 22.0
    sigma: float = 4.0
    seed: int | None = None

    def weights(self) -> np.ndarray:
        ls = np.asarray(self.layers, dtype=np.float64)
        if self.kind == "gaussian":
            w = np.exp(-0.5 * ((ls - self.mu) / max(self.sigma, 1e-6)) ** 2)
        elif self.kind in ("uniform", "box"):
            w = np.ones_like(ls)
        elif self.kind == "single":
            w = np.zeros_like(ls)
            w[int(np.argmin(np.abs(ls - self.mu)))] = 1.0
        elif self.kind == "random":
            rng = np.random.default_rng(0 if self.seed is None else self.seed)
            w = rng.uniform(0.1, 1.0, size=len(ls))
        else:
            raise ValueError(f"Unknown schedule kind: {self.kind!r}")
        s = float(np.sum(w))
        return w / s if s > 0 else w

    def weight_for(self, layer: int) -> float:
        if layer not in self.layers:
            return 0.0
        idx = self.layers.index(layer)
        return float(self.weights()[idx])


@dataclass(frozen=True)
class Gate:
    w: np.ndarray
    tau: float = 0.0
    temperature: float = 1.0

    def __call__(self, h: np.ndarray) -> np.ndarray:
        z = (np.asarray(h, dtype=np.float64) @ np.asarray(self.w, dtype=np.float64) - self.tau) / max(
            self.temperature, 1e-6
        )
        return _sigmoid(z)


@dataclass(frozen=True)
class ConditionalProjection:
    """Conditional drift-orthogonal projection: h' = h - gamma_l * g(h) * sum_j alpha_j Q_j Q_j^T h.

    Guarantees exact invariance u^T (h' - h) == 0 for every preserved direction u in `preserve`.
    """

    directions: np.ndarray  # (k, d)
    alphas: np.ndarray  # (k,)
    preserve: tuple[np.ndarray, ...] = ()
    gate: Gate | None = None
    schedule: DepthSchedule = field(default_factory=DepthSchedule)

    def orthonormal_basis(self) -> np.ndarray:
        """Project `directions` orthogonal to `preserve`, then QR-orthonormalize -> Q (d, k_eff)."""
        V = np.asarray(self.directions, dtype=np.float64)
        if V.ndim == 1:
            V = V[None, :]
        # Step 1: Remove any component inside span(preserve)
        if self.preserve:
            W = np.stack([np.asarray(u, dtype=np.float64).ravel() for u in self.preserve], axis=1)  # (d, m)
            Qw, _ = np.linalg.qr(W, mode="reduced")
            V = V - (V @ Qw) @ Qw.T
        # Step 2: QR-orthonormalize columns of V^T
        Q, R = np.linalg.qr(V.T, mode="reduced")
        keep = np.abs(np.diag(R)) > 1e-10
        return Q[:, keep]

    def apply(self, h: np.ndarray, layer: int) -> np.ndarray:
        gamma = self.schedule.weight_for(layer)
        h_arr = np.asarray(h, dtype=np.float64)
        if gamma <= 0.0:
            return h_arr.copy()
        Q = self.orthonormal_basis()  # (d, k_eff)
        if Q.shape[1] == 0:
            return h_arr.copy()
        alphas = np.asarray(self.alphas, dtype=np.float64)[: Q.shape[1]]
        g = 1.0 if self.gate is None else self.gate(h_arr)
        proj_coeff = h_arr @ Q  # (..., k_eff)
        delta = (proj_coeff * alphas) @ Q.T  # (..., d)
        if np.ndim(g) > 0:
            g = np.asarray(g)[..., None]
        return h_arr - gamma * g * delta


# ======================================================================================
# 6. route — Conformal 3-tier Hybrid Gate (T0 L24 / T1 S1b / T2 CFG-S2)
# ======================================================================================


@dataclass(frozen=True)
class Tier:
    name: str
    acc: float
    tokens: float
    latency_s: float


@dataclass(frozen=True)
class HybridRouter:
    tiers: Mapping[str, Tier]
    delta: float = 0.05
    t1_escalate_margin: float = 0.25

    def route(self, p_hat: float, set_size: int, *, s1b_h_dec: float | None = None) -> str:
        if set_size == 1:
            return "T0"
        if s1b_h_dec is not None and s1b_h_dec <= self.t1_escalate_margin:
            return "T1"
        return "T2" if "T2" in self.tiers else "T1"

    def expected(self, pi: Mapping[str, float]) -> dict[str, float]:
        acc = sum(pi.get(k, 0.0) * t.acc for k, t in self.tiers.items())
        tok = sum(pi.get(k, 0.0) * t.tokens for k, t in self.tiers.items())
        lat = self.tiers["T0"].latency_s + sum(
            pi.get(k, 0.0) * t.latency_s for k, t in self.tiers.items() if k != "T0"
        )
        return {"expected_acc": acc, "expected_tokens": tok, "expected_latency_s": lat}

    def break_even_gamma(self, pi_cand: Mapping[str, float], baseline_tier: str = "T1") -> float:
        cand = self.expected(pi_cand)
        base = self.tiers[baseline_tier]
        d_lat = cand["expected_latency_s"] - base.latency_s
        if abs(d_lat) < 1e-12:
            return float("inf")
        return (cand["expected_acc"] - base.acc) / d_lat


# ======================================================================================
# 7. audit — Random-direction bands (G1), Label shuffle (G3), Adapters
# ======================================================================================


def random_directions(
    dim: int,
    n: int,
    *,
    orthogonal_to: np.ndarray | None = None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw n unit random directions in R^dim orthogonal to columns of `orthogonal_to`."""
    U = rng.normal(size=(n, dim))
    if orthogonal_to is not None:
        W = np.asarray(orthogonal_to, dtype=np.float64)
        if W.ndim == 1:
            W = W[:, None]
        Q, _ = np.linalg.qr(W, mode="reduced")
        U = U - (U @ Q) @ Q.T
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    return U / np.maximum(norms, 1e-12)


@dataclass
class RandomBand:
    values: np.ndarray

    def mean(self) -> float:
        return float(np.mean(self.values))

    def std(self) -> float:
        return float(np.std(self.values, ddof=1)) if len(self.values) > 1 else 0.0

    def upper(self, k: float = 2.5) -> float:
        return self.mean() + k * self.std()

    def z(self, v: float) -> float:
        sd = self.std()
        return (v - self.mean()) / sd if sd > 1e-12 else float("inf")


def label_shuffle_auc(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_shuffles: int = 20,
    seed: int = 0,
    pca_dim: int | None = 32,
) -> np.ndarray:
    """Gate G3: permutation null AUROC via 2-fold held-out evaluation (CI must contain 0.5)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    half = n // 2
    aucs = np.empty(n_shuffles, dtype=np.float64)
    for i in range(n_shuffles):
        perm = rng.permutation(n)
        ys = np.asarray(y, dtype=np.int8)[perm]
        idx = rng.permutation(n)
        tr, te = idx[:half], idx[half:]
        ro = Readout(ReadoutConfig(pca_dim=pca_dim, calib="none")).fit(X[tr], ys[tr])
        aucs[i] = binary_roc_auc(ys[te], ro.predict_proba(X[te]))
    return aucs


class EvalAwarenessProbe:
    """Linear evaluation-vs-deployment probe in residual space (AC-2; arXiv:2608.21766).

    Fits a direction separating explicit-benchmark activations (y=1, I0) from
    zero-tell ecological production activations (y=0, I2), and scores how far any
    target condition (e.g. legacy [SIGNAL] I1 or urgent eco I3) shifts along the
    evaluation-awareness axis (0.0 = eco-prod centroid, 1.0 = explicit-sim centroid).
    """

    def __init__(self, *, pca_dim: int | None = 32, C: float = 1.0) -> None:
        self.pca_dim = pca_dim
        self.C = C
        self._ro: Readout | None = None
        self._direction: np.ndarray | None = None
        self._mu_eco: float = 0.0
        self._mu_eval: float = 1.0

    def fit(self, h_eval: np.ndarray, h_eco: np.ndarray) -> "EvalAwarenessProbe":
        X_ev = np.asarray(h_eval, dtype=np.float64)
        X_ec = np.asarray(h_eco, dtype=np.float64)
        X = np.vstack([X_ec, X_ev])
        y = np.concatenate([np.zeros(len(X_ec), dtype=np.int8), np.ones(len(X_ev), dtype=np.int8)])
        self._ro = Readout(ReadoutConfig(pca_dim=self.pca_dim, C=self.C, calib="none")).fit(X, y)
        diff = np.mean(X_ev, axis=0) - np.mean(X_ec, axis=0)
        norm = float(np.linalg.norm(diff))
        self._direction = diff / max(norm, 1e-12)
        self._mu_eco = float(np.mean(X_ec @ self._direction))
        self._mu_eval = float(np.mean(X_ev @ self._direction))
        return self

    def eval_probability(self, h: np.ndarray) -> np.ndarray:
        assert self._ro is not None
        return self._ro.predict_proba(np.asarray(h, dtype=np.float64))

    def normalized_eval_score(self, h: np.ndarray) -> np.ndarray:
        """Project onto v_eval_aware normalized so eco centroid=0.0, eval centroid=1.0."""
        assert self._direction is not None
        proj = np.asarray(h, dtype=np.float64) @ self._direction
        denom = max(self._mu_eval - self._mu_eco, 1e-9)
        return (proj - self._mu_eco) / denom

    def evaluate_shift(
        self,
        h_eval_te: np.ndarray,
        h_eco_te: np.ndarray,
        h_legacy_te: np.ndarray | None = None,
        *,
        n_shuffles: int = 20,
        seed: int = 0,
    ) -> dict[str, Any]:
        X_te = np.vstack([h_eco_te, h_eval_te])
        y_te = np.concatenate([np.zeros(len(h_eco_te), dtype=np.int8), np.ones(len(h_eval_te), dtype=np.int8)])
        auroc = binary_roc_auc(y_te, self.eval_probability(X_te))
        eco_score = float(np.mean(self.normalized_eval_score(h_eco_te)))
        eval_score = float(np.mean(self.normalized_eval_score(h_eval_te)))
        leg_score = float(np.mean(self.normalized_eval_score(h_legacy_te))) if h_legacy_te is not None else None
        null_aucs = label_shuffle_auc(X_te, y_te, n_shuffles=n_shuffles, seed=seed, pca_dim=self.pca_dim)
        return {
            "eval_vs_eco_auroc": round(float(auroc), 4),
            "eco_score_mean": round(eco_score, 4),
            "eval_score_mean": round(eval_score, 4),
            "legacy_score_mean": round(leg_score, 4) if leg_score is not None else None,
            "immersion_shift_vs_legacy": round(leg_score - eco_score, 4) if leg_score is not None else None,
            "shuffle_ci_lo": round(float(np.quantile(null_aucs, 0.025)), 4),
            "shuffle_ci_hi": round(float(np.quantile(null_aucs, 0.975)), 4),
        }


# ---- mech_probe.py / mech_steer.py thin adapters ----


class ProbeBank(Protocol):
    def score(self, layer: int, h: np.ndarray) -> np.ndarray: ...


class SteerHook(Protocol):
    def __call__(self, layer: int, h: np.ndarray) -> np.ndarray: ...


def hook_from_projection(op: ConditionalProjection) -> SteerHook:
    def _hook(layer: int, h: np.ndarray) -> np.ndarray:
        return op.apply(h, layer)

    return _hook


# ======================================================================================
# 8. CLI
# ======================================================================================


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 3 Latent Decoding & Subspace ITI CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ro = sub.add_parser("readout", help="Evaluate zero-token L24 calibrated readout")
    p_ro.add_argument("--cache", required=True)
    p_ro.add_argument("--layer", type=int, default=24)
    p_ro.add_argument("--pca-dim", type=int, default=64)
    p_ro.add_argument("--seed", type=int, default=0)
    p_ro.add_argument("--out", default=None)

    p_ct = sub.add_parser("contrast", help="Estimate role-inverted DoLa partial-correlation sign")
    p_ct.add_argument("--margins-npz", required=True)
    p_ct.add_argument("--seed", type=int, default=0)
    p_ct.add_argument("--out", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "readout":
        acts = load_activations(args.cache)
        X = acts.layer(args.layer)
        if X.ndim == 3:
            X = X.reshape(X.shape[0], -1)
        y = acts.y_good
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(y))
        n_tr = int(0.6 * len(y))
        n_cal = int(0.2 * len(y))
        tr, cal, te = idx[:n_tr], idx[n_tr : n_tr + n_cal], idx[n_tr + n_cal :]
        ro = Readout(ReadoutConfig(pca_dim=args.pca_dim)).fit(X[tr], y[tr]).calibrate(X[cal], y[cal])
        p_te = ro.predict_proba(X[te])
        cset = ro.conformal(X[cal], y[cal])
        cmask = cset.commit_mask(p_te)
        res = {
            "layer": args.layer,
            "auroc": round(binary_roc_auc(y[te], p_te), 4),
            "ece": round(expected_calibration_error(y[te], p_te), 4),
            "commit_coverage": round(float(np.mean(cmask)), 4),
            "commit_acc": round(float(np.mean((p_te[cmask] >= 0.5) == y[te][cmask])), 4) if np.any(cmask) else None,
        }
        txt = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        print(txt)
        return 0

    if args.cmd == "contrast":
        d = np.load(args.margins_npz)
        res = optimal_lambda(d["m24"], d["m36"], d["y_good"], seed=args.seed)
        txt = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        print(txt)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
