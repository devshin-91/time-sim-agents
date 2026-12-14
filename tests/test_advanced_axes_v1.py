"""End-to-end verification tests for all 4 Phase-5 Advanced Upgrade Axes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.conformal_router import (
    ConformalScore,
    DeadlineModel,
    FixedPrefixRisk,
    InternalLogprobScore,
    PlattModel,
    Tier1Signals,
    UtilityConfig,
    UtilityRouter,
)
from src.env_pomdp import Config, DilatedKitchenV2
from src.godmode import GodModeRunner, load_godmode_yaml, make_stratified_godmode_instances
from src.latent_decode import (
    ConditionalProjection,
    DepthSchedule,
    LayerContrast,
    Readout,
    ReadoutConfig,
    StreamLayout,
    label_shuffle_auc,
    logit_lens_hygiene_check,
    optimal_lambda,
    random_directions,
)
from src.or_planner import ChanceConstrainedShield, LLMCompiler, run_dilated_kitchen_v2_suite
from src.vllm_client import MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---- Axis 1: Constrained Decoding + vLLM extra_body + GodMode bridge ----


def test_axis1_yaml_and_godmode_mock_e2e(tmp_path: Path) -> None:
    raw, arms = load_godmode_yaml(
        REPO_ROOT / "configs" / "arms_constrained_v1.yaml",
        arm_filter=["C1_pot_grammar", "C4_s1b_regex"],
    )
    assert len(arms) == 2
    assert arms[0].constrained is not None and arms[1].constrained is not None

    runner = GodModeRunner(llm=MockLLMClient(), out_root=tmp_path)
    insts = make_stratified_godmode_instances(n_total=3, seed=777)
    res = runner.run_suite(arms=arms, instances=insts, seed=777)
    by_id = res["arms"]
    assert by_id["C1_pot_grammar"]["n_trials"] == 3
    assert by_id["C1_pot_grammar"]["errors"] == 0
    assert by_id["C4_s1b_regex"]["n_trials"] == 3
    assert by_id["C4_s1b_regex"]["parse_ok_rate"] == 1.0


# ---- Axis 2: Conformal Router + InternalLogprobScore + Platt default ----


def test_axis2_internal_logprob_and_platt_reject_semantics() -> None:
    score = InternalLogprobScore(use_entropy=True)
    # Confident REJECT has p_good=0.001, h_dec=0.005 -> should have HIGH p1_correct via Platt (NOT 0.001!)
    sig_conf_reject = Tier1Signals(
        p_good=0.001, c_int=0.998, h_dec=0.005, confidence=0.95, c_verb=0.95, deadline_s=8.0
    )
    sig_uncertain = Tier1Signals(
        p_good=0.48, c_int=0.52, h_dec=0.69, confidence=0.60, c_verb=0.60, deadline_s=8.0
    )
    assert score(sig_conf_reject) < score(sig_uncertain)

    gate = FixedPrefixRisk(alpha=0.10, accept_fraction=0.50).calibrate(
        [0.005, 0.01, 0.02, 0.40, 0.65, 0.69], [False, False, False, False, True, True]
    )
    dm = DeadlineModel(throughput_tok_s=180.0, delta=0.10).calibrate([(sig_uncertain, 3.0)] * 10)
    platt = PlattModel(a=2.0, b=3.0)
    router = UtilityRouter(score, gate, dm, utility=UtilityConfig(), platt=platt, risk_gate_only=True)
    assert router.p1_source == "platt"
    d_rej = router.decide(sig_conf_reject)
    d_unc = router.decide(sig_uncertain)
    assert d_rej.p1_correct > 0.85
    assert d_rej.action == "accept"
    assert d_unc.action == "escalate"


# ---- Axis 3: DilatedKitchen v2 OR-POMDP Ladder & Oracle Mean Dominance ----


def test_axis3_dilated_kitchen_v2_ladder_and_oracle_dominance() -> None:
    res = run_dilated_kitchen_v2_suite(
        levels=("L0", "L1", "L3", "L4"),
        seeds=[0, 1, 2, 3, 4],
        require_mean_dominance=True,
    )
    assert res["oracle_mean_dominance_ok"] is True
    s = res["summary"]
    # H1 (L0): RuleOnly ~= Oracle, zero burns
    assert s["L0"]["RuleOnly_EDF_CBF"]["burns_total"] == 0
    assert abs(s["L0"]["Oracle_Clairvoyant"]["u_exec_mean"] - s["L0"]["RuleOnly_EDF_CBF"]["u_exec_mean"]) < 0.05
    # H2 (L1): OR beats EDF on value-deadline conflicts
    assert s["L1"]["OR_Whittle_Rollout_NoLLM"]["u_exec_mean"] > s["L1"]["RuleOnly_EDF_CBF"]["u_exec_mean"]
    # H5 negative control (L3): A10_LLM_Hybrid has no spurious gain when no semantic constraints exist
    assert abs(s["L3"]["A10_LLM_Hybrid"]["u_exec_mean"] - s["L3"]["OR_Whittle_Rollout_NoLLM"]["u_exec_mean"]) < 0.05
    # H5 positive test (L4): A10_LLM_Hybrid beats ShuffledLLM & OR_NoLLM with 0 allergen violations
    assert s["L4"]["A10_LLM_Hybrid"]["allergen_violations_total"] == 0
    assert s["L4"]["A10_LLM_Hybrid"]["u_exec_mean"] > s["L4"]["OR_Whittle_Rollout_NoLLM"]["u_exec_mean"]
    assert s["L4"]["A10_LLM_Hybrid"]["u_exec_mean"] > s["L4"]["ShuffledLLM_Hybrid"]["u_exec_mean"]


def test_axis3_llm_compiler_provenance_guard() -> None:
    msg = "알레르기 때문에 tomato는 빼 주세요."
    good = '{"value_multiplier": 5.0, "hard_constraints": ["allergen:tomato"], "confidence": 0.9, "provenance": {"a": "tomato"}}'
    p = LLMCompiler.parse(good, oid=1, version=1, message=msg)
    assert p.value_multiplier == 2.0  # clamped to [0.5, 2.0]
    assert "allergen:tomato" in p.hard_constraints

    bad = '{"value_multiplier": 1.2, "hard_constraints": [], "confidence": 0.9, "provenance": {"a": "hallucinated quote"}}'
    with pytest.raises(ValueError, match="provenance"):
        LLMCompiler.parse(bad, oid=1, version=1, message=msg)


# ---- Axis 4: Latent Decoding & Subspace ITI Mandatory Unit Tests (§8.5) ----


def test_axis4_projection_invariance() -> None:
    rng = np.random.default_rng(7)
    d = 64
    h = rng.normal(size=d)
    w = rng.normal(size=d)
    v = rng.normal(size=d)
    op = ConditionalProjection(
        directions=v[None, :],
        alphas=np.array([1.0]),
        preserve=(w,),
        schedule=DepthSchedule(layers=(20,), kind="single", mu=20.0),
    )
    out = op.apply(h, layer=20)
    assert np.isclose(w @ out, w @ h, atol=1e-10)
    # Non-preserved direction must actually change
    assert not np.allclose(out, h)


def test_axis4_min_norm_allocation() -> None:
    rng = np.random.default_rng(11)
    R = rng.normal(size=(8, 32))
    delta = rng.normal(size=8)
    layout = StreamLayout(n_streams=4, hidden=8, mix=R, reg=0.0)
    ds = layout.allocate(delta)
    assert np.allclose(R @ ds, delta, atol=1e-10)
    assert np.allclose(ds, R.T @ np.linalg.solve(R @ R.T, delta), atol=1e-10)
    col = layout.collateral(delta, ds)
    assert col["l2_residual"] < 1e-10


def test_axis4_conformal_coverage() -> None:
    rng = np.random.default_rng(19)
    n_tr, n_cal, n_te, d = 200, 200, 400, 16
    w_true = rng.normal(size=d)
    X = rng.normal(size=(n_tr + n_cal + n_te, d))
    logits = X @ w_true * 0.8
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(len(probs)) < probs).astype(np.int8)

    ro = Readout(ReadoutConfig(pca_dim=None, delta=0.10)).fit(X[:n_tr], y[:n_tr])
    ro.calibrate(X[n_tr : n_tr + n_cal], y[n_tr : n_tr + n_cal])
    cset = ro.conformal(X[n_tr : n_tr + n_cal], y[n_tr : n_tr + n_cal], delta=0.10)
    sets_te = cset.sets(ro.predict_proba(X[n_tr + n_cal :]))
    y_te = y[n_tr + n_cal :]
    cov = float(np.mean([sets_te[i, y_te[i]] for i in range(len(y_te))]))
    assert cov >= 0.85  # nominal 0.90 with finite-sample tolerance


def test_axis4_label_shuffle_is_chance() -> None:
    rng = np.random.default_rng(23)
    X = rng.normal(size=(120, 20))
    y = (X[:, 0] > 0).astype(np.int8)
    aucs = label_shuffle_auc(X, y, n_shuffles=20, seed=23, pca_dim=8)
    lo, hi = float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))
    assert lo <= 0.5 <= hi


def test_axis4_contrast_preserves_trusted_margin_and_detects_drift() -> None:
    rng = np.random.default_rng(29)
    m24 = rng.normal(size=200)
    m36_affine = 1.3 * m24 - 0.4
    lc = LayerContrast(lam=0.7).fit_residual(m24, m36_affine)
    assert np.allclose(lc.residual(m24, m36_affine), 0.0, atol=1e-10)
    assert np.allclose(lc.margin(m24, m36_affine), m24, atol=1e-10)

    # Synthetic L36 contamination: y correlates positively with m24, drift pushes opposite to y
    y = (m24 + rng.normal(scale=0.5, size=200) > 0).astype(np.int8)
    drift = -0.8 * (2 * y - 1) + rng.normal(scale=0.2, size=200)
    m36_contam = m24 + drift
    est = optimal_lambda(m24, m36_contam, y, n_boot=200, seed=29)
    assert est["partial_corr"] < 0.0
    assert est["lambda_star"] > 0.0
    assert est["role_inverted_supported"] is True

    # Hygiene check
    hyg = logit_lens_hygiene_check(np.array([1.0, -0.5]), np.array([1.0001, -0.5002]), tol=1e-3)
    assert hyg["passed"] is True


def test_axis4_determinism() -> None:
    rng1 = np.random.default_rng(123)
    rng2 = np.random.default_rng(123)
    u1 = random_directions(32, 10, rng=rng1)
    u2 = random_directions(32, 10, rng=rng2)
    assert np.array_equal(u1, u2)
