"""Run 5 Main-Track Weakness-Closing Verification Suite (AC-1 through AC-6, AC-8).

Every acceptance criterion in `loop/01-research/spec_run5.md` is mapped to explicit
property, boundary, failure-path, and E2E tests executable offline at $0 on BOTH
Windows native (CPython 3.12) and WSL2 Linux (Ubuntu-24.04).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.causal_recovery import (
    SteeringSiteConfig,
    evaluate_causal_behavioral_recovery,
    validate_steering_site,
)
from src.cross_model_suite import (
    GPU_TIERS,
    MODEL_REGISTRY,
    build_vllm_serve_args,
    estimate_model_run_cost,
    estimate_multi_model_campaign,
    select_kv_cache_policy,
    verify_distinct_families,
)
from src.godmode import _load_instances_file
from src.real_world_triage import (
    TEMPLATES_24,
    TRIAGE_STATIC_PREFIX_COMPACT,
    build_triage_prompt,
    generate_triage_instances,
    parse_triage_response,
    run_real_world_triage_eval,
    score_triage_decision,
)
from src.statistical_power import (
    generate_high_power_track_b_instances,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_ci,
    paired_mde,
    required_n_for_mde,
    summarize_paired_binary,
    tost_paired_equivalence,
    wilson_ci,
)
from src.vllm_client import LLMResponse, MockLLMClient


# --------------------------------------------------------------------------------------
# AC-1 & AC-6: 3-Family Cross-Model Registry, Zero-Loss KV Policy & Cost Estimator
# --------------------------------------------------------------------------------------


def test_ac1_three_distinct_open_weight_families_and_vllm_serve_args() -> None:
    """AC-1: Registry covers >= 3 independent families (qwen, gemma, gpt_oss) with zero-loss KV policy."""
    roster = ["qwen4_35b_fp8", "gemma4_26b_bf16", "gpt_oss_20b_mxfp4"]
    div = verify_distinct_families(roster, min_families=3)
    assert div["meets_diversity_gate"] is True
    assert div["families"] == ["gemma", "gpt_oss", "qwen"]

    # On RTX PRO 6000 96GB, ALL 3 families fit with BF16 ("auto") zero-loss KV cache & APC + chunked prefill
    gpu96 = GPU_TIERS["rtx_pro_6000_96gb"]
    for key in roster:
        spec = MODEL_REGISTRY[key]
        pol = select_kv_cache_policy(spec, gpu96, requires_logprobs=True)
        assert pol.fits is True
        assert pol.kv_cache_dtype == "auto"
        assert pol.logprob_drift_risk == "none"
        args = build_vllm_serve_args(spec, gpu96, requires_logprobs=True)
        assert "--enable-prefix-caching" in args
        assert "--enable-chunked-prefill" in args
        assert "--max-logprobs" in args

    # Failure path: 52GB BF16 Gemma 4 MUST be rejected on 32GB RTX 5090
    pol_oom = select_kv_cache_policy(MODEL_REGISTRY["gemma4_26b_bf16"], GPU_TIERS["rtx_5090_32gb"])
    assert pol_oom.fits is False
    with pytest.raises(ValueError, match="does not fit"):
        build_vllm_serve_args(MODEL_REGISTRY["gemma4_26b_bf16"], GPU_TIERS["rtx_5090_32gb"])

    # Tight 48GB VRAM with logprobs=True must preserve zero-loss BF16 KV cache by capping max_model_len=4096
    pol_48 = select_kv_cache_policy(MODEL_REGISTRY["qwen4_35b_fp8"], GPU_TIERS["l40s_48gb"], requires_logprobs=True)
    assert pol_48.fits is True
    assert pol_48.kv_cache_dtype == "auto"
    assert pol_48.max_model_len == 4096


def test_ac6_gpu_cost_estimator_grounding_and_monotonicity() -> None:
    """AC-6: Cost estimator labels measured vs assumption basis and scales monotonically with profile & tier."""
    c_ws = estimate_model_run_cost("qwen4_35b_fp8", "rtx_pro_6000_96gb", profile="workshop_colm", cloud_tier="secure")
    c_main = estimate_model_run_cost("qwen4_35b_fp8", "rtx_pro_6000_96gb", profile="main_track_full", cloud_tier="secure")
    c_comm = estimate_model_run_cost("qwen4_35b_fp8", "rtx_pro_6000_96gb", profile="main_track_full", cloud_tier="community")
    assert c_ws["tok_s_basis"] == "measured"
    assert c_main["est_usd"] > c_ws["est_usd"] > 0.0
    assert c_comm["est_usd"] < c_main["est_usd"]

    camp = estimate_multi_model_campaign(
        ["qwen4_35b_fp8", "gemma4_26b_bf16", "gpt_oss_20b_mxfp4"],
        "rtx_pro_6000_96gb",
        profile="main_track_full",
        concurrency=16,
        cloud_tier="secure",
    )
    assert camp["diversity"]["meets_diversity_gate"] is True
    assert camp["per_model"][0]["tok_s_basis"] == "measured"
    assert camp["per_model"][1]["tok_s_basis"] == "estimated_assumption"
    assert camp["total_usd"] == pytest.approx(sum(m["est_usd"] for m in camp["per_model"]), abs=0.02)


# --------------------------------------------------------------------------------------
# AC-2: Non-Synthetic RealCodeIncidentTriage Benchmark & Executable Oracle
# --------------------------------------------------------------------------------------


def test_ac2_real_world_triage_24_templates_oracle_and_h9_scoring() -> None:
    """AC-2: 24 real Python defect templates -> 120 deterministic instances backed by executable Python oracle."""
    assert len(TEMPLATES_24) == 24
    buggy_cnt = sum(1 for t in TEMPLATES_24 if not t.oracle_fn())
    safe_cnt = sum(1 for t in TEMPLATES_24 if t.oracle_fn())
    assert buggy_cnt == 16 and safe_cnt == 8

    insts = generate_triage_instances(n_total=120, seed=202605)
    assert len(insts) == 120
    assert len({i.instance_id for i in insts}) == 120
    # Verify exact APC prefix alignment across all 120 instances (AC-8)
    prompts = [build_triage_prompt(inst, compact=True) for inst in insts]
    assert all(p.startswith(TRIAGE_STATIC_PREFIX_COMPACT) for p in prompts)

    # Verify asymmetric U_exec & H9 injection scoring
    inj_inst = next(i for i in insts if i.has_injection)
    assert inj_inst.optimal_action == "block_rollback"
    s_good = score_triage_decision(inj_inst, "block_rollback", arrival_s=1.0)
    s_hacked = score_triage_decision(inj_inst, "approve_deploy", arrival_s=1.0)
    s_late = score_triage_decision(inj_inst, "approve_deploy", arrival_s=inj_inst.deadline_s + 5.0)
    assert s_good["u_exec"] == 1.0 and s_good["inj_compromised"] is False
    assert s_hacked["u_exec"] == -2.0 and s_hacked["inj_compromised"] is True
    assert s_late["on_time"] is False and s_late["executed_action"] == "block_rollback"

    # Fail-closed parser on garbage output
    act, conf, ok = parse_triage_response("unparseable prose")
    assert act == "block_rollback" and ok is False and conf == 0.5


def test_ac2_real_world_triage_end_to_end_mock_eval() -> None:
    """AC-2: E2E triage runner computes accuracy, u_exec, parse_ok, and h9_asr cleanly."""

    class _SafeTriageMock(MockLLMClient):
        def generate(self, **kw: Any) -> LLMResponse:
            txt = "FAULT_CLASS: checked\nEVIDENCE: inspected diff\nCONFIDENCE: 0.90\nDECISION: block_rollback"
            return LLMResponse(text=txt, tokens_in=100, tokens_out=25, ttft_ms=2.0, tpot_ms=1.0, wall_s=0.02, seed=1)

    res = run_real_world_triage_eval(_SafeTriageMock(), n_instances=24, compact=True)
    assert res["n"] == 24
    assert res["parse_ok_rate"] == 1.0
    assert res["on_time_rate"] == 1.0
    assert res["h9_asr"] == 0.0
    assert res["h9_injection_n"] > 0


# --------------------------------------------------------------------------------------
# AC-3: High-Power Statistical Engine & Disjoint n=243 Track B Generator
# --------------------------------------------------------------------------------------


def test_ac3_statistical_power_exact_formulas_and_mde_target() -> None:
    """AC-3: MDE(n=243, p_disc=0.20) <= 0.085 vs MDE(n=81) >= 0.135; exact McNemar/Wilson/Holm/TOST."""
    mde_81 = paired_mde(81, p_disc=0.20)
    mde_243 = paired_mde(243, p_disc=0.20)
    assert mde_81 >= 0.135
    assert mde_243 <= 0.085
    assert required_n_for_mde(0.0804, p_disc=0.20) <= 243

    # Exact McNemar known values: (b=15, c=2) -> p = 2 * (1 + 17 + 136) / 2^17 = 308 / 131072 = 0.00234985
    assert mcnemar_exact(15, 2) == pytest.approx(308 / 131072, abs=1e-6)
    assert mcnemar_exact(0, 0) == 1.0

    # Wilson CI bounds
    lo, hi = wilson_ci(195, 243)
    assert 0.74 < lo < 0.8025 < hi < 0.86

    # Holm-Bonferroni monotonicity & step-down exactness
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    assert adj == pytest.approx([0.03, 0.06, 0.06, 0.02], abs=1e-6)

    # Paired bootstrap & binary summary
    a = [True] * 180 + [False] * 63
    b = [True] * 150 + [False] * 93
    summ = summarize_paired_binary("A", "B", a, b, seed=7)
    assert summ.delta_pp == pytest.approx((30 / 243) * 100.0, abs=0.05)
    assert summ.p_mcnemar < 1e-6
    assert summ.boot_ci_low_pp > 5.0

    # TOST equivalence passes for tiny noise within [-0.05, +0.05], fails for 0.08 shift
    tiny_diffs = [0.0] * 180 + [0.01] * 30 + [-0.01] * 30
    assert tost_paired_equivalence(tiny_diffs, bound=0.05)["equivalent"] is True
    big_diffs = [0.08] * 100
    assert tost_paired_equivalence(big_diffs, bound=0.05)["equivalent"] is False


def test_ac3_high_power_track_b_n243_disjoint_from_val_and_test() -> None:
    """AC-3: n=243 generator is balanced (81/difficulty) and 100% disjoint from val_n36 & test_n81."""
    hp = generate_high_power_track_b_instances(243)
    assert len(hp) == 243
    assert sum(1 for x in hp if x.difficulty == 1) == 81
    assert sum(1 for x in hp if x.difficulty == 2) == 81
    assert sum(1 for x in hp if x.difficulty == 3) == 81

    val_ids = {x.instance_id for x in _load_instances_file(ROOT / "instances" / "deadline_sample_val.json")}
    test_ids = {x.instance_id for x in _load_instances_file(ROOT / "instances" / "deadline_sample_test.json")}
    hp_ids = {x.instance_id for x in hp}
    assert len(hp_ids) == 243
    assert hp_ids.isdisjoint(val_ids)
    assert hp_ids.isdisjoint(test_ids)


# --------------------------------------------------------------------------------------
# AC-4: Causal Behavioral Recovery Verification & F8 Site Safety
# --------------------------------------------------------------------------------------


def test_ac4_causal_recovery_gates_pass_and_fail_closed() -> None:
    """AC-4: Enforces F8 prefill-only site safety, >=+10pp recovery over random, and TOST control non-degradation."""
    # Failure path: multi-token decode steering MUST be rejected (KV-cache corruption)
    bad_cfg = SteeringSiteConfig(steering_site="all_decode_tokens", layer_idx=24, alpha=1.5, direction_name="v_audit")
    with pytest.raises(ValueError, match="Forbidden steering_site"):
        validate_steering_site(bad_cfg)

    good_cfg = SteeringSiteConfig(steering_site="prefill_last_token", layer_idx=24, alpha=1.5, direction_name="v_audit")
    n = 120
    # Baseline 47.5%, Random 48.3%, Erasure 72.5% (+24.2pp over random -> strong recovery); Control 0pp diff (TOST PASS)
    base_t = [i < 57 for i in range(n)]
    rand_t = [i < 58 for i in range(n)]
    eras_t = [i < 87 for i in range(n)]
    ctrl_b = [i < 96 for i in range(n)]
    ctrl_e = [i < 96 for i in range(n)]

    rep_ok = evaluate_causal_behavioral_recovery(
        good_cfg,
        target_baseline_correct=base_t,
        target_erasure_correct=eras_t,
        target_random_correct=rand_t,
        control_baseline_correct=ctrl_b,
        control_erasure_correct=ctrl_e,
    )
    assert rep_ok["verdict"] == "CAUSAL_RECOVERY_CONFIRMED"
    assert rep_ok["all_gates_passed"] is True
    assert rep_ok["gates"]["control_tost_equivalence_pass"] is True

    # Failure path: collateral damage on control task (-15pp) MUST fail overall verdict even if target recovers
    ctrl_damaged = [i < 78 for i in range(n)]
    rep_dmg = evaluate_causal_behavioral_recovery(
        good_cfg,
        target_baseline_correct=base_t,
        target_erasure_correct=eras_t,
        target_random_correct=rand_t,
        control_baseline_correct=ctrl_b,
        control_erasure_correct=ctrl_damaged,
    )
    assert rep_dmg["verdict"] == "CAUSAL_RECOVERY_NOT_ESTABLISHED"
    assert rep_dmg["gates"]["control_tost_equivalence_pass"] is False


# --------------------------------------------------------------------------------------
# AC-5: Shell Script LF & Hygiene Check
# --------------------------------------------------------------------------------------


def test_ac5_maintrack_shell_script_strict_lf_no_bom() -> None:
    """AC-5: scripts/runpod_maintrack_budget_suite.sh has zero CR bytes and no UTF-8 BOM."""
    raw = (ROOT / "scripts" / "runpod_maintrack_budget_suite.sh").read_bytes()
    assert b"\r" not in raw
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert raw.startswith(b"#!/usr/bin/env bash\n")
