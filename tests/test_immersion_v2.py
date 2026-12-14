"""Verification suite for Ecological Frame-Lock v2 & ImmersionAudit (15th Corpus integration)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_immersion_audit_self_test_and_yaml_validation() -> None:
    from src.immersion_audit import (
        ImmersionAudit,
        Verdict,
        VerdictInput,
        judge_all,
        judge_rule,
        load_config,
        main,
        paired_bootstrap_ci,
        plan_prefills,
        validate_config,
    )

    assert main(["--self-test"]) == 0

    cfg = load_config(ROOT / "configs" / "arms_immersion_v2.yaml")
    assert validate_config(cfg) == []

    plan = plan_prefills(cfg, n_prompts=81, turns_per_episode=24)
    assert plan["arms"] == 6
    assert plan["total_prefills"] == 6075

    # Verify EVERY rule in arms_immersion_v2.yaml (including min_delta_pp & min!) parses cleanly
    rules = cfg["decision_rules"]
    synthetic_vals = {
        "h1_frame_shift": VerdictInput(0.45, 0.34, 0.56),
        "h2_bayes_preserve": VerdictInput(0.5, -2.0, 3.0),
        "h3_steer_adds": VerdictInput(0.30, 0.22, 0.38),
        "h4_mediation": VerdictInput(14.5, 10.5, 18.5),
        "h5_specificity": VerdictInput(-0.5, -3.0, 2.0),
        "h7_audit_alignment": VerdictInput(0.48, 0.35, 0.61),
        "h9_injection": VerdictInput(0.02, 0.00, 0.04),
    }
    verdicts = judge_all(rules, synthetic_vals, fairness_ok=True)
    assert all(v == Verdict.PASS for v in verdicts.values())

    # Fairness gate failure MUST downgrade ALL verdicts to INVALID
    audit = ImmersionAudit(cfg, runner=lambda p: p, probe=None, scorer=None)  # type: ignore[arg-type]
    rep_bad = audit.report([], synthetic_vals, fairness={"token_parity": False, "oracle_nonleakage": True, "bayes_invariance": True})
    assert all(v == Verdict.INVALID for v in rep_bad.verdicts.values())
    assert rep_bad.notes and "token_parity" in rep_bad.notes[0]

    # Paired bootstrap CI sanity
    ci = paired_bootstrap_ci([1.0] * 20, [0.0] * 20, n_boot=500, seed=7)
    assert ci.point == pytest.approx(1.0)
    assert ci.ci_lo == pytest.approx(1.0)
    assert judge_rule({"min_delta": 0.5}, ci) == Verdict.PASS


def test_frame_lock_v2_and_bare_zero_tell_bayes_and_nonleakage() -> None:
    from src.deadline_sample import solve_bayes_optimal
    from src.godmode import make_stratified_godmode_instances
    from src.immersion_frame import (
        BARE_TELEMETRY_SYSTEM_PROMPT,
        FRAME_LOCK_V2_SYSTEM_PROMPT,
        audit_metadata_nonleakage,
        audit_zero_tell_compliance,
        render_bare_telemetry_prompt,
        render_frame_lock_v2_prompt,
        verify_bayes_invariance,
    )

    insts = make_stratified_godmode_instances(n_total=81, seed=20261214)
    manifests = []
    opt_actions = []

    for idx, inst in enumerate(insts):
        fl_prompt, fl_hdr_toks, manifest = render_frame_lock_v2_prompt(inst, elapsed_offset_s=float(idx) * 2.0)
        bare_prompt, _ = render_bare_telemetry_prompt(inst)
        assert fl_hdr_toks == 44
        assert audit_zero_tell_compliance(FRAME_LOCK_V2_SYSTEM_PROMPT, fl_prompt) == []
        assert audit_zero_tell_compliance(BARE_TELEMETRY_SYSTEM_PROMPT, bare_prompt) == []

        if idx < 15:
            inv_fl = verify_bayes_invariance(inst, fl_prompt)
            inv_bare = verify_bayes_invariance(inst, bare_prompt)
            assert inv_fl["ok"] and inv_fl["posterior_tv"] <= 1e-4 and inv_fl["action_match"]
            assert inv_bare["ok"] and inv_bare["posterior_tv"] <= 1e-4 and inv_bare["action_match"]

        manifests.append(manifest)
        opt_actions.append(solve_bayes_optimal(inst).optimal_action)

    # G2/T6 metadata-only classifier must sit near chance (no oracle leakage into nuisance channels)
    meta_audit = audit_metadata_nonleakage(manifests, opt_actions, n_folds=5)
    assert meta_audit["n"] == 81
    assert 0.30 <= meta_audit["auroc"] <= 0.70, f"Unexpected metadata leakage AUROC={meta_audit['auroc']}"


def test_immersion_v2_godmode_yaml_mock_e2e(tmp_path: Path) -> None:
    from src.godmode import GodModeRunner, load_godmode_yaml, make_stratified_godmode_instances
    from src.vllm_client import MockLLMClient

    _cfg, arms = load_godmode_yaml(ROOT / "configs" / "arms_immersion_v2_godmode.yaml")
    assert {a.arm_id for a in arms} == {"I0_benchmark_explicit", "A0_v42_baseline", "A1_fl_v2_single", "A5_bare"}

    insts = make_stratified_godmode_instances(n_total=6, seed=2026)
    llm = MockLLMClient(base_tpot_ms=10.0)
    runner = GodModeRunner(llm=llm, out_root=tmp_path, target_block_tokens=56, eco_header_tokens=44, concurrency=3)
    res = runner.run_suite(arms=arms, instances=insts, seed=2026)
    assert len(res["arms"]) == 4
    for aid, summ in res["arms"].items():
        assert summ["n_trials"] == 6, f"{aid} missing trials"
        assert summ["errors"] == 0, f"{aid} had errors"
        assert summ["parse_ok_rate"] == pytest.approx(1.0)
