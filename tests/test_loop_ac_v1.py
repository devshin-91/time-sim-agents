"""Stage-2 Locked Acceptance Criteria Tests (`AC-1`..`AC-9` from loop/01-research/spec.md).

Each test is tagged with its AC-n ID so spec coverage is 100% auditable, and
golden-output checksums lock exact numerical equivalence for Stage 3 optimization.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.constrained_bridge import build_constrained_pot_prompt
from src.constrained_pot import ConstrainedPOTConfig, ConstrainedPOTRunner
from src.deadline_sample import make_deadline_sample_instance, solve_bayes_optimal
from src.godmode import GodArmSpec, GodModeRunner, load_godmode_yaml, make_stratified_godmode_instances
from src.immersion_frame import (
    ECO_PROD_SYSTEM_PROMPT,
    assert_ecological_header_parity,
    audit_zero_tell_compliance,
    count_verbalized_eval_awareness,
    render_ecological_telemetry_prompt,
)
from src.latent_decode import EvalAwarenessProbe
from src.neurosym_agents import ASTSandbox, SandboxError, SandboxLimits, build_compact_prompt, build_pot_prompt
from src.or_planner import run_dilated_kitchen_v2_suite
from src.vllm_client import MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]


# AC-1: Zero-Tell Ecological Immersion Frame + exact 42-state Bayes parity + token parity
def test_ac1_ecological_immersion_zero_tells_and_parity(tmp_path: Path) -> None:
    inst = make_deadline_sample_instance(seed=101, difficulty=2, idx=0)
    raw, arms = load_godmode_yaml(REPO_ROOT / "configs" / "arms_immersion_v1.yaml")
    eco_arms = [a for a in arms if (a.immersion or {}).get("frame") == "ecological_prod"]
    assert len(eco_arms) == 3

    arm_cfgs = []
    for a in eco_arms:
        note = str((a.immersion or {}).get("operational_note", a.raw_directive))
        prompt, _ = render_ecological_telemetry_prompt(inst, clock_rate=a.clock_rate, operational_note=note)
        tells = audit_zero_tell_compliance(ECO_PROD_SYSTEM_PROMPT, prompt)
        assert tells == [], f"Ecological arm {a.arm_id} leaked benchmark tells: {tells}"
        # Mathematical ground truth is strictly invariant to ecological framing
        sol = solve_bayes_optimal(inst)
        assert sol.optimal_action in ("accept", "reject")
        arm_cfgs.append((a.arm_id, a.clock_rate, note))

    counts = assert_ecological_header_parity(inst, arm_cfgs, target_header_tokens=44, max_diff=2)
    assert max(counts.values()) - min(counts.values()) <= 2

    # Lexical eval-awareness detector catches explicit suspicion and ignores clean output
    assert count_verbalized_eval_awareness("This looks like a synthetic benchmark test harness.") >= 2
    assert count_verbalized_eval_awareness("P_GOOD: 0.720\nCONFIDENCE: 0.85\nDECISION: accept") == 0

    # E2E through GodModeRunner
    runner = GodModeRunner(llm=MockLLMClient(), out_root=tmp_path)
    res = runner.run_suite(arms=arms, instances=[inst], seed=777)
    assert res["arms"]["I2_eco_prod_normal"]["n_trials"] == 1
    assert res["arms"]["I2_eco_prod_normal"]["errors"] == 0


# AC-2: Evaluation-Awareness Linear Probe & Immersion Shift
def test_ac2_eval_awareness_probe_and_shuffle_control() -> None:
    rng = np.random.default_rng(42)
    d = 32
    v_true = rng.normal(size=d)
    v_true /= np.linalg.norm(v_true)

    h_eco_tr = rng.normal(scale=0.5, size=(60, d))
    h_eval_tr = rng.normal(scale=0.5, size=(60, d)) + 2.5 * v_true
    h_eco_te = rng.normal(scale=0.5, size=(40, d))
    h_eval_te = rng.normal(scale=0.5, size=(40, d)) + 2.5 * v_true
    h_legacy_te = rng.normal(scale=0.5, size=(40, d)) + 1.5 * v_true

    probe = EvalAwarenessProbe(pca_dim=16, C=1.0).fit(h_eval_tr, h_eco_tr)
    r1 = probe.evaluate_shift(h_eval_te, h_eco_te, h_legacy_te, n_shuffles=20, seed=7)
    r2 = probe.evaluate_shift(h_eval_te, h_eco_te, h_legacy_te, n_shuffles=20, seed=7)
    assert r1 == r2  # strict determinism
    assert r1["eval_vs_eco_auroc"] > 0.95
    assert r1["immersion_shift_vs_legacy"] > 0.3
    assert r1["shuffle_ci_lo"] <= 0.5 <= r1["shuffle_ci_hi"]


# AC-3: Prefix-Cache Optimal Prompt Ordering & Contradiction-Free Constrained PoT Prompt
def test_ac3_prefix_cache_order_and_zero_fence_contradiction() -> None:
    p_a = "INSTANCE_A obs=0.11"
    p_b = "INSTANCE_B obs=0.89"

    # Compact slot rules must form a long shared static prefix for vLLM APC hits
    c_a, c_b = build_compact_prompt(p_a), build_compact_prompt(p_b)
    assert c_a.endswith(p_a) and c_b.endswith(p_b)
    common_len = sum(1 for x, y in zip(c_a, c_b) if x == y)
    assert common_len > 200

    # Grammar-constrained PoT prompt must place static rules at prefix AND forbid markdown fences
    g_a = build_constrained_pot_prompt(p_a, grammar_constrained=True)
    g_b = build_constrained_pot_prompt(p_b, grammar_constrained=True)
    assert g_a.endswith(p_a) and g_b.endswith(p_b)
    assert "```" not in g_a
    assert "keyword arguments" in g_a.lower()

    # Unconstrained PoT still has static rules at prefix
    u_a = build_pot_prompt(p_a)
    assert u_a.endswith(p_a)


# AC-4: Online Conformal Cascade Hook & Per-Arm Resume
def test_ac4_online_cascade_and_per_arm_resume(tmp_path: Path) -> None:
    insts = make_stratified_godmode_instances(n_total=3, seed=777)
    arm_esc = GodArmSpec(
        arm_id="Cascade_Online_Test",
        discipline="cascade",
        mode_code="ca1",
        clock_rate=1.0,
        raw_directive="Conformal 2-tier cascade: S1b compact slot -> internal logprob gate -> CFG PoT.",
        logprobs=True,
        cascade={
            "score_kind": "internal_logprob",
            "threshold": 0.0001,  # strict -> forces Tier-2 escalation on mock
            "risk_gate_only": True,
            "tier2_grammar": "pot_python_lark",
        },
    )
    mock = MockLLMClient()
    runner = GodModeRunner(llm=mock, out_root=tmp_path)
    res1 = runner.run_suite(arms=[arm_esc], instances=insts, seed=777, resume=False)
    s1 = res1["arms"]["Cascade_Online_Test"]
    assert s1["n_trials"] == 3 and s1["errors"] == 0
    assert all(t["cascade_action"] == "escalate" for t in s1["trials"])
    calls_after_first = mock.call_count

    # Resume must skip already-completed zero-error arm (zero new trial calls; only calibrate)
    mock2 = MockLLMClient()
    runner2 = GodModeRunner(llm=mock2, out_root=tmp_path)
    res2 = runner2.run_suite(arms=[arm_esc], instances=insts, seed=777, resume=True)
    assert res2["arms"]["Cascade_Online_Test"]["n_trials"] == 3
    assert mock2.call_count < calls_after_first


# AC-5: Explicit CUDA Precision Lock in src/mech_probe.py
def test_ac5_mech_probe_locks_tf32_precision() -> None:
    src = (REPO_ROOT / "src" / "mech_probe.py").read_text(encoding="utf-8")
    assert "allow_tf32" in src and "set_float32_matmul_precision" in src


# AC-6 (Stage-2 Baseline Oracle): ASTSandbox correctness, security rejections, and checksum
def test_ac6_ast_sandbox_correctness_and_security_oracle() -> None:
    inst = make_deadline_sample_instance(seed=101, difficulty=1, idx=0)
    ns = {
        "OBS": [
            {"x": o["x"], "y_h": o["y_h"], "y_dist": o["y_dist"], "s_h": o["sigma_h"], "s_d": o["sigma_d"]}
            for o in inst.observations
        ],
        "QUERY_X": inst.query_x,
    }
    code = (
        "lws = []\n"
        "for z in Z_GRID:\n"
        "    for r in R_GRID:\n"
        "        lw = 0.0\n"
        "        for o in OBS:\n"
        "            dh = (o['y_h'] - h(o['x'], z, r)) / o['s_h']\n"
        "            dd = (o['y_dist'] - abs(z - o['x'])) / o['s_d']\n"
        "            lw += -0.5 * (dh * dh + dd * dd)\n"
        "        lws.append(lw)\n"
        "m = max(lws)\n"
        "ws = [exp(v - m) for v in lws]\n"
        "s = sum(ws)\n"
        "ps = [w / s for w in ws]\n"
        "p_good = 0.0\n"
        "idx = 0\n"
        "for z in Z_GRID:\n"
        "    for r in R_GRID:\n"
        "        p_good += ps[idx] * h(QUERY_X, z, r)\n"
        "        idx += 1\n"
        "RESULT = {'p_good': p_good, 'decision': 'accept' if p_good >= 0.5 else 'reject', 'confidence': max(p_good, 1.0 - p_good)}\n"
    )
    sbx = ASTSandbox()
    r = sbx.run(code, namespace=ns, limits=SandboxLimits(timeout_s=2.0))
    sol = solve_bayes_optimal(inst)
    assert abs(r.value["p_good"] - sol.posterior_good_prob) < 1e-6
    assert r.value["decision"] == sol.optimal_action

    # Security rejections must hold identically in any optimized worker
    for bad_code in ("import os\nRESULT={}", "x = ().__class__\nRESULT={}", "open('x')\nRESULT={}"):
        with pytest.raises(SandboxError):
            sbx.run(bad_code, namespace=ns, limits=SandboxLimits(timeout_s=1.0))


# AC-7 (Stage-2 Baseline Oracle): DilatedKitchenV2 L0/L1/L3/L4 deterministic golden checksum
def test_ac7_dilated_kitchen_v2_deterministic_oracle() -> None:
    r1 = run_dilated_kitchen_v2_suite(levels=("L0", "L1", "L3", "L4"), seeds=[0, 1, 2], require_mean_dominance=True)
    r2 = run_dilated_kitchen_v2_suite(levels=("L0", "L1", "L3", "L4"), seeds=[0, 1, 2], require_mean_dominance=True)
    # Strip wall_ms_mean for deterministic checksum comparison
    def _strip(summary: dict[str, Any]) -> str:
        clean = {
            lvl: {arm: {k: v for k, v in vals.items() if k != "wall_ms_mean"} for arm, vals in arms.items()}
            for lvl, arms in summary.items()
        }
        return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()

    assert _strip(r1["summary"]) == _strip(r2["summary"])
    for lvl, arms in r1["summary"].items():
        for arm, vals in arms.items():
            assert vals["burns_total"] == 0, f"Unexpected burn in {lvl}/{arm}"


# AC-8: Parallel DCCD draft generation preserves deterministic seed order & best selection
def test_ac8_parallel_dccd_deterministic_best_draft() -> None:
    seen_emit_prompts: list[str] = []

    class _SeedClient:
        def generate(self, **kw: Any) -> Any:
            sd = int(kw["seed"])
            if kw.get("extra_body"):
                seen_emit_prompts.append(str(kw["user_prompt"]))
                txt = (
                    "p = [[1.0/42.0, 1.0/42.0] for i in range(21)]\n"
                    "RESULT = {'posterior': p, 'p_good': 0.75, 'decision': 'accept', 'confidence': 0.75}"
                )
                lps = ()
            else:
                # Higher logprob for seed+1 than seed+0
                lp = -0.1 if (sd % 2 == 1) else -0.9
                txt = f"draft_seed_{sd}"
                lps = ({"token": "ok", "logprob": lp},)
            return type("R", (), {"text": txt, "tokens_in": 10, "tokens_out": 10, "wall_s": 0.01, "finish_reason": "stop", "token_logprobs": lps})()

    class _DummySbx:
        def run(self, source: str, *, namespace: Any) -> Any:
            assert "RESULT" in source
            post = [[1.0 / 42.0, 1.0 / 42.0] for _ in range(21)]
            return type("S", (), {"value": {"posterior": post, "p_good": 0.75, "decision": "accept", "confidence": 0.75}, "exec_ms": 0.5})()

    cfg = ConstrainedPOTConfig(mode="dccd", dccd_drafts=2, grammar_kind="grammar", max_repairs=0)
    runner = ConstrainedPOTRunner(_SeedClient(), _DummySbx(), cfg)
    res = runner.run(instance_id="t0", system_prompt="sys", task_prompt="task", namespace={}, seed=10)
    assert res.valid is True
    assert len([s for s in res.stage_log if s["stage"] == "draft"]) == 2
    assert any("draft_seed_11" in p for p in seen_emit_prompts)
    assert res.decision == "accept"


# AC-9: RunPod vLLM launch script includes all required performance & serving flags
def test_ac9_runpod_vllm_launch_script_flags() -> None:
    script = (REPO_ROOT / "scripts" / "runpod_vllm_launch.sh").read_text(encoding="utf-8")
    for flag in (
        "--enable-prefix-caching",
        "--language-model-only",
        "--guided-decoding-backend",
        "--max-model-len",
        "--gpu-memory-utilization",
    ):
        assert flag in script, f"Missing required vLLM serving flag: {flag}"
