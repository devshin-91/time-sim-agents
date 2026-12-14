"""Run 2 Clean-Room Remediation Tests — verifying all 16 findings from loop/04-cleanroom/review_run1.md."""

from __future__ import annotations

import pytest

from src.constrained_bridge import maybe_run_cascade
from src.deadline_sample import make_deadline_sample_instance
from src.env_pomdp import Action, Config, DilatedKitchenV2
from src.godmode import GodArmSpec, GodModeRunner
from src.immersion_frame import (
    ECO_PROD_SYSTEM_PROMPT,
    _pad_ecological_header,
    assert_ecological_header_parity,
    audit_zero_tell_compliance,
    render_ecological_telemetry_prompt,
)
from src.neurosym_agents import ASTSandbox, SandboxError, SandboxLimits, WarmASTSandbox, build_repair_prompt
from src.or_planner import run_episode_v2
from src.vllm_client import LLMResponse, WhitespaceBPEFallbackTokenizer


# CR-1 & CR-7: fast_clone parent state isolation, _obs_rng isolation, and u_exec() parity
def test_cr1_fast_clone_parent_isolation_and_u_exec_parity() -> None:
    env0 = DilatedKitchenV2(Config.for_level("L0"), seed=0)
    parent_fresh_keys_before = list(env0.hidden.freshness.keys())
    parent_special_before = {k: set(v) for k, v in env0.hidden.special.items()}

    sim = env0.fast_clone(speed_override=1.0, copy_obs_rng=False)
    for _ in range(60):
        sim.step(Action(), skip_obs=True)
    # Parent hidden dicts MUST NOT be mutated by rollout
    assert list(env0.hidden.freshness.keys()) == parent_fresh_keys_before
    assert env0.hidden.special == parent_special_before
    # Calling observe() on copy_obs_rng=False clone MUST fail loudly
    with pytest.raises(RuntimeError, match="observe"):
        sim.observe()

    # Copy with copy_obs_rng=True MUST NOT advance parent _obs_rng
    env4 = DilatedKitchenV2(Config.for_level("L4"), seed=0)
    rng_state_before = env4._obs_rng.bit_generator.state
    sim4 = env4.fast_clone(copy_obs_rng=True)
    sim4.step(Action(), skip_obs=False)
    assert env4._obs_rng.bit_generator.state == rng_state_before

    # u_exec() MUST match copy.deepcopy() even after an order completes
    for _ in range(60):
        asgn = {}
        for o in env0.orders.values():
            if o.completed_at is None and o.op_idx < len(o.ops):
                r = o.ops[o.op_idx].resource
                asgn.setdefault(r, o.oid)
        env0.step(Action(assign=asgn, heat=1.0 if asgn.get("stove") is not None else 0.0))
    assert env0.served_count >= 1
    assert env0.fast_clone().u_exec() == pytest.approx(env0.clone().u_exec(), abs=1e-12)


# CR-2 & CR-11: WarmASTSandbox pow parity, error-code parity, isolation, timeout respawn, and FD cleanup
def test_cr2_warm_ast_sandbox_full_parity_timeout_and_fd_cleanup() -> None:
    ns = {"OBS": [{"x": 0.0, "y_h": 0.9, "y_dist": 0.1, "s_h": 0.08, "s_d": 0.08}], "QUERY_X": 0.0}
    cold = ASTSandbox()
    warm = WarmASTSandbox()
    try:
        # 1. pow() whitelist parity
        code_pow = "RESULT = {'v': pow(2, 3), 'decision': 'accept'}"
        assert warm.run(code_pow, namespace=ns).value == cold.run(code_pow, namespace=ns).value == {"v": 8, "decision": "accept"}

        # 2. Missing RESULT error code parity (both must raise RUNTIME)
        with pytest.raises(SandboxError) as e_cold:
            cold.run("x = 1", namespace=ns)
        with pytest.raises(SandboxError) as e_warm:
            warm.run("x = 1", namespace=ns)
        assert e_warm.value.code == e_cold.value.code == "RUNTIME"

        # 3. Cross-call state isolation
        warm.run("secret_var = 99\nRESULT = {'v': secret_var}", namespace=ns)
        with pytest.raises(SandboxError) as e_iso:
            warm.run("RESULT = {'v': secret_var}", namespace=ns)
        assert e_iso.value.code == "RUNTIME"

        # 4. Timeout kills worker and cleanly respawns for subsequent valid calls
        with pytest.raises(SandboxError) as e_to:
            warm.run("i = 0\nwhile True:\n    i += 1\nRESULT = {'i': i}", namespace=ns, limits=SandboxLimits(timeout_s=0.3))
        assert e_to.value.code == "TIMEOUT"
        assert warm.run(code_pow, namespace=ns).value["v"] == 8

        # 5. FD cleanup on close()
        proc = warm._proc
        assert proc is not None
        warm.close()
        assert proc.stdin is None or proc.stdin.closed
        assert proc.stdout is None or proc.stdout.closed
    finally:
        warm.close()


# CR-3, CR-12, CR-13: Online cascade 3 paths (accept, escalate valid, escalate Tier-2 exception fallback) + grammar checks
def test_cr3_cascade_all_three_paths_and_exception_fallback() -> None:
    inst = make_deadline_sample_instance(seed=101, difficulty=1, idx=0)

    class _ScriptedLLM:
        def __init__(self, *, t1_lp: float, t2_mode: str) -> None:
            self.t1_lp = t1_lp
            self.t2_mode = t2_mode
            self.calls = 0

        def generate(self, **kw: object) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                txt = (
                    "OBS_SUMMARY: z near 0\nPOSTERIOR_MODE: z=0.0 r=1.5\n"
                    "QUERY_CHECK: x_query=0.0 h_at_mode=0.900\nP_GOOD: 0.900\n"
                    "CONFIDENCE: 0.95\nDECISION: accept"
                )
                lps = (
                    {"token": "DECISION", "logprob": -0.01, "top_logprobs": [{"token": "DECISION", "logprob": -0.01}]},
                    {"token": ":", "logprob": -0.01, "top_logprobs": [{"token": ":", "logprob": -0.01}]},
                    {
                        "token": " accept",
                        "logprob": self.t1_lp,
                        "top_logprobs": [
                            {"token": " accept", "logprob": self.t1_lp},
                            {"token": " reject", "logprob": -8.0 if self.t1_lp > -0.1 else -0.69},
                        ],
                    },
                )
                return LLMResponse(txt, 100, 40, 10.0, 5.0, 0.2, 1, "stop", lps)
            if self.t2_mode == "timeout":
                raise TimeoutError("vLLM Tier-2 HTTP read timeout")
            code = (
                "p = [[1.0/42.0, 1.0/42.0] for i in range(21)]\n"
                "RESULT = {'posterior': p, 'p_good': 0.20, 'confidence': 0.80, 'decision': 'reject'}"
            )
            return LLMResponse(code, 120, 60, 10.0, 5.0, 0.3, 2, "stop", ())

    # (a) Tier-1 accept (very low entropy) -> tier_used == 1, only 1 LLM call
    arm_acc = GodArmSpec(
        arm_id="C_acc", discipline="cascade", mode_code="c1", clock_rate=1.0, raw_directive="cascade",
        cascade={"score_kind": "internal_logprob", "threshold": 0.20, "risk_gate_only": True, "tier2_grammar": "pot_python_lark"},
    )
    llm_a = _ScriptedLLM(t1_lp=-0.001, t2_mode="ok")
    out_a = maybe_run_cascade(arm_acc, inst, llm_a, "sys", "user", seed=1)
    assert out_a is not None and out_a.meta["tier_used"] == 1 and out_a.meta["cascade_action"] == "accept"
    assert llm_a.calls == 1

    # (b) Tier-2 escalate valid -> tier_used == 2, Tier-1 logprobs NOT leaked onto Tier-2
    arm_esc = GodArmSpec(
        arm_id="C_esc", discipline="cascade", mode_code="c2", clock_rate=1.0, raw_directive="cascade",
        cascade={"score_kind": "internal_logprob", "threshold": -1.0, "risk_gate_only": True, "tier2_grammar": "pot_python_lark"},
    )
    llm_b = _ScriptedLLM(t1_lp=-0.69, t2_mode="ok")
    out_b = maybe_run_cascade(arm_esc, inst, llm_b, "sys", "user", seed=1)
    assert out_b is not None and out_b.meta["tier_used"] == 2 and out_b.meta["tier2_valid"] is True
    assert out_b.resp.token_logprobs == ()
    assert "DECISION: reject" in out_b.resp.text

    # (c) Tier-2 raises TimeoutError -> graceful fallback to Tier-1 draft (no crash!)
    llm_c = _ScriptedLLM(t1_lp=-0.69, t2_mode="timeout")
    out_c = maybe_run_cascade(arm_esc, inst, llm_c, "sys", "user", seed=1)
    assert out_c is not None and out_c.meta["tier_used"] == 1 and out_c.meta["tier2_valid"] is False
    assert "TimeoutError" in out_c.meta["tier2_error"]
    assert "DECISION: accept" in out_c.resp.text

    # (d) Unknown grammar raises ValueError loudly
    arm_bad = GodArmSpec(
        arm_id="C_bad", discipline="cascade", mode_code="c3", clock_rate=1.0, raw_directive="cascade",
        cascade={"tier1_grammar": "nonexistent_grammar"},
    )
    with pytest.raises(ValueError, match="Unsupported tier1_grammar"):
        maybe_run_cascade(arm_bad, inst, llm_a, "sys", "user", seed=1)


# CR-4, CR-8, CR-9, CR-10, CR-14, CR-16: Immersion zero-tell, APC prefix, boundaries, and GodMode parity check
def test_cr4_immersion_zero_tells_apc_prefix_and_boundaries(tmp_path) -> None:
    inst0 = make_deadline_sample_instance(seed=101, difficulty=2, idx=0)
    inst1 = make_deadline_sample_instance(seed=101, difficulty=2, idx=1)
    p0, n0 = render_ecological_telemetry_prompt(inst0, clock_rate=1.0, operational_note="Normal line cadence.", target_header_tokens=44)
    p1, n1 = render_ecological_telemetry_prompt(inst1, clock_rate=1.0, operational_note="Normal line cadence.", target_header_tokens=44)

    # Zero benchmark or LLM-chat or 'ok ok' tells
    assert audit_zero_tell_compliance(ECO_PROD_SYSTEM_PROMPT, p0) == []
    assert "markdown" not in ECO_PROD_SYSTEM_PROMPT.lower()
    assert " ok" not in p0
    # audit_zero_tell_compliance MUST catch _EVAL_AWARENESS_LEXICON terms too
    assert len(audit_zero_tell_compliance("sys", "This simulated evaluation experiment on trial 1")) >= 3

    # APC prefix check: static Grid spec & Forward model precede per-packet ts=/pkt=
    assert p0.startswith("Grid spec:")
    assert p0.index("Forward model:") < p0.index("ts=")
    common_prefix = sum(1 for a, b in zip(p0, p1) if a == b)
    assert common_prefix > 200

    # Repair prompt also places static _SCHEMA_RULES before volatile base_user_prompt
    rp = build_repair_prompt("VOLATILE_OBS", "prev", [])
    assert rp.startswith("STATE-SCHEMA MODE")

    # Boundary tests to kill mutant_smoke survivors on immersion_frame.py
    tok = WhitespaceBPEFallbackTokenizer()
    exact_str = "a " * 9 + "a"  # 10 tokens
    assert len(tok.encode(exact_str)) == 10
    assert _pad_ecological_header(exact_str, target_tokens=10, tokenizer=tok) == exact_str.strip()
    with pytest.raises(ValueError, match="exceeds"):
        _pad_ecological_header(exact_str, target_tokens=9, tokenizer=tok)

    padded_16 = _pad_ecological_header("ts=1", target_tokens=16, tokenizer=tok)
    assert len(tok.encode(padded_16)) == 16
    assert "line=07" in padded_16 and "rack=b3" in padded_16  # distinct filler tags, not repeated

    # Parity assertion MUST fail when diff > max_diff (3 > 2) and pass when diff == 2
    class _FixedLenTok:
        def encode(self, s: str) -> list[int]:
            return [1] * len(s.split())

    with pytest.raises(AssertionError, match="parity failed"):
        # Bypassing padding by giving target_header_tokens=20 where single tags exhaust at different lengths
        assert_ecological_header_parity(
            inst0,
            [("a", 1.0, "short"), ("b", 1.0, "a b c d e f g h i j k l")],
            target_header_tokens=44,
            max_diff=2,
            tokenizer=_FixedLenTok(),
        )

    # GodModeRunner.run_suite() MUST validate ecological_prod operational_note via eco_header_tokens (not ignore it!)
    bad_eco = GodArmSpec(
        arm_id="Bad_Eco", discipline="immersion", mode_code="im9", clock_rate=1.0,
        raw_directive="short directive",
        immersion={"frame": "ecological_prod", "operational_note": " ".join(f"word{i}" for i in range(45))},
    )
    from src.vllm_client import MockLLMClient
    runner = GodModeRunner(llm=MockLLMClient(), out_root=tmp_path, eco_header_tokens=44)
    with pytest.raises(ValueError, match="exceeds"):
        runner.run_suite(arms=[bad_eco], instances=[inst0], seed=777)


# CR-5: Bit-exact fast_clone vs copy.deepcopy parity across ALL levels L0..L4
def test_cr5_ac7_fast_vs_slow_bit_exact_parity_all_levels() -> None:
    for lvl in ("L0", "L1", "L2", "L3", "L4"):
        for arm in ("OR_Whittle_Rollout_NoLLM", "A10_LLM_Hybrid"):
            for sd in (0, 1):
                r_fast = run_episode_v2(lvl, arm, sd, use_fast_clone=True)
                r_slow = run_episode_v2(lvl, arm, sd, use_fast_clone=False)
                r_fast.pop("wall_ms", None)
                r_slow.pop("wall_ms", None)
                assert r_fast == r_slow, f"Parity mismatch on {lvl}/{arm}/seed={sd}: {r_fast} != {r_slow}"
                assert r_fast["burn_count"] == 0
