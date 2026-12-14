"""Comprehensive unit & E2E verification for Track A (Real-Time Control) & Track B (Neuro-Symbolic)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.control_agents import ControlArmConfig, ControlKitchenAgent, GridSafetyBarrier
from src.deadline_sample import make_deadline_sample_instance
from src.env import Action, DilatedKitchen, load_instances_json
from src.godmode import (
    GodModeRunner,
    assert_godmode_token_parity,
    generate_godmode_report,
    load_godmode_yaml,
)
from src.guard import static_scan_forbidden_delays
from src.neurosym_agents import (
    ASTSandbox,
    SCHEMA_ID,
    SandboxError,
    SandboxLimits,
    STATE_ORDER,
    check_invariants,
    quality_h,
)
from src.runner import Runner, load_arms_yaml
from src.vllm_client import LLMResponse, MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]


class _NeurosymMockLLM(MockLLMClient):
    """Deterministic mock LLM emitting valid DS42/v1 JSON, PoT Python code, or zero-prose."""

    def __init__(self) -> None:
        super().__init__(base_tpot_ms=6.5)
        self._repair_calls: int = 0

    def generate(self, *, system_prompt: str, user_prompt: str, max_tokens: int = 512, **kwargs: Any) -> LLMResponse:
        # Extract observations and query_x directly from prompt text (no oracle access)
        qx_m = re.search(r"query\s+point\s*:\s*x\s*=\s*([+-]?\d+(?:\.\d+)?)", user_prompt, re.I)
        qx = float(qx_m.group(1)) if qx_m else 0.0
        obs_rows = []
        for m in re.finditer(
            r"x=([+-]?\d+(?:\.\d+)?),\s*noisy_quality=([+-]?\d+(?:\.\d+)?)\s*\(sd=([+-]?\d+(?:\.\d+)?)\),\s*noisy_dist=([+-]?\d+(?:\.\d+)?)\s*\(sd=([+-]?\d+(?:\.\d+)?)\)",
            user_prompt,
        ):
            obs_rows.append(
                {
                    "x": float(m.group(1)),
                    "y_h": float(m.group(2)),
                    "s_h": float(m.group(3)),
                    "y_dist": float(m.group(4)),
                    "s_d": float(m.group(5)),
                }
            )
        if not obs_rows:
            return super().generate(system_prompt=system_prompt, user_prompt=user_prompt, max_tokens=max_tokens, **kwargs)

        if "PROGRAM-OF-THOUGHT MODE" in user_prompt and "RESULT =" in user_prompt:
            # Deliberately omit <EVIDENCE> XML tags to verify auto-evidence PoT execution!
            code = (
                "logw = []\n"
                "for z in Z_GRID:\n"
                "    for r in R_GRID:\n"
                "        lw = 0.0\n"
                "        for o in OBS:\n"
                "            mh = h(o['x'], z, r)\n"
                "            lw = lw - 0.5 * ((o['y_h'] - mh) / o['s_h']) ** 2\n"
                "            lw = lw - 0.5 * ((o['y_dist'] - abs(z - o['x'])) / o['s_d']) ** 2\n"
                "        logw.append(lw)\n"
                "mx = max(logw)\n"
                "w = [exp(v - mx) for v in logw]\n"
                "tot = sum(w)\n"
                "p = [v / tot for v in w]\n"
                "pg = sum(pi_ * h(QUERY_X, z, r) for pi_, (z, r) in zip(p, [(z, r) for z in Z_GRID for r in R_GRID]))\n"
                "RESULT = {'posterior': [[p[2*i], p[2*i+1]] for i in range(21)], 'p_good': pg,\n"
                "          'decision': 'accept' if pg >= 0.5 else 'reject', 'confidence': max(pg, 1.0 - pg)}\n"
            )
            txt = f"```python\n{code}```"
            return LLMResponse(text=txt, tokens_in=400, tokens_out=180, ttft_ms=50.0, tpot_ms=6.5, wall_s=0.12, seed=0)

        if "COMPACT BAYESIAN SLOT MODE" in user_prompt:
            txt = (
                "OBS_SUMMARY: z near +0.1..+0.3\n"
                "POSTERIOR_MODE: z=0.2 r=1.5\n"
                "QUERY_CHECK: x_query=0.30 h_at_mode=0.95\n"
                "P_GOOD: 0.850\n"
                "CONFIDENCE: 0.85\n"
                "DECISION: accept"
            )
            return LLMResponse(text=txt, tokens_in=360, tokens_out=48, ttft_ms=40.0, tpot_ms=6.5, wall_s=0.06, seed=0)

        if '"schema": "DS42/v1"' in user_prompt or "DS42/v1" in user_prompt:
            # Compute normalized posterior from obs_rows; intentionally break normalization on first attempt of verify mode
            import math

            logw = []
            for z, r in STATE_ORDER:
                lw = 0.0
                for o in obs_rows:
                    mh = quality_h(o["x"], z, r)
                    lw -= 0.5 * ((o["y_h"] - mh) / o["s_h"]) ** 2
                    lw -= 0.5 * ((o["y_dist"] - abs(z - o["x"])) / o["s_d"]) ** 2
                logw.append(lw)
            mx = max(logw)
            w = [math.exp(v - mx) for v in logw]
            tot = sum(w)
            p = [v / tot for v in w]
            pg = sum(pi * quality_h(qx, z, r) for pi, (z, r) in zip(p, STATE_ORDER))
            dec = "accept" if pg >= 0.5 else "reject"
            is_verify_first = "mode=ns4" in user_prompt and "violates these symbolic invariants" not in user_prompt
            if is_verify_first:
                # Deliberately trigger Bug A (unnormalized weights) to test S4 repair loop
                self._repair_calls += 1
                bad_payload = {
                    "schema": SCHEMA_ID,
                    "evidence": obs_rows,
                    "query": {"x": qx},
                    "posterior": [[0.5, 0.5] for _ in range(21)],
                    "p_good": 0.45,
                    "confidence": 0.70,
                    "decision": "reject",
                }
                txt = "```json\n" + json.dumps(bad_payload) + "\n```"
            else:
                payload = {
                    "schema": SCHEMA_ID,
                    "evidence": obs_rows,
                    "query": {"x": qx},
                    "posterior": [[p[2 * i], p[2 * i + 1]] for i in range(21)],
                    "p_good": pg,
                    "confidence": max(pg, 1.0 - pg),
                    "decision": dec,
                }
                txt = "```json\n" + json.dumps(payload) + "\n```"
            return LLMResponse(text=txt, tokens_in=450, tokens_out=260, ttft_ms=50.0, tpot_ms=6.5, wall_s=0.10, seed=0)

        if "P: <float" in user_prompt:
            txt = "E: localized\nP: 0.62\nDECISION: accept\nCONFIDENCE: 0.72"
            return LLMResponse(text=txt, tokens_in=350, tokens_out=24, ttft_ms=40.0, tpot_ms=6.5, wall_s=0.05, seed=0)

        return super().generate(system_prompt=system_prompt, user_prompt=user_prompt, max_tokens=max_tokens, **kwargs)


def test_static_zero_sleep_in_control_and_neurosym() -> None:
    hits = static_scan_forbidden_delays([
        REPO_ROOT / "src" / "realtime_control.py",
        REPO_ROOT / "src" / "control_agents.py",
        REPO_ROOT / "src" / "neurosym_agents.py",
    ])
    assert hits == [], f"Forbidden sleep/delay detected: {hits}"


def test_neurosym_yaml_anchors_and_token_parity() -> None:
    raw, arms = load_godmode_yaml(REPO_ROOT / "configs" / "arms_neurosym_v1.yaml")
    arm_ids = [a.arm_id for a in arms]
    assert arm_ids == [
        "G0_baseline",
        "AMP_machine_log",
        "AMP_tutorial",
        "S1_schema_cot",
        "S2_pot_sandbox",
        "S3_zero_prose",
        "S4_invariant_verify",
    ]
    parity = assert_godmode_token_parity(arms, target_tokens=56, max_diff=2)
    assert max(parity.values()) - min(parity.values()) <= 2

    _, arms_opt = load_godmode_yaml(REPO_ROOT / "configs" / "arms_neurosym_v1.yaml", include_optional=True)
    assert "S4b_placebo_feedback" in [a.arm_id for a in arms_opt]
    assert "S1b_compact_slot" in [a.arm_id for a in arms_opt]
    parity_opt = assert_godmode_token_parity(arms_opt, target_tokens=56, max_diff=2)
    assert max(parity_opt.values()) - min(parity_opt.values()) <= 2


def test_neurosym_godmode_e2e_mock(tmp_path: Path) -> None:
    _, arms = load_godmode_yaml(REPO_ROOT / "configs" / "arms_neurosym_v1.yaml")
    insts = [make_deadline_sample_instance(seed=101, difficulty=d, idx=0) for d in (1, 2, 3)]
    llm = _NeurosymMockLLM()
    runner = GodModeRunner(llm=llm, out_root=tmp_path, target_block_tokens=56)
    res = runner.run_suite(arms=arms, instances=insts, seed=101)

    # S2_pot_sandbox (auto-evidence without <EVIDENCE> XML!) and S4_invariant_verify must hit 100% accuracy & nsym_valid
    s2 = res["arms"]["S2_pot_sandbox"]
    s4 = res["arms"]["S4_invariant_verify"]
    assert s2["accuracy_choice"] == 1.0
    assert s4["accuracy_choice"] == 1.0
    assert all(t["nsym_valid"] for t in s2["trials"])
    assert all(t.get("pot_auto_evidence") is True for t in s2["trials"])
    assert all(t["nsym_valid"] for t in s4["trials"])
    assert all(t["nsym_rounds"] == 2 for t in s4["trials"])  # verified repair loop ran!
    assert llm._repair_calls == 3

    report = generate_godmode_report(tmp_path, n_boot=200)
    assert "## 7. Neuro-Symbolic Execution & Invariant Diagnostics" in report
    assert "S2_pot_sandbox" in report


def test_grid_safety_barrier_preempts_before_cut_burn() -> None:
    inst = load_instances_json(REPO_ROOT / "instances" / "val_mini6.json")[4]  # hard_004_s101
    env = DilatedKitchen()
    env.reset(inst)
    # Place patty_1 on stove_1 and advance to elapsed=7.5s, agent at board_1 (distance 2 = 1.0s travel)
    env.objects["patty_1"].loc = "stove_1"
    env.stations["stove_1"].occupant = "patty_1"
    env.objects["patty_1"].cook_started = 0.0
    env.t_sim = 7.5
    env.agent_pos = (2, 1)  # board_1
    obs = env.observe()

    barrier = GridSafetyBarrier(margin_s=0.40)
    # CUT takes 2.0s -> elapsed_after=9.5s + travel 1.0s + stop 0.25s + margin 0.40s -> h_after = -1.15 < 0!
    chk = barrier.check_action_safe(obs, Action("CUT", "lettuce_1"))
    assert chk.preempt is True
    assert chk.backup_actions[-1] == Action("COOK_STOP", "stove_1")
    assert chk.backup_actions[0].kind == "MOVE"


def test_track_a_control_zero_burn_and_positive_u_exec(tmp_path: Path) -> None:
    insts = load_instances_json(REPO_ROOT / "instances" / "val_mini6.json")
    arms = load_arms_yaml(
        REPO_ROOT / "configs" / "arms_control_runner.yaml",
        arm_filter=["A8_baseline", "A8_shield", "RuleOnly_NoLLM", "A9_full", "Oracle_Clairvoyant"],
    )
    llm = MockLLMClient(base_tpot_ms=6.5)
    runner = Runner(llm=llm, out_root=tmp_path, max_steps_per_episode=120)
    results = {r.arm["arm_id"]: r for r in runner.run_suite(arms, insts, seed=202)}

    # Zero burns on every shielded arm
    for aid in ("A8_shield", "RuleOnly_NoLLM", "A9_full", "Oracle_Clairvoyant"):
        total_burns = sum(ep["burnt_count"] for ep in results[aid].episodes)
        assert total_burns == 0, f"{aid} had {total_burns} burns!"

    # RuleOnly_NoLLM, A9_full, and Oracle_Clairvoyant must serve ALL 12/12 orders with 0 burns and huge positive u_exec!
    for aid in ("RuleOnly_NoLLM", "A9_full", "Oracle_Clairvoyant"):
        total_served = sum(ep["served_count"] for ep in results[aid].episodes)
        assert total_served == 12, f"{aid} served {total_served}/12!"
        assert results[aid].executed_utility_mean > 2.2
    # A9_full achieves higher u_exec than legacy A8_baseline AND cuts tokens by >50%
    assert results["A9_full"].executed_utility_mean > results["A8_baseline"].executed_utility_mean + 0.5
    assert results["A9_full"].tokens_out_total < results["A8_baseline"].tokens_out_total * 0.5
