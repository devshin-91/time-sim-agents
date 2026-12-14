import json
from pathlib import Path

import pytest

from scripts.analyze import analyze
from src.deadline_sample import make_deadline_sample_instance
from src.env import DilatedKitchen
from src.metrics import (
    Outcome,
    anytime_index,
    bootstrap_ci,
    executed_utility,
    holm_adjust,
    required_n_per_cell,
    separate_summary_overprediction,
)
from src.runner import Runner, load_arms_yaml, validate_run_dir
from src.vllm_client import MockLLMClient


def test_metrics_exact_formulas():
    # Anytime Index monotone envelope
    ai_fast = anytime_index([0, 1, 2, 4], [0.0, 0.8, 0.8, 1.0], q_max=1.0)
    ai_slow = anytime_index([0, 1, 2, 4], [0.0, 0.1, 0.2, 1.0], q_max=1.0)
    assert 0.0 < ai_slow < ai_fast <= 1.0

    # Executed utility + separate summary overprediction (late high-value answers)
    outcomes = [
        Outcome(arrival_s=3.0, utility_action=0.2, utility_fallback=0.0),
        Outcome(arrival_s=12.0, utility_action=1.0, utility_fallback=0.0),
    ]
    assert executed_utility(outcomes, deadline_s=5.0) == pytest.approx(0.1)
    bias = separate_summary_overprediction([(3.0, 0.2), (12.0, 1.0)], deadline_s=5.0)
    # G_sep = 0.5 * 0.6 = 0.3; G_joint = 0.1 -> B = +0.2
    assert bias == pytest.approx(0.2)

    # Holm-Bonferroni & power calculation (Section 2.6 check: n ~ 35 for alpha=0.00625, sigma=0.15, delta=0.10)
    adj = holm_adjust([0.001, 0.02, 0.04])
    assert adj == pytest.approx([0.003, 0.04, 0.04])
    n_req = required_n_per_cell(sigma_d=0.15, delta=0.10, alpha=0.00625, power=0.80)
    assert 30 <= n_req <= 65

    ci = bootstrap_ci([0.8, 0.9, 0.85, 0.88], paired_with=[0.4, 0.5, 0.45, 0.48], n=500, seed=0)
    assert ci["estimate"] == pytest.approx(0.4)
    assert ci["ci_low"] > 0.3


def test_end_to_end_mock_suite_validation_and_analysis(tmp_path: Path):
    project_root = Path(__file__).resolve().parent.parent
    arms = load_arms_yaml(
        project_root / "configs" / "arms.yaml",
        arm_filter=[
            "A0_online",
            "A2_sim10_guided",
            "A3_sim10_random",
            "A4_sim10_faultywm",
            "A7_reflex_reflect",
            "B1_clock_1x",
            "B2_clock_10x_ample",
            "B3_clock_10x_tight",
            "B4_objective_10x",
        ],
    )
    k_insts = [DilatedKitchen.make_instance(seed=101, difficulty=d, idx=0) for d in (1, 2)]
    s_insts = [make_deadline_sample_instance(seed=101, difficulty=d, idx=0) for d in (1, 2)]

    runner = Runner(
        llm=MockLLMClient(base_tpot_ms=20.0),
        out_root=tmp_path / "runs",
        lock_path=str(tmp_path / "gpu.lock"),
        max_steps_per_episode=12,
    )
    results = runner.run_suite(arms, k_insts, s_insts, seed=7)
    assert len(results) == len(arms)
    assert all(r.valid for r in results)

    # Validate every run directory with Section 2.8 checklist & inspect compact status.json
    for r in results:
        rdir = tmp_path / "runs" / r.run_id
        ok, failures = validate_run_dir(rdir)
        assert ok, f"Validation failed for {r.run_id}: {failures}"
        status_lines = (rdir / "status.json").read_text(encoding="utf-8").splitlines()
        assert len(status_lines) == 15
        status = json.loads("\n".join(status_lines))
        assert status["state"] == "done"

    # Run confirmatory analyzer and check all H1–H5 appear in report
    report_md = analyze(tmp_path / "runs", project_root / "configs" / "prereg.yaml", n_boot=500)
    for hid in ("H1", "H2", "H3", "H4", "H5"):
        assert f"| {hid} |" in report_md
