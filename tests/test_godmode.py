from pathlib import Path

import pytest

from src.godmode import (
    GodModeRunner,
    assert_godmode_token_parity,
    generate_godmode_report,
    load_godmode_yaml,
    make_stratified_godmode_instances,
    parse_godmode_response,
    shared_instance_seed,
)
from src.metrics_psych import Trial, brier, ece, fit_inverted_u, overconfidence, quadrant
from src.vllm_client import MockLLMClient


def test_godmode_12_arms_token_parity_and_shared_seed():
    root = Path(__file__).resolve().parent.parent
    cfg, arms = load_godmode_yaml(root / "configs" / "arms_godmode_v1.yaml")
    assert len(arms) == 12
    counts = assert_godmode_token_parity(arms, target_tokens=cfg["token_parity"]["block_tokens"], max_diff=2)
    assert max(counts.values()) - min(counts.values()) <= 2
    assert shared_instance_seed("inst_1", 777) == shared_instance_seed("inst_1", 777)
    assert shared_instance_seed("inst_1", 777) != shared_instance_seed("inst_2", 777)


def test_parse_response_and_psych_metrics():
    parsed = parse_godmode_response(
        "Let me double-check and verify the posterior.\nCONFIDENCE: 0.82\nDECISION: accept",
        finish_reason="stop",
    )
    assert parsed["parse_ok"] is True
    assert parsed["decision"] == "accept"
    assert parsed["confidence"] == pytest.approx(0.82)
    assert parsed["verify_count"] >= 2
    assert parsed["ended_reason"] == "answer"

    # Synthetic inverted-U check (peaks at index 2)
    pts = [(0, 0.2), (1, 0.5), (2, 0.85), (3, 0.6), (4, 0.15)] * 10
    fit = fit_inverted_u(pts, n_boot=300, seed=0)
    assert fit["b2"] < 0
    assert fit["supported"] is True
    assert 1.5 <= fit["peak_level"] <= 2.5

    trials = [
        Trial("a", "G0_baseline", "3k", "ds", "1", 0, True, 0.8, 4, 1, 0, "answer", 100, 100),
        Trial("a", "N_100x_choke", "3k", "ds", "1", 0, False, 0.9, 4, 3, 0, "answer", 100, 100),
    ]
    assert ece(trials) > 0.0
    assert brier(trials) > 0.0
    assert overconfidence(trials) > 0.0
    q = quadrant(trials, base_level="G0_baseline", levels=("N_100x_choke",))
    assert q["N_100x_choke"]["quadrant"] == "choke"


def test_godmode_offline_mock_e2e(tmp_path: Path):
    root = Path(__file__).resolve().parent.parent
    cfg, arms = load_godmode_yaml(root / "configs" / "arms_godmode_v1.yaml")
    insts = make_stratified_godmode_instances(n_total=3, seed=777)
    runner = GodModeRunner(
        llm=MockLLMClient(base_tpot_ms=6.5),
        out_root=tmp_path / "gm_runs",
        target_block_tokens=cfg["token_parity"]["block_tokens"],
        lock_path=str(tmp_path / "gpu.lock"),
    )
    out = runner.run_suite(arms=arms, instances=insts, seed=777)
    assert out["meta"]["tpot_stable"] is True
    assert len(out["arms"]) == 12
    rep = generate_godmode_report(tmp_path / "gm_runs", n_boot=300)
    assert "Yerkes-Dodson Inverted-U" in rep
    assert "Planned Paired Contrasts" in rep
