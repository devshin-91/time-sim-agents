"""Tests for GPU-Minimization Engineering: AnytimeValidArmGate (e-process) & GodMode concurrency."""

from __future__ import annotations

import random
from pathlib import Path

from src.godmode import GodModeRunner, load_godmode_yaml, make_stratified_godmode_instances
from src.sequential_gate import AnytimeValidArmGate, empirical_bernstein_cs
from src.vllm_client import MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_anytime_valid_gate_controls_type1_and_stops_dominated_early() -> None:
    gate = AnytimeValidArmGate(alpha=0.05, min_n=18, min_valid_rate=0.60, futility_margin=-0.05)

    # 1. Fatal grammar/validity collapse halts at n=18
    d_broken = gate.check([0.0] * 18, valid_flags=[True] * 8 + [False] * 10)
    assert d_broken.action == "stop_broken_validity"

    # 2. Clearly dominated arm (-45pp worse than anchor) halts early well before n=81
    rng = random.Random(42)
    diffs_bad = [-1.0 if rng.random() < 0.50 else 0.0 for _ in range(45)]
    stopped_at = None
    for k in range(18, len(diffs_bad) + 1):
        dec = gate.check(diffs_bad[:k])
        if dec.action == "stop_dominated":
            stopped_at = k
            break
    assert stopped_at is not None and stopped_at <= 45

    # 3. Null process (symmetric ±1 noise, E[X]=0) maintains empirical false-positive rate <= alpha
    fp = 0
    n_sim = 200
    for sd in range(n_sim):
        r = random.Random(1000 + sd)
        seq = [1.0 if r.random() < 0.5 else -1.0 for _ in range(81)]
        dec = gate.check(seq)
        if dec.action == "stop_superior":
            fp += 1
    assert fp / n_sim <= 0.08  # nominal <= 0.05 with finite-sample margin

    # 4. Time-uniform empirical Bernstein CS covers true mean 0.0
    lo, hi = empirical_bernstein_cs([0.0, 1.0, -1.0, 0.0] * 10, alpha=0.05)
    assert lo <= 0.0 <= hi


def test_godmode_batched_concurrency_matches_sequential_decisions(tmp_path: Path) -> None:
    _, arms = load_godmode_yaml(
        REPO_ROOT / "configs" / "arms_immersion_v1.yaml",
        arm_filter=["I2_eco_prod_normal"],
    )
    insts = make_stratified_godmode_instances(n_total=6, seed=777)

    r_seq = GodModeRunner(llm=MockLLMClient(), out_root=tmp_path / "seq", concurrency=1).run_suite(
        arms=arms, instances=insts, seed=777
    )
    r_par = GodModeRunner(llm=MockLLMClient(), out_root=tmp_path / "par", concurrency=4).run_suite(
        arms=arms, instances=insts, seed=777
    )
    t_seq = [t["proposed_action"] for t in r_seq["arms"]["I2_eco_prod_normal"]["trials"]]
    t_par = [t["proposed_action"] for t in r_par["arms"]["I2_eco_prod_normal"]["trials"]]
    assert t_seq == t_par
    assert r_par["arms"]["I2_eco_prod_normal"]["n_trials"] == 6
    assert r_par["arms"]["I2_eco_prod_normal"]["errors"] == 0
