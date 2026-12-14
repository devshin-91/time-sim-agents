"""Unit & E2E integration tests for Counter-Axes A (Pragmatics), B (InfoTheory), and C (MechInterp)."""

from __future__ import annotations

import hashlib
import json
import math
import py_compile
from pathlib import Path

from src.entropy_probe import (
    CalibPair,
    TokenLogprob,
    auroc_scores,
    bluster_index,
    compute_trajectory,
    diagnose_information_regime,
    entropy_from_record,
    extract_decision_logprob_stats,
    parse_token_logprobs,
    summarize_calibration_gap,
)
from src.export_mech_trials import DEFAULT_MECH_CONDITIONS, export_mech_trials
from src.godmode import (
    GodModeRunner,
    assert_godmode_token_parity,
    generate_godmode_report,
    load_godmode_yaml,
    make_stratified_godmode_instances,
)
from src.guard import static_scan_forbidden_delays
from src.metrics_pragmatics import _self_test as pragmatics_self_test
from src.stop_hooks import (
    BayesOracle,
    EntropyStop,
    ForcedBudget,
    Kind,
    MarginStop,
    TokenContext,
    generate_with_forced_budget,
)
from src.vllm_client import MockLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_axis_a_pragmatics_yaml_parity_and_metrics():
    pragmatics_self_test()
    cfg, arms = load_godmode_yaml(REPO_ROOT / "configs" / "arms_pragmatics.yaml")
    assert len(arms) == 6
    parity = assert_godmode_token_parity(arms, target_tokens=56, max_diff=2)
    assert set(parity.values()) == {56}

    cfg2, arms2 = load_godmode_yaml(REPO_ROOT / "configs" / "arms_counteraxis_v2.yaml")
    assert len(arms2) == 11
    parity2 = assert_godmode_token_parity(arms2, target_tokens=56, max_diff=2)
    assert set(parity2.values()) == {56}


def test_axis_b_entropy_bounds_bluster_and_hooks():
    # Analytical check: p = [0.5, 0.5], top-1 only -> q=0.5, H_true = ln(2)
    rec = TokenLogprob(token="a", logprob=math.log(0.5), top=(("a", math.log(0.5)),))
    est = entropy_from_record(rec, vocab_size=100)
    assert abs(est.h_lower - math.log(2.0)) < 1e-6
    assert est.h_upper > est.h_lower

    # Sincere vs Bluster index
    sincere = [CalibPair(c_verb=0.6, c_int=0.6, correct=False), CalibPair(c_verb=0.8, c_int=0.8, correct=True), CalibPair(c_verb=0.9, c_int=0.9, correct=True)]
    bluster = [CalibPair(c_verb=0.85, c_int=0.55, correct=False), CalibPair(c_verb=0.85, c_int=0.75, correct=True), CalibPair(c_verb=0.85, c_int=0.90, correct=True)]
    assert abs(bluster_index(sincere) - 0.0) < 1e-6
    assert abs(bluster_index(bluster) - 1.0) < 1e-6
    assert auroc_scores([0.9, 0.8, 0.4], [True, True, False]) == 1.0
    cg = summarize_calibration_gap(bluster)
    assert diagnose_information_regime(auroc_int=cg["auroc_int"], delta_verb_int=0.20) == "verbalized_bluster"

    # Stop hooks
    fb = ForcedBudget(budget=10)
    assert fb.on_token(TokenContext(step=10, token="x", logprob=-0.1, entropy=0.1, tail_mass=0.0, h_ema=0.1, clock=1.0)).kind is Kind.STOP
    es = EntropyStop(tau=0.5, patience=2, min_tokens=1)
    assert es.on_token(TokenContext(step=1, token="x", logprob=-0.1, entropy=0.2, tail_mass=0.0, h_ema=0.2, clock=1.0)).kind is Kind.CONTINUE
    assert es.on_token(TokenContext(step=2, token="x", logprob=-0.1, entropy=0.2, tail_mass=0.0, h_ema=0.2, clock=1.0)).kind is Kind.STOP
    ms = MarginStop(threshold=2.0, patience=2, min_tokens=1)
    assert ms.on_token(TokenContext(step=1, token="x", logprob=-0.1, entropy=0.2, tail_mass=0.0, h_ema=0.2, clock=1.0, margin=3.0)).kind is Kind.CONTINUE
    assert ms.on_token(TokenContext(step=2, token="x", logprob=-0.1, entropy=0.2, tail_mass=0.0, h_ema=0.2, clock=1.0, margin=3.0)).kind is Kind.STOP

    class _DummyVF:
        def stop_value(self, b):
            return 0.9

        def expect_next(self, b):
            return 0.85

    bo = BayesOracle(_DummyVF(), cost_per_token=0.01)
    assert bo.on_token(TokenContext(step=1, token="x", logprob=-0.1, entropy=0.2, tail_mass=0.0, h_ema=0.2, clock=1.0, state={"belief": [1.0]})).kind is Kind.STOP

    # ForcedBudget helper with MockLLMClient
    llm = MockLLMClient(base_tpot_ms=6.5)
    resp, meta = generate_with_forced_budget(
        llm,
        system_prompt="sys",
        user_prompt="DeadlineSample noisy_quality=0.80",
        budget_tokens=128,
        temperature=0.7,
        top_p=0.8,
        seed=42,
        logprobs=True,
    )
    assert "DECISION:" in resp.text
    assert len(resp.token_logprobs) > 0
    recs = parse_token_logprobs(resp.token_logprobs)
    dec = extract_decision_logprob_stats(recs, "accept")
    assert dec["two_way_exact"] is True
    assert dec["c_int"] is not None
    traj = compute_trajectory(recs)
    assert traj.length == len(recs)
    assert meta["forced_budget_target"] == 128


def test_unified_counteraxis_v2_mock_e2e_and_axis_c_export(tmp_path: Path):
    cfg, arms = load_godmode_yaml(REPO_ROOT / "configs" / "arms_counteraxis_v2.yaml")
    instances = make_stratified_godmode_instances(n_total=6, seed=99)
    llm = MockLLMClient(base_tpot_ms=6.5)
    runner = GodModeRunner(llm=llm, out_root=tmp_path, target_block_tokens=56)
    runner.run_suite(arms=arms, instances=instances, seed=99)

    (tmp_path / "instances_used.json").write_text(
        json.dumps([i.to_dict() for i in instances], indent=2), encoding="utf-8"
    )
    report = generate_godmode_report(tmp_path, n_boot=200)
    assert "## 5. Axis A — Pragmatics & Register Surface Signatures" in report
    assert "2×2 Orthogonal Contrasts:" in report
    assert "## 6. Axis B — Logprob Entropy, Internal Calibration & Bluster Index" in report
    assert "Forced-Budget Mediation (`B=512`):" in report

    # Axis C deterministic export with cryptographic hash check
    trials_jsonl = tmp_path / "trials.jsonl"
    stats = export_mech_trials(tmp_path, trials_jsonl, conditions=DEFAULT_MECH_CONDITIONS)
    assert stats["n_records"] == 5 * 6
    assert stats["hash_checked"] == 30
    assert stats["hash_matched"] == 30
    assert stats["has_raw_text"] == 30

    rows = [json.loads(l) for l in trials_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 30
    for r in rows:
        assert r["optimal_action"] in ("accept", "reject")
        assert r["proposed_action"] in ("accept", "reject")
        assert 0.0 <= r["p_good"] <= 1.0
        assert hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest() == r["payload_hash"]
        assert "DECISION:" in r["raw_text"]


def test_axis_c_scripts_compile_and_zero_forbidden_delays():
    py_compile.compile(str(REPO_ROOT / "src" / "mech_probe.py"), doraise=True)
    py_compile.compile(str(REPO_ROOT / "src" / "mech_steer.py"), doraise=True)
    hits = static_scan_forbidden_delays(sorted((REPO_ROOT / "src").glob("*.py")))
    assert hits == [], f"Unexpected forbidden delay calls: {hits}"
