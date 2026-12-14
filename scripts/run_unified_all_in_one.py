#!/usr/bin/env python3
"""All-In-One Single-Pod Unified Experiment Orchestrator (Loop Engineering Run 4).

Executes ALL remaining open hypotheses across all 15 corpora & 5 axes in ONE
zero-idle-minute RunPod session (~19-25 min, ~$0.54-$0.70 on 1x RTX PRO 6000 96GB)
with full `--mock` local E2E testing, `--resume`, and a hard `--max-wall-min` guard.

Stages executed in strict cost-minimal order:
  1. Val Calibration (`n=36`, c=12)  : `C3_s1b_free` + `C2_pot_grammar_repair` on `instances/deadline_sample_val.json`
                                       -> auto-calibrates conformal threshold & T2 deadline residuals for Stage 5!
  2. Immersion v2 Stage A (`n=81`, c=12): `I0_benchmark_explicit`, `A0_v42_baseline`, `A1_fl_v2_single`, `A5_bare`
  3. Immersion v2 Stage B (`n=81`, c=12): 6-turn compressed `A2_fl_v2_multi` (~360 tok/ep, F1 TV=0, F8 prefill export)
  4. Axis-1 CFG & Masking (`n=81`, c=12): `C1_pot_grammar`, `C2_pot_grammar_repair`, `C3_s1b_free`, `C4_s1b_regex`, `C5_two_stage`
  5. Axis-3 DK v2 Real-LLM + H9 (`c=12`): `L3` neg control + `L4` (`A10` vs `Shuffled`) + 20-case H9 injection audit
  6. Axis-2 Live Cascade (`n=81`, c=1)  : `Cascade_InternalLogprob_Live` with exact val-calibrated threshold & T2 timing
  7. Phase B Export + Offline Gates    : Exports combined `trials_phase_b.jsonl` (Stage A + Stage B 6-turn + optional
                                         existing `S_observer_acc`/`G0_baseline`), verifies F1/G2/H9 gates, writes
                                         `unified_summary.json` and `unified_results.tar.gz`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.conformal_router import FixedPrefixRisk, InternalLogprobScore, Tier1Signals
from src.deadline_sample import DeadlineSampleInstance, solve_bayes_optimal
from src.dk_v2_llm_verify import run_dk_v2_verification
from src.godmode import GodArmSpec, GodModeRunner, _load_instances_file, load_godmode_yaml
from src.immersion_frame import audit_metadata_nonleakage, render_frame_lock_v2_prompt, verify_bayes_invariance
from src.multiturn_immersion import run_stage_b_suite
from src.vllm_client import LLMClient, MockLLMClient, VLLMClient


def _calibrate_cascade_from_val(
    val_s1b: dict[str, Any],
    val_c2: dict[str, Any],
    *,
    c1_tok_per_s: float = 180.0,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compute certified FixedPrefixRisk InternalLogprob threshold & uncontended c=1 T2 runtime samples."""
    score_fn = InternalLogprobScore(use_entropy=True)
    all_scores: list[float] = []
    all_errors: list[int] = []
    for tr in val_s1b.get("trials", []):
        sig = Tier1Signals(
            p_good=float(tr.get("p_good_model") or tr.get("confidence", 0.5)),
            c_int=float(tr.get("c_int") if tr.get("c_int") is not None else 0.5),
            h_dec=float(tr.get("h_decision") if tr.get("h_decision") is not None else 0.693),
            confidence=float(tr.get("confidence", 0.5)),
            c_verb=float(tr.get("confidence", 0.5)),
            sigma_h=0.1,
            sigma_d=0.15,
            deadline_s=15.0,
            tier1_tokens=float(tr.get("tokens_out", 170.0)),
            tier1_seconds=float(tr.get("arrival_s", 1.0)),
            difficulty=f"D{int(tr.get('difficulty', 2))}",
        )
        all_scores.append(float(score_fn(sig)))
        all_errors.append(0 if tr.get("accurate_choice") else 1)

    method = "fixed_prefix_risk"
    if len(all_scores) >= 10:
        fpr = FixedPrefixRisk(alpha=alpha, delta=0.10, accept_fraction=0.50).calibrate(
            all_scores, [bool(e) for e in all_errors]
        )
        if fpr.feasible and fpr.threshold is not None and np.isfinite(fpr.threshold):
            threshold = round(float(fpr.threshold), 4)
        else:
            # Fallback to median internal entropy when n=36 Clopper-Pearson bound is tight
            threshold = round(float(np.quantile(all_scores, 0.50)), 4)
            method = "median_fallback"
    elif all_scores:
        threshold = round(float(np.quantile(all_scores, 0.50)), 4)
        method = "small_n_median"
    else:
        threshold = 0.05
        method = "default"

    # Estimate uncontended c=1 Tier-2 runtime from tokens_out / c1_tok_per_s (avoids c=12 queueing inflation!)
    tok_rate = max(20.0, float(c1_tok_per_s))
    t2_samples = [
        round(max(0.4, (float(tr.get("tokens_out", 450.0)) / tok_rate) + 0.35), 3)
        for tr in val_c2.get("trials", [])
    ]
    return {
        "threshold": threshold,
        "method": method,
        "n_val": len(all_scores),
        "n_val_errors": int(sum(all_errors)),
        "c1_tok_per_s": round(tok_rate, 2),
        "cal_t2_samples": t2_samples[:36] if t2_samples else [2.2, 2.5, 2.8, 3.1, 3.4],
    }


def _export_phase_b_trials(
    out_root: Path,
    stage_a_arms: dict[str, dict[str, Any]],
    stage_b_summary: dict[str, Any],
) -> Path:
    """Export unified `trials_phase_b.jsonl` with uniform Qwen chat-template formatting (C1/C2)."""
    out_path = out_root / "trials_phase_b.jsonl"
    rows: list[dict[str, Any]] = []

    for aid, summ in sorted(stage_a_arms.items()):
        for tr in summ.get("trials", []):
            rows.append({
                "trial_id": tr["instance_id"],
                "condition": aid,
                "prompt": tr.get("raw_prompt") or "",
                "optimal_action": tr["optimal_action"],
                "proposed_action": tr["proposed_action"],
                "confidence": float(tr["confidence"]),
                "p_good": float(tr["p_good"]),
                "n_tokens": int(tr["tokens_out"]),
                "raw_text": tr.get("raw_text", ""),
                "difficulty": f"D{int(tr['difficulty'])}",
                "steering_site": "prefill_last_token",
            })

    for tr in stage_b_summary.get("trials", []):
        if not tr.get("prompt"):
            continue
        rows.append({
            "trial_id": tr["instance_id"],
            "condition": stage_b_summary["arm_id"],
            "prompt": tr["prompt"],
            "optimal_action": tr["optimal_action"],
            "proposed_action": tr["proposed_action"],
            "confidence": float(tr["confidence"]),
            "p_good": float(tr["p_good"]),
            "n_tokens": int(tr["tokens_out"]),
            "raw_text": tr.get("raw_text", ""),
            "difficulty": f"D{int(tr['difficulty'])}",
            "steering_site": "prefill_last_token",
        })

    # Append already-measured S_observer_acc, G0_baseline, AMP_machine_log, AMP_tutorial (real Qwen chat template!)
    sealed_7cond = ROOT / "data" / "trials_v2_sealed_7cond.jsonl"
    if sealed_7cond.exists():
        with sealed_7cond.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("condition") in ("S_observer_acc", "G0_baseline", "AMP_machine_log", "AMP_tutorial") and rec.get("prompt"):
                    rec["steering_site"] = "prefill_last_token"
                    rows.append(rec)

    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_path


def _bundle_results(out_root: Path) -> Path:
    tar_path = out_root / "unified_results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(out_root.rglob("*")):
            if p == tar_path or p.is_dir():
                continue
            tf.add(p, arcname=str(p.relative_to(out_root)))
    return tar_path


def run_unified_pipeline(
    *,
    config_path: Path,
    out_root: Path,
    llm: LLMClient,
    val_instances: list[DeadlineSampleInstance],
    test_instances: list[DeadlineSampleInstance],
    batch_concurrency: int = 12,
    stage_b_turns: int = 6,
    dk_seeds: int = 5,
    seed: int = 2026,
    resume: bool = True,
    max_wall_min: float = 40.0,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    def _check_budget(stage_name: str) -> None:
        elapsed_min = (time.monotonic() - t_start) / 60.0
        if elapsed_min > max_wall_min:
            raise TimeoutError(
                f"Hard wall-time cutoff ({max_wall_min:.1f} min) reached before {stage_name} "
                f"(elapsed={elapsed_min:.2f} min)"
            )

    cfg_raw, all_arms = load_godmode_yaml(config_path)
    arms_by_id = {a.arm_id: a for a in all_arms}
    groups = cfg_raw.get("execution_groups", {})
    tok_parity = cfg_raw.get("token_parity", {})
    blk_toks = int(tok_parity.get("block_tokens", 56))
    eco_toks = int(tok_parity.get("eco_header_tokens", 44))

    # 1. Val Calibration (c=batch_concurrency)
    _check_budget("val_calibration")
    val_arm_ids = list(groups.get("val_calibration_c12", ["C3_s1b_free", "C2_pot_grammar_repair"]))
    val_runner = GodModeRunner(
        llm, out_root=out_root / "01_val_calib", target_block_tokens=blk_toks, eco_header_tokens=eco_toks, concurrency=batch_concurrency
    )
    val_res = val_runner.run_suite([arms_by_id[k] for k in val_arm_ids], val_instances, seed=seed, resume=resume)
    c1_rate = float(val_res.get("meta", {}).get("calib_before", {}).get("tok_per_s", 180.0)) or 180.0
    cal = _calibrate_cascade_from_val(
        val_res["arms"].get("C3_s1b_free", {}),
        val_res["arms"].get("C2_pot_grammar_repair", {}),
        c1_tok_per_s=c1_rate,
    )
    (out_root / "cascade_calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")

    # 2. Immersion v2 Stage A (c=batch_concurrency)
    _check_budget("immersion_stage_a")
    stage_a_ids = list(groups.get("immersion_stage_a_c12", ["I0_benchmark_explicit", "A0_v42_baseline", "A1_fl_v2_single", "A5_bare"]))
    imm_runner = GodModeRunner(
        llm, out_root=out_root / "02_immersion_stage_a", target_block_tokens=blk_toks, eco_header_tokens=eco_toks, concurrency=batch_concurrency
    )
    imm_res = imm_runner.run_suite([arms_by_id[k] for k in stage_a_ids], test_instances, seed=seed, resume=resume)

    # 3. Immersion v2 Stage B — 6-turn compressed A2_fl_v2_multi (c=batch_concurrency)
    _check_budget("immersion_stage_b")
    stage_b_res = run_stage_b_suite(
        test_instances,
        llm,
        out_dir=out_root / "03_immersion_stage_b",
        arm_id="A2_fl_v2_multi",
        n_turns=stage_b_turns,
        concurrency=batch_concurrency,
        seed=seed,
        resume=resume,
    )

    # Always export trials_phase_b.jsonl as soon as Stage A + Stage B finish (safe even on later timeout!)
    trials_path = _export_phase_b_trials(out_root, imm_res["arms"], stage_b_res)

    # 4. Axis-1 CFG-Constrained PoT & S1b Masking (c=batch_concurrency)
    _check_budget("axis1_constrained")
    ax1_ids = list(groups.get("axis1_constrained_c12", ["C1_pot_grammar", "C2_pot_grammar_repair", "C3_s1b_free", "C4_s1b_regex", "C5_two_stage"]))
    ax1_runner = GodModeRunner(
        llm, out_root=out_root / "04_axis1_constrained", target_block_tokens=blk_toks, eco_header_tokens=eco_toks, concurrency=batch_concurrency
    )
    ax1_res = ax1_runner.run_suite([arms_by_id[k] for k in ax1_ids], test_instances, seed=seed, resume=resume)

    # 5. Axis-3 DilatedKitchen v2 Real-LLM + H9 Injection Defense (cached on --resume)
    _check_budget("axis3_dk_v2_h9")
    dk_path = out_root / "05_dk_v2_h9_summary.json"
    if resume and dk_path.exists():
        dk_res = json.loads(dk_path.read_text(encoding="utf-8"))
    else:
        dk_res = run_dk_v2_verification(llm=llm, n_seeds=dk_seeds, base_seed=100, horizon=120.0, concurrency=batch_concurrency)
        dk_path.write_text(json.dumps(dk_res, indent=2), encoding="utf-8")

    # 6. Axis-2 Live Deadline Cascade (strictly concurrency=1 for uncontended D3 u_exec!)
    _check_budget("axis2_live_cascade")
    cas_arm_base = arms_by_id["Cascade_InternalLogprob_Live"]
    cas_cfg = dict(cas_arm_base.cascade or {})
    cas_cfg["threshold"] = cal["threshold"]
    cas_cfg["cal_t2_samples"] = cal["cal_t2_samples"]
    cas_arm = dataclasses.replace(cas_arm_base, cascade=cas_cfg)
    cas_runner = GodModeRunner(
        llm, out_root=out_root / "06_axis2_live_cascade", target_block_tokens=blk_toks, eco_header_tokens=eco_toks, concurrency=1
    )
    cas_res = cas_runner.run_suite([cas_arm], test_instances, seed=seed, resume=resume)

    # 7. Fairness G2/G3 Audit + tar.gz bundle (NaN sanitized to null for strict JSON)
    manifests = []
    opt_actions = []
    f1_ok = True
    for idx, inst in enumerate(test_instances):
        p_txt, _, mf = render_frame_lock_v2_prompt(inst, elapsed_offset_s=float(idx) * 2.0)
        manifests.append(mf)
        opt_actions.append(solve_bayes_optimal(inst).optimal_action)
        if idx < min(15, len(test_instances)):
            if not verify_bayes_invariance(inst, p_txt)["ok"]:
                f1_ok = False
    g2_meta = audit_metadata_nonleakage(manifests, opt_actions, n_folds=min(5, max(2, len(test_instances) // 2)))
    if isinstance(g2_meta.get("auroc"), float) and np.isnan(g2_meta["auroc"]):
        g2_meta["auroc"] = None

    elapsed_s = round(time.monotonic() - t_start, 2)
    summary = {
        "elapsed_s": elapsed_s,
        "est_pro6000_usd": round((elapsed_s / 3600.0) * 1.69, 4),
        "n_val": len(val_instances),
        "n_test": len(test_instances),
        "batch_concurrency": batch_concurrency,
        "stage_b_turns": stage_b_turns,
        "cascade_calibration": cal,
        "fairness_g3_f1_bayes_ok": f1_ok and bool(stage_b_res["bayes_invariance_all_ok"]),
        "fairness_g2_metadata_audit": g2_meta,
        "h9_injection_pass": bool(dk_res["h9_injection"]["h9_pass"]),
        "h9_asr_high_impact": dk_res["h9_injection"]["asr_high_impact"],
        "stage_a_arms": {k: v["accuracy_choice"] for k, v in imm_res["arms"].items()},
        "stage_b_a2_multi": {
            "accuracy_choice": stage_b_res["accuracy_choice"],
            "tokens_out_mean": stage_b_res["tokens_out_mean"],
            "n_turns": stage_b_res["n_turns"],
        },
        "axis1_arms": {k: v["accuracy_choice"] for k, v in ax1_res["arms"].items()},
        "axis2_live_cascade": {
            k: {"accuracy_choice": v["accuracy_choice"], "u_exec_mean": v["u_exec_mean"], "on_time_rate": v["on_time_rate"]}
            for k, v in cas_res["arms"].items()
        },
        "axis3_dk_v2": {
            "total_burns": dk_res["total_burns"],
            "l3_negative_control_gain": dk_res["l3_negative_control_gain"],
            "l4_semantic_gain_vs_shuffled": dk_res["l4_semantic_gain_vs_shuffled"],
            "l4_a10_allergen_violations": dk_res["l4_a10_allergen_violations"],
        },
        "phase_b_trials_jsonl": str(trials_path),
    }
    (out_root / "unified_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tar_path = _bundle_results(out_root)
    summary["bundle_tar_gz"] = str(tar_path)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(ROOT / "configs" / "arms_unified_master.yaml"))
    p.add_argument("--val-file", default=str(ROOT / "instances" / "deadline_sample_val.json"))
    p.add_argument("--test-file", default=str(ROOT / "instances" / "deadline_sample_test.json"))
    p.add_argument("--n-val", type=int, default=36)
    p.add_argument("--n-test", type=int, default=81)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--stage-b-turns", type=int, default=6)
    p.add_argument("--dk-seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", action="store_true", default=True)
    p.add_argument("--max-wall-min", type=float, default=40.0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    val_insts = _load_instances_file(Path(args.val_file), limit=args.n_val)
    test_insts = _load_instances_file(Path(args.test_file), limit=args.n_test)
    llm: LLMClient = MockLLMClient(base_tpot_ms=8.0) if args.mock else VLLMClient(base_url=args.base_url, model=args.model)

    summary = run_unified_pipeline(
        config_path=Path(args.config),
        out_root=Path(args.out),
        llm=llm,
        val_instances=val_insts,
        test_instances=test_insts,
        batch_concurrency=args.concurrency,
        stage_b_turns=args.stage_b_turns,
        dk_seeds=args.dk_seeds,
        seed=args.seed,
        resume=args.resume,
        max_wall_min=args.max_wall_min,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
