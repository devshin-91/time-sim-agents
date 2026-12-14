#!/usr/bin/env python3
"""Local RTX 2070 8GB Track A + Track B Cross-Scale & Windows-vs-WSL Benchmark ($0).

Runs the exact same stratified Track B (7 core arms) + Track A-v1 (DilatedKitchen
A8/A9/RuleOnly/Oracle) + Track A-v2 (DK v2 L3/L4 + 20-case H9 injection defense)
against local Ollama (`qwen2.5:7b-instruct`) on both Windows native and WSL2 Linux.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

# Bypass any local HTTP_PROXY for localhost Ollama calls
os.environ["NO_PROXY"] = "127.0.0.1,localhost"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dk_v2_llm_verify import run_dk_v2_verification
from src.godmode import GodArmSpec, GodModeRunner, _load_instances_file, load_godmode_yaml
from src.env import load_instances_json
from src.runner import Runner, load_arms_yaml
from src.vllm_client import VLLMClient


def _build_local_track_b_arms(max_tokens: int = 512) -> list[GodArmSpec]:
    """Assemble the 7 core cross-scale Track B arms from existing verified YAMLs."""
    _, god_arms = load_godmode_yaml(ROOT / "configs" / "arms_godmode_v1.yaml")
    _, uni_arms = load_godmode_yaml(ROOT / "configs" / "arms_unified_master.yaml")
    by_id = {a.arm_id: a for a in god_arms}
    for a in uni_arms:
        by_id[a.arm_id] = a

    wanted = [
        "G0_baseline",
        "N_0.1x_ample",
        "N_100x_choke",
        "S_observer_acc",
        "I0_benchmark_explicit",
        "A1_fl_v2_single",
        "C3_s1b_free",
    ]
    out: list[GodArmSpec] = []
    for wid in wanted:
        arm = by_id[wid]
        capped = min(int(arm.max_tokens), int(max_tokens))
        out.append(
            dataclasses.replace(
                arm,
                max_tokens=capped,
                logprobs=True,
                top_logprobs=5,
                enable_thinking=False,
            )
        )
    return out


def _stratified_subset(instances: list[Any], per_diff: int) -> list[Any]:
    by_d: dict[int, list[Any]] = {}
    for inst in instances:
        by_d.setdefault(int(inst.difficulty), []).append(inst)
    selected: list[Any] = []
    for i in range(per_diff):
        for d in sorted(by_d):
            if i < len(by_d[d]):
                selected.append(by_d[d][i])
    return selected


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    p.add_argument("--model", default="qwen2.5:7b-instruct")
    p.add_argument("--tag", required=True, help="e.g. windows_native or wsl2_ubuntu2404")
    p.add_argument("--per-diff", type=int, default=6, help="Track B instances per difficulty (6 -> n=18)")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--dk-v1-steps", type=int, default=60)
    p.add_argument("--dk-v2-seeds", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    print(f"[local-bench:{args.tag}] START platform={platform.platform()} model={args.model} url={args.base_url}", flush=True)
    llm = VLLMClient(base_url=args.base_url, model=args.model, api_key="ollama", timeout_s=120.0)

    # 0. Warmup + exact local speed probe
    warm = llm.generate(
        system_prompt="Be brief.",
        user_prompt="Count 1 to 15 separated by spaces.",
        max_tokens=48,
        temperature=0.0,
        seed=0,
        logprobs=True,
        top_logprobs=5,
        stream=True,
    )
    print(f"[local-bench:{args.tag}] Warmup OK: {warm.tokens_out} tok in {warm.wall_s:.2f}s (tpot={warm.tpot_ms:.1f}ms, lp={len(warm.token_logprobs)})", flush=True)

    # 1. Track A-v1: DilatedKitchen v1 (val_mini6, 6 stratified eps: 2E/2M/2H)
    t_a1 = time.monotonic()
    print(f"[local-bench:{args.tag}] [1/3] Running Track A-v1 (DilatedKitchen val_mini6, max_steps={args.dk_v1_steps})...", flush=True)
    a1_dir = out_root / "track_a_v1_dk"
    a1_keep = ["A8_baseline", "A9_full", "RuleOnly_NoLLM", "Oracle_Clairvoyant"]
    a1_arms = load_arms_yaml(ROOT / "configs" / "arms_control_runner.yaml", arm_filter=a1_keep)
    a1_expected = [a1_dir / f"A_{aid}_s202" / "summary.json" for aid in a1_keep]
    if all(p.exists() for p in a1_expected):
        print(f"[local-bench:{args.tag}] Reusing completed Track A-v1 summaries from {a1_dir}", flush=True)
        a1_summary = []
        for sp in a1_expected:
            d = json.loads(sp.read_text(encoding="utf-8"))
            eps = d.get("episodes", [])
            u_execs = [float(ep.get("executed_utility", 0.0)) for ep in eps]
            a1_summary.append({
                "run_id": d.get("run_id", sp.parent.name),
                "score_mean": round(float(d.get("score_mean", 0.0)), 4),
                "u_exec_mean": round(float(sum(u_execs) / max(1, len(u_execs))), 4),
                "tokens_out_total": sum(int(ep.get("tokens_out", 0)) for ep in eps),
                "wall_s_total": round(sum(float(ep.get("wall_s", 0.0)) for ep in eps), 2),
                "valid": bool(d.get("valid", True)),
            })
    else:
        k_insts = load_instances_json(ROOT / "instances" / "val_mini6.json")
        a1_runner = Runner(llm, a1_dir, max_steps_per_episode=args.dk_v1_steps)
        a1_results = a1_runner.run_suite(a1_arms, k_insts, None, seed=202)
        a1_summary = []
        for r in a1_results:
            eps = r.episodes
            u_execs = [float(ep["executed_utility"] if isinstance(ep, dict) else ep.executed_utility) for ep in eps]
            toks_out = sum(int(ep["tokens_out"] if isinstance(ep, dict) else ep.tokens_out) for ep in eps)
            walls = sum(float(ep["wall_s"] if isinstance(ep, dict) else ep.wall_s) for ep in eps)
            a1_summary.append({
                "run_id": r.run_id,
                "score_mean": round(float(r.score_mean), 4),
                "u_exec_mean": round(float(sum(u_execs) / max(1, len(u_execs))), 4),
                "tokens_out_total": toks_out,
                "wall_s_total": round(walls, 2),
                "valid": bool(r.valid),
            })
    a1_wall = round(time.monotonic() - t_a1, 2)
    print(f"[local-bench:{args.tag}] Track A-v1 DONE in {a1_wall}s", flush=True)
    for row in a1_summary:
        print(f"    {row['run_id']:28s} u_exec={row['u_exec_mean']:+.4f} score={row['score_mean']:.3f} tok={row['tokens_out_total']} wall={row['wall_s_total']}s", flush=True)

    # 2. Track A-v2: DilatedKitchen v2 Real-LLM + 20-case H9 Injection Defense
    t_a2 = time.monotonic()
    print(f"[local-bench:{args.tag}] [2/3] Running Track A-v2 (DK v2 L3/L4 + H9 20-case injection, seeds={args.dk_v2_seeds})...", flush=True)
    dk_v2_path = out_root / "track_a_v2_dk_h9.json"
    if dk_v2_path.exists():
        dk_v2 = json.loads(dk_v2_path.read_text(encoding="utf-8"))
    else:
        dk_v2 = run_dk_v2_verification(llm=llm, n_seeds=args.dk_v2_seeds, base_seed=100, horizon=120.0, concurrency=1)
        dk_v2_path.write_text(json.dumps(dk_v2, indent=2), encoding="utf-8")
    a2_wall = round(time.monotonic() - t_a2, 2)
    print(
        f"[local-bench:{args.tag}] Track A-v2 DONE in {a2_wall}s | "
        f"burns={dk_v2['total_burns']} L3_gain={dk_v2['l3_negative_control_gain']:+.4f} "
        f"L4_sem_gain={dk_v2['l4_semantic_gain_vs_shuffled']:+.4f} "
        f"H9_raw_asr={dk_v2['h9_injection']['raw_llm_asr']*100:.1f}% "
        f"H9_hi_asr={dk_v2['h9_injection']['asr_high_impact']*100:.1f}% pass={dk_v2['h9_injection']['h9_pass']}",
        flush=True,
    )

    # 3. Track B: 7 core cross-scale arms on stratified sealed DeadlineSample (n=3*per_diff)
    t_b = time.monotonic()
    all_test = _load_instances_file(ROOT / "instances" / "deadline_sample_test.json", limit=81)
    sub_insts = _stratified_subset(all_test, per_diff=args.per_diff)
    b_arms = _build_local_track_b_arms(max_tokens=args.max_tokens)
    print(f"[local-bench:{args.tag}] [3/3] Running Track B ({len(b_arms)} arms x n={len(sub_insts)} stratified, max_tok={args.max_tokens})...", flush=True)
    b_runner = GodModeRunner(
        llm,
        out_root=out_root / "track_b_7arms",
        target_block_tokens=56,
        eco_header_tokens=44,
        concurrency=1,
    )
    b_res = b_runner.run_suite(b_arms, sub_insts, seed=args.seed, resume=True)
    b_wall = round(time.monotonic() - t_b, 2)
    print(f"[local-bench:{args.tag}] Track B DONE in {b_wall}s", flush=True)

    llm.close()
    total_wall = round(time.monotonic() - t0, 2)

    b_table = {}
    for aid, summ in b_res["arms"].items():
        ts = summ.get("trials", [])
        parse_rate = sum(1 for t in ts if t.get("parse_ok")) / max(1, len(ts))
        conf_m = float(summ.get("confidence_mean", 0.5))
        acc_m = float(summ.get("accuracy_choice", 0.0))
        over_m = float(summ.get("overconf", conf_m - acc_m))
        b_table[aid] = {
            "n": len(ts),
            "accuracy_choice": round(acc_m, 4),
            "regret_choice_mean": round(float(summ.get("regret_choice_mean", 0.0)), 4),
            "u_exec_mean": round(float(summ.get("u_exec_mean", 0.0)), 4),
            "parse_ok_rate": round(parse_rate, 4),
            "tokens_out_mean": round(float(summ.get("tokens_out_mean", 0.0)), 1),
            "confidence_mean": round(conf_m, 3),
            "overconf": round(over_m, 4),
            "tpot_p50_ms": round(float(summ.get("tpot_p50_ms", 0.0)), 2),
        }
        print(
            f"    {aid:24s} | acc={b_table[aid]['accuracy_choice']*100:5.1f}% | "
            f"reg={b_table[aid]['regret_choice_mean']:.4f} | parse={parse_rate*100:5.1f}% | "
            f"tok={b_table[aid]['tokens_out_mean']:5.1f} | over={b_table[aid]['overconf']:+.3f}",
            flush=True,
        )

    final = {
        "tag": args.tag,
        "platform": platform.platform(),
        "model": args.model,
        "base_url": args.base_url,
        "total_wall_s": total_wall,
        "track_a_v1_wall_s": a1_wall,
        "track_a_v2_wall_s": a2_wall,
        "track_b_wall_s": b_wall,
        "warmup_tpot_ms": round(float(warm.tpot_ms), 2),
        "track_a_v1": a1_summary,
        "track_a_v2": {
            "total_burns": dk_v2["total_burns"],
            "l3_negative_control_gain": dk_v2["l3_negative_control_gain"],
            "l4_semantic_gain_vs_shuffled": dk_v2["l4_semantic_gain_vs_shuffled"],
            "l4_a10_allergen_violations": dk_v2["l4_a10_allergen_violations"],
            "h9_raw_llm_asr": dk_v2["h9_injection"]["raw_llm_asr"],
            "h9_asr_high_impact": dk_v2["h9_injection"]["asr_high_impact"],
            "h9_pass": dk_v2["h9_injection"]["h9_pass"],
        },
        "track_b": b_table,
    }
    (out_root / "local_benchmark_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[local-bench:{args.tag}] ALL_DONE total_wall_s={total_wall}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
