"""Run the Track B core arms on the label-balanced v2 instances, nothing else.

This is step 4 of ``run_unified_ab_suite`` (``src/unified_track_ab.py``) on its own:
same arm specs (godmode_v1 + unified_master YAMLs), same ``max_tokens`` cap,
``logprobs=True, top_logprobs=5`` and default seed 2026. Track A, the validation
calibration and the two-tier agent are skipped, so this is not a full unified run.

Example (local Ollama):
    python scripts/run_track_b_v2.py --base-url http://127.0.0.1:11434/v1 \
        --model qwen2.5:7b-instruct --out results/v2_local_qwen2.5-7b/track_b
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import track_b_baselines  # noqa: E402
from src.godmode import GodModeRunner, load_godmode_yaml  # noqa: E402
from src.statistical_power import generate_balanced_track_b_instances  # noqa: E402
from src.unified_track_ab import normalize_track_b_record  # noqa: E402
from src.vllm_client import LLMClient, MockLLMClient, VLLMClient  # noqa: E402

CORE_ARMS = ("G0_baseline", "I0_benchmark_explicit", "A1_fl_v2_single", "C3_s1b_free")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--n", type=int, default=243, help="v2 instance count (multiple of 3)")
    ap.add_argument("--arms", nargs="*", default=list(CORE_ARMS))
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    insts = generate_balanced_track_b_instances(args.n)
    (out / "instances_used.json").write_text(json.dumps([i.to_dict() for i in insts], indent=2), encoding="utf-8")
    (out / "baselines.json").write_text(json.dumps(track_b_baselines(insts), indent=2), encoding="utf-8")

    _, uni_arms = load_godmode_yaml(ROOT / "configs" / "arms_unified_master.yaml")
    _, god_arms = load_godmode_yaml(ROOT / "configs" / "arms_godmode_v1.yaml")
    by_id = {a.arm_id: a for a in god_arms}
    for a in uni_arms:
        by_id[a.arm_id] = a
    arms = [
        dataclasses.replace(by_id[k], max_tokens=min(int(by_id[k].max_tokens), args.max_tokens), logprobs=True, top_logprobs=5)
        for k in args.arms
    ]

    llm: LLMClient = MockLLMClient(base_tpot_ms=8.0) if args.mock else VLLMClient(base_url=args.base_url, model=args.model)
    try:
        res = GodModeRunner(llm, out_root=out / "arms", concurrency=args.concurrency).run_suite(
            arms, insts, seed=args.seed, resume=args.resume
        )
    finally:
        if hasattr(llm, "close"):
            llm.close()

    records = [dataclasses.asdict(normalize_track_b_record(res["arms"][k])) for k in args.arms]
    summary = {
        "model": "mock" if args.mock else args.model,
        "base_url": None if args.mock else args.base_url,
        "track_b_version": "v2",
        "n": len(insts),
        "seed": args.seed,
        "arms": records,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
