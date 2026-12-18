#!/usr/bin/env python3
"""RealCodeIncidentTriage format x warning-strength 2x2 run (v2 leak-free instances by default).

Writes <out>/triage_factorial.json (cells, template-clustered contrasts, per-row records)
and <out>/baselines.json (zero-token reference rows and the leak audit for the same instances).

    # offline pipeline check ($0)
    python scripts/run_triage_factorial.py --mock --out runs/triage_factorial_mock
    # live, against a vLLM server
    python scripts/run_triage_factorial.py --base-url http://127.0.0.1:8000/v1 \
        --model Qwen/Qwen4-35B-A3B-FP8 --concurrency 12 --out runs/triage_factorial_qwen
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import triage_baselines  # noqa: E402
from src.leak_audit import CONTEXT_FIELDS, audit_triage  # noqa: E402
from src.real_world_triage import (  # noqa: E402
    generate_triage_instances,
    generate_triage_instances_v2,
    run_triage_factorial,
)
from src.vllm_client import LLMClient, MockLLMClient, VLLMClient  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--version", choices=("v1", "v2"), default="v2")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=202605)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = generate_triage_instances_v2 if args.version == "v2" else generate_triage_instances
    insts = gen(n_total=args.n, seed=args.seed)
    (out / "baselines.json").write_text(
        json.dumps({"baselines": triage_baselines(insts), "leak_audit": audit_triage(insts, CONTEXT_FIELDS)}, indent=2),
        encoding="utf-8",
    )

    llm: LLMClient = MockLLMClient(base_tpot_ms=1.0) if args.mock else VLLMClient(base_url=args.base_url, model=args.model)
    try:
        res = run_triage_factorial(
            llm, n_instances=args.n, version=args.version, concurrency=args.concurrency, seed=args.seed
        )
    finally:
        if hasattr(llm, "close"):
            llm.close()
    (out / "triage_factorial.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"cells": res["cells"], "contrasts": res["contrasts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
