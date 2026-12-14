#!/usr/bin/env bash
# Standalone TPOT/TTFT calibration helper for RunPod vLLM server.
set -euo pipefail
BASE_URL="${1:-http://127.0.0.1:8000/v1}"
MODEL="${2:-policy}"
OUT="${3:-/workspace/runs/calibration.json}"
python -m src.runner calibrate --base-url "$BASE_URL" --model "$MODEL" --out "$OUT"
