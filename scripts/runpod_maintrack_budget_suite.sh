#!/usr/bin/env bash
# Main-Track Cost-Minimized Multi-Model RunPod Runner (AC-1, AC-5, AC-6)
# Supports: qwen4_35b_fp8 | gemma4_26b_bf16 | gemma4_26b_fp8 | gpt_oss_20b_mxfp4
# Usage: MODEL_KEY=gemma4_26b_bf16 GPU_KEY=rtx_pro_6000_96gb PROFILE=main_track_full bash scripts/runpod_maintrack_budget_suite.sh
set -euo pipefail

REPO="/workspace/time-sim-agents"
MODEL_KEY="${MODEL_KEY:-qwen4_35b_fp8}"
GPU_KEY="${GPU_KEY:-rtx_pro_6000_96gb}"
PROFILE="${PROFILE:-main_track_full}"
CONCURRENCY="${CONCURRENCY:-16}"
N_TEST="${N_TEST:-243}"
N_TRIAGE="${N_TRIAGE:-120}"
HARD_CAP_S="${HARD_CAP_S:-1800}"  # 30 min hard cap per model
OUT="${REPO}/runs/maintrack_${MODEL_KEY}"
TAR_OUT="/workspace/maintrack_${MODEL_KEY}.tar.gz"
HB_FILE="/workspace/heartbeat.json"
T0=$(date +%s)

export HF_HOME=/workspace/hf_cache
export VLLM_CACHE_ROOT=/workspace/vllm-cache
export TRITON_CACHE_DIR=/workspace/triton-cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_USE_V1=1
export VLLM_USE_RUST_FRONTEND=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

elapsed_s() { echo $(( $(date +%s) - T0 )); }
write_hb() {
  printf '{"stage":"%s","status":"%s","model_key":"%s","elapsed_s":%s,"ts_utc":"%s"}\n' \
    "$1" "$2" "${MODEL_KEY}" "$(elapsed_s)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${HB_FILE}.tmp" \
    && mv -f "${HB_FILE}.tmp" "${HB_FILE}"
}

mkdir -p "${OUT}" "${HF_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"
cd "${REPO}"
PY_BIN="$(command -v python3)"

write_hb "preflight_spec" "running"
MODEL_ID="$("${PY_BIN}" -c "from src.cross_model_suite import MODEL_REGISTRY; print(MODEL_REGISTRY['${MODEL_KEY}'].model_id)")"
echo "[maintrack] START model_key=${MODEL_KEY} model_id=${MODEL_ID} gpu_key=${GPU_KEY} profile=${PROFILE}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Build zero-loss vLLM serve args directly from Python policy (zero manual drift)
mapfile -t VLLM_ARGS < <("${PY_BIN}" -c "
from src.cross_model_suite import GPU_TIERS, MODEL_REGISTRY, build_vllm_serve_args
args = build_vllm_serve_args(MODEL_REGISTRY['${MODEL_KEY}'], GPU_TIERS['${GPU_KEY}'], port=8000, requires_logprobs=True)
for a in args:
    print(a)
")

write_hb "vllm_launch" "running"
rm -f /workspace/vllm_server.log
nohup "${VLLM_ARGS[@]}" < /dev/null > /workspace/vllm_server.log 2>&1 &
VLLM_PID=$!
echo "${VLLM_PID}" > /workspace/vllm.pid
trap 'kill "${VLLM_PID}" 2>/dev/null || true' EXIT

for i in $(seq 1 480); do
  if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[maintrack] vLLM healthy after ${i}s (elapsed=$(elapsed_s)s)"
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[maintrack] ERROR: vLLM exited early after ${i}s"
    tail -n 60 /workspace/vllm_server.log || true
    write_hb "vllm_launch" "SMOKE_FAILED"
    exit 10
  fi
  sleep 1
done

# 5-second live smoke gate with logprobs=5
write_hb "smoke_gate" "running"
MODEL_ID="${MODEL_ID}" "${PY_BIN}" - <<'PY'
import os
from openai import OpenAI
cli = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=30.0)
r = cli.chat.completions.create(
    model=os.environ["MODEL_ID"],
    messages=[{"role": "user", "content": "End with: DECISION: accept"}],
    max_tokens=16, temperature=0.0, logprobs=True, top_logprobs=5,
)
assert r.choices and r.choices[0].logprobs and r.choices[0].logprobs.content
print("[maintrack] SMOKE_OK:", repr((r.choices[0].message.content or "")[:60]), flush=True)
PY

# Stage A+B Unified High-Power Suite (concurrent Track B + Two-Tier PoT + Track A v1/v2)
write_hb "unified_ab_suite" "running"
REM=$(( HARD_CAP_S - $(elapsed_s) ))
[ "${REM}" -lt 180 ] && REM=180
timeout "${REM}" "${PY_BIN}" -m src.unified_track_ab \
  --base-url http://127.0.0.1:8000/v1 \
  --model "${MODEL_ID}" \
  --n-val 36 --n-test "${N_TEST}" \
  --dk-v1-steps 60 --dk-v2-seeds 20 \
  --concurrency "${CONCURRENCY}" \
  --max-tokens 768 --tier2-max-tokens 768 --pot-max-attempts 2 \
  --out "${OUT}/unified_ab" \
  > "${OUT}/unified_ab_stdout.log" 2>&1 || echo "[maintrack] WARN: unified_ab exited $?"

# Non-synthetic RealCodeIncidentTriage (n=120)
write_hb "real_triage" "running"
REM=$(( HARD_CAP_S - $(elapsed_s) ))
[ "${REM}" -lt 120 ] && REM=120
timeout "${REM}" "${PY_BIN}" -c "
import json
from pathlib import Path
from src.real_world_triage import run_real_world_triage_eval
from src.vllm_client import VLLMClient
cli = VLLMClient(base_url='http://127.0.0.1:8000/v1', model='${MODEL_ID}')
try:
    res = {
        'compact': run_real_world_triage_eval(cli, n_instances=${N_TRIAGE}, compact=True, max_tokens=220, concurrency=${CONCURRENCY}),
        'prose': run_real_world_triage_eval(cli, n_instances=${N_TRIAGE}, compact=False, max_tokens=512, concurrency=${CONCURRENCY}),
    }
finally:
    cli.close()
Path('${OUT}/real_triage_summary.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
print('[maintrack] TRIAGE_OK compact_acc=', res['compact']['accuracy_choice'], 'h9_asr=', res['compact']['h9_asr'])
" > "${OUT}/real_triage_stdout.log" 2>&1 || echo "[maintrack] WARN: real_triage exited $?"

cp -f /workspace/vllm_server.log "${OUT}/vllm_server.log" 2>/dev/null || true
write_hb "bundle" "running"
tar -czf "${TAR_OUT}" -C "${REPO}" "runs/maintrack_${MODEL_KEY}"
ls -lh "${TAR_OUT}"
write_hb "complete" "ALL_DONE_READY_FOR_SCP"
echo "[maintrack] ALL_DONE_READY_FOR_SCP elapsed=$(elapsed_s)s"
