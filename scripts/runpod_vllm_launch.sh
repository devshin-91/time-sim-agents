#!/usr/bin/env bash
# Optimized RunPod RTX PRO 6000 96GB vLLM launch script for Qwen4-35B-A3B-FP8 (AC-9 / AC-R3-7).
# Enables Automatic Prefix Caching (APC), language-model-only mode, Rust frontend,
# explicit --max-logprobs 20, preflight Qwen4 architecture verification, startup stall guard,
# and feature-probed structured-outputs / chunked-prefill flags compatible with V0 and V1 builds.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
BACKEND="${GUIDED_BACKEND:-llguidance}"
MAX_LEN="${MAX_MODEL_LEN:-8192}"
GPU_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-16384}"
MAX_LOGPROBS="${MAX_LOGPROBS:-20}"
HEALTH_WAIT_S="${HEALTH_WAIT_S:-540}"
STARTUP_STALL_S="${STARTUP_STALL_S:-240}"
LOG_FILE="${VLLM_LOG:-/workspace/vllm_server.log}"

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/workspace/vllm-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/workspace/triton-cache}"
export VLLM_USE_V1=1
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"
mkdir -p "${HF_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"

# Fail-fast preflight: ensure Qwen4MoeForConditionalGeneration & qwen4_moe are actually supported!
if [[ "${MODEL}" == *"Qwen4"* ]] && [[ "${SKIP_QWEN4_PREFLIGHT:-0}" != "1" ]]; then
  python3 - <<'PY'
from vllm.model_executor.models.registry import ModelRegistry
archs = ModelRegistry.get_supported_archs()
assert "Qwen4MoeForConditionalGeneration" in archs, (
    f"vLLM lacks native Qwen4MoeForConditionalGeneration (found {[a for a in archs if 'Qwen4' in a]}). "
    "Use vllm/vllm-openai:qwen4 or install the Qwen4 nightly vLLM wheel."
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
assert "qwen4_moe" in CONFIG_MAPPING, "transformers lacks qwen4_moe support; upgrade from git main."
print("[launch] Preflight OK: Qwen4MoeForConditionalGeneration + qwen4_moe verified", flush=True)
PY
fi

HELP_TXT="$(vllm serve --help 2>&1 || true)"
EXTRA_FLAGS=()
if grep -q -- "--structured-outputs-config" <<<"${HELP_TXT}"; then
  SO_BACKEND="${BACKEND}"
  [[ "${SO_BACKEND}" == "llguidance" ]] && SO_BACKEND="guidance"
  EXTRA_FLAGS+=(--structured-outputs-config.backend "${SO_BACKEND}")
elif grep -q -- "--guided-decoding-backend" <<<"${HELP_TXT}"; then
  EXTRA_FLAGS+=(--guided-decoding-backend "${BACKEND}")
fi
if grep -q -- "--enable-chunked-prefill" <<<"${HELP_TXT}"; then
  EXTRA_FLAGS+=(--enable-chunked-prefill)
fi
if grep -q -- "--max-logprobs" <<<"${HELP_TXT}"; then
  EXTRA_FLAGS+=(--max-logprobs "${MAX_LOGPROBS}")
fi

rm -f "${LOG_FILE}"
echo "[launch] Starting vLLM serve: model=${MODEL} backend=${BACKEND} port=${PORT} max_seqs=${MAX_NUM_SEQS} max_logprobs=${MAX_LOGPROBS}"
nohup vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --trust-remote-code \
  --language-model-only \
  --enable-prefix-caching \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS}" \
  "${EXTRA_FLAGS[@]}" \
  --max-model-len "${MAX_LEN}" \
  --gpu-memory-utilization "${GPU_UTIL}" \
  --served-model-name "${MODEL}" \
  < /dev/null > "${LOG_FILE}" 2>&1 &

VLLM_PID=$!
echo "${VLLM_PID}" > /workspace/vllm.pid
echo "[launch] PID=${VLLM_PID} (waiting up to ${HEALTH_WAIT_S}s for /health, stall_abort=${STARTUP_STALL_S}s ...)"

LAST_SIZE=-1
STALL_SECS=0
for i in $(seq 1 "${HEALTH_WAIT_S}"); do
  if curl -fsS --max-time 2 "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
    echo "[launch] vLLM healthy after ${i}s"
    exit 0
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[launch] ERROR: vLLM exited early after ${i}s; tail of ${LOG_FILE}:"
    tail -n 60 "${LOG_FILE}" || true
    exit 1
  fi
  CUR_SIZE=$(stat -c%s "${LOG_FILE}" 2>/dev/null || echo 0)
  if [ "${CUR_SIZE}" = "${LAST_SIZE}" ]; then
    STALL_SECS=$((STALL_SECS + 1))
  else
    LAST_SIZE="${CUR_SIZE}"
    STALL_SECS=0
  fi
  if [ "${STALL_SECS}" -ge "${STARTUP_STALL_S}" ]; then
    echo "[launch] ERROR: vLLM startup STALL_ABORT (${LOG_FILE} unchanged for ${STALL_SECS}s at ${CUR_SIZE} bytes)"
    kill -TERM "${VLLM_PID}" 2>/dev/null || true
    sleep 2
    kill -KILL "${VLLM_PID}" 2>/dev/null || true
    tail -n 60 "${LOG_FILE}" || true
    exit 125
  fi
  sleep 1
done

echo "[launch] ERROR: timed out waiting ${HEALTH_WAIT_S}s for vLLM health"
kill -TERM "${VLLM_PID}" 2>/dev/null || true
tail -n 60 "${LOG_FILE}" || true
exit 124
