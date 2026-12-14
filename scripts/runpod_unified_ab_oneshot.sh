#!/usr/bin/env bash
# 10-12 min Ultra-Low-Cost One-Shot RunPod Verification for Option A Unified Track A+B
# Applies ALL lessons from both sessions:
#   - Exact Qwen4 wheel URL (--no-deps --force-reinstall) to beat uv PEP-440 0.35.0 trap
#   - --break-system-packages --python $(command -v python3) on Ubuntu 24.04
#   - Fail-fast ModelRegistry + transformers qwen4_moe assert before vLLM launch
#   - No 34KB grammar (uses proven S1b compact slot + free PoT WarmASTSandbox)
#   - Hard 18-min wall cap + 5s live smoke gate + immediate tar.gz bundle
set -euo pipefail

REPO="/workspace/time-sim-agents"
OUT="${REPO}/runs/unified_ab_qwen4_35b"
TAR_OUT="/workspace/unified_ab_qwen4_35b.tar.gz"
HB_FILE="/workspace/heartbeat.json"
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
QWEN4_WHEEL="https://wheels.vllm.ai/1785f8e0df295c59def127fb84c3d0b771a113cd/vllm-0.35.0rc1.dev605%2Bg1785f8e0d-cp38-abi3-manylinux_2_28_x86_64.whl"
HARD_CAP_S=1080  # 18 min hard cap (<= $0.82 on $2.72/hr RTX PRO 6000)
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
  printf '{"stage":"%s","status":"%s","elapsed_s":%s,"ts_utc":"%s"}\n' \
    "$1" "$2" "$(elapsed_s)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${HB_FILE}.tmp" \
    && mv -f "${HB_FILE}.tmp" "${HB_FILE}"
}

mkdir -p "${OUT}" "${HF_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"
cd "${REPO}"
PY_BIN="$(command -v python3)"

write_hb "preflight_deps" "running"
echo "[oneshot] START $(date -u +%Y-%m-%dT%H:%M:%SZ) py=${PY_BIN} model=${MODEL}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if ! command -v uv >/dev/null 2>&1; then
  "${PY_BIN}" -m pip install --break-system-packages -q uv
fi

# 1. Install base deps + vllm if missing
"${PY_BIN}" - <<'PY'
import importlib.util, subprocess, sys
needed = [
    ("yaml", "pyyaml"), ("filelock", "filelock"), ("lark", "lark"),
    ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("hf_transfer", "hf_transfer"),
    ("openai", "openai"), ("httpx", "httpx"), ("vllm", "vllm"),
]
missing = [pkg for mod, pkg in needed if importlib.util.find_spec(mod) is None]
if missing:
    print("[oneshot] Installing missing:", missing, flush=True)
    subprocess.check_call(["uv", "pip", "install", "--python", sys.executable, "--break-system-packages", *missing])
PY

# 2. Beat PEP-440 trap: force-install exact verified Qwen4 wheel & git transformers (--no-deps)
if ! "${PY_BIN}" -c "from vllm.model_executor.models.registry import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()" 2>/dev/null; then
  echo "[oneshot] Installing exact verified Qwen4 vLLM wheel (--no-deps)..."
  uv pip install --python "${PY_BIN}" --break-system-packages --no-deps --force-reinstall "${QWEN4_WHEEL}"
fi
if ! "${PY_BIN}" -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" 2>/dev/null; then
  echo "[oneshot] Installing transformers git main (--no-deps)..."
  uv pip install --python "${PY_BIN}" --break-system-packages --no-deps "git+https://github.com/huggingface/transformers.git"
fi

# 3. Hard fail-fast assertion before starting vLLM
"${PY_BIN}" -c "from vllm.model_executor.models.registry import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs(); from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING; print('[oneshot] QWEN4_STACK_OK')"

# 4. Launch vLLM (xgrammar auto + --max-logprobs 20 + --language-model-only)
write_hb "vllm_launch" "running"
rm -f /workspace/vllm_server.log
nohup vllm serve "${MODEL}" \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code --language-model-only --enable-prefix-caching \
  --max-num-seqs 32 --max-num-batched-tokens 16384 \
  --max-logprobs 20 --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --served-model-name "${MODEL}" \
  < /dev/null > /workspace/vllm_server.log 2>&1 &
VLLM_PID=$!
echo "${VLLM_PID}" > /workspace/vllm.pid
trap 'kill "${VLLM_PID}" 2>/dev/null || true' EXIT

for i in $(seq 1 480); do
  if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "[oneshot] vLLM healthy after ${i}s (elapsed=$(elapsed_s)s)"
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[oneshot] ERROR: vLLM exited early after ${i}s"
    tail -n 50 /workspace/vllm_server.log || true
    write_hb "vllm_launch" "SMOKE_FAILED"
    exit 10
  fi
  sleep 1
done

# 5. 5-second live smoke gate (logprobs=5 + S1b)
write_hb "smoke_gate" "running"
MODEL_ID="${MODEL}" "${PY_BIN}" - <<'PY'
import os
from openai import OpenAI
cli = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=30.0)
r = cli.chat.completions.create(
    model=os.environ["MODEL_ID"],
    messages=[{"role": "user", "content": "End with: DECISION: accept"}],
    max_tokens=16, temperature=0.0, logprobs=True, top_logprobs=5,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
assert r.choices and r.choices[0].logprobs and r.choices[0].logprobs.content
print("[oneshot] SMOKE_OK:", repr((r.choices[0].message.content or "")[:60]), flush=True)
PY

# 6. Run Option A Unified Track A + Track B + Live Two-Tier Cascade
write_hb "unified_ab_suite" "running"
REM=$(( HARD_CAP_S - $(elapsed_s) ))
[ "${REM}" -lt 120 ] && REM=120
echo "[oneshot] Running src.unified_track_ab (rem=${REM}s)..."
timeout "${REM}" "${PY_BIN}" -m src.unified_track_ab \
  --base-url http://127.0.0.1:8000/v1 \
  --model "${MODEL}" \
  --n-val 36 --n-test 81 \
  --dk-v1-steps 60 --dk-v2-seeds 5 \
  --concurrency 12 --max-tokens 768 --tier2-max-tokens 768 --pot-max-attempts 2 \
  --out "${OUT}" \
  > "${OUT}/unified_ab_stdout.log" 2>&1 || echo "[oneshot] WARN: suite exited $?"

cp -f /workspace/vllm_server.log "${OUT}/vllm_server.log" 2>/dev/null || true
write_hb "bundle" "running"
tar -czf "${TAR_OUT}" -C "${REPO}" runs/unified_ab_qwen4_35b
ls -lh "${TAR_OUT}"
write_hb "complete" "ALL_DONE_READY_FOR_SCP"
echo "[oneshot] ALL_DONE_READY_FOR_SCP elapsed=$(elapsed_s)s"
