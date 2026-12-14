#!/usr/bin/env bash
# RunPod single-GPU bootstrap for Qwen/Qwen4-35B-A3B-FP8 on L40S 48GB / A100 80GB / H100 80GB.
# Default MODE=pilot runs 30 validation episodes across 6 core arms (~$1.3 on L40S) WITHOUT touching test.json!
# Usage:
#   bash scripts/runpod_setup.sh            # defaults to MODE=pilot
#   MODE=core bash scripts/runpod_setup.sh  # 144 sealed test x 8 core arms
#   MODE=full bash scripts/runpod_setup.sh  # 144 sealed test x all 16 arms
set -euo pipefail

MODE="${MODE:-pilot}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$PROJECT_DIR/configs/vllm.env"

# --- 0. Environment & Cache Directories ---------------------------------------
export WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="$WORKSPACE/hf"
export VLLM_CACHE_ROOT="$WORKSPACE/vllm-cache"
export TRITON_CACHE_DIR="$WORKSPACE/triton-cache"
export VLLM_USE_RUST_FRONTEND=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$WORKSPACE/run" "$WORKSPACE/runs"

# --- 1. Hardware Preflight Check (VRAM >= 44GB, Host RAM >= 58GB, Disk >= 90GB) ---
echo "=== Preflight Hardware Check (MODE=$MODE, MODEL=$MODEL_ID) ==="
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
HOST_RAM_GB=$(awk '/MemTotal/ {printf "%d", $2/1024/1024}' /proc/meminfo)
FREE_DISK_GB=$(df -BG "$WORKSPACE" | awk 'NR==2 {gsub("G","",$4); print $4}')
echo "Host RAM: ${HOST_RAM_GB} GB | Free Disk ($WORKSPACE): ${FREE_DISK_GB} GB"
if [ "$HOST_RAM_GB" -lt 58 ]; then
  echo "ERROR: Qwen4-35B-A3B-FP8 offloads ~20.5GB N-gram table to Host RAM. Need >=64GB RAM (found ${HOST_RAM_GB}GB)."
  exit 1
fi
MODEL_DIR="$HF_HOME/$(basename "$MODEL_ID")"
MIN_DISK_GB=85
if [ -f "$MODEL_DIR/config.json" ]; then
  MIN_DISK_GB=10
fi
if [ "$FREE_DISK_GB" -lt "$MIN_DISK_GB" ]; then
  echo "ERROR: Need >=${MIN_DISK_GB}GB free disk (found ${FREE_DISK_GB}GB)."
  exit 1
fi

# --- 2. Dependencies (install vLLM nightly for Day-0 Qwen4 support if missing) ---
python -V
if ! command -v vllm >/dev/null 2>&1; then
  pip install --upgrade pip
  pip install --ignore-installed PyJWT
  pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly || pip install -U --ignore-installed vllm
  pip install -U transformers accelerate
fi
pip install -q "openai>=1.40" "huggingface_hub" "numpy" "scipy" "pyyaml" "filelock" "pytest"

# --- 3. Download Local Model Weights ------------------------------------------
MODEL_DIR="$HF_HOME/$(basename "$MODEL_ID")"
if [ ! -f "$MODEL_DIR/config.json" ]; then
  python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}', local_dir='${MODEL_DIR}')"
fi

# --- 4. Generate Validation & Sealed Test Instances if Missing ----------------
cd "$PROJECT_DIR"
if [ ! -f "$PROJECT_DIR/instances/validation.json" ] || [ ! -f "$PROJECT_DIR/instances/deadline_sample_val.json" ]; then
  python -m scripts.generate_instances
fi

# --- 5. Start Single vLLM Server (Background) ---------------------------------
VLLM_ARGS=(
  "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST" --port "$PORT"
  --dtype "$DTYPE"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --enable-prefix-caching
  --enable-chunked-prefill
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-num-seqs "$MAX_NUM_SEQS"
  --language-model-only
  --seed "$SEED"
)
if [ "${TRUST_REMOTE_CODE:-false}" = "true" ]; then
  VLLM_ARGS+=(--trust-remote-code)
fi
if [ -n "${REASONING_PARSER:-}" ]; then
  VLLM_ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi
if [ -n "${TOOL_CALL_PARSER:-}" ]; then
  VLLM_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
fi
if [ "${ENABLE_MTP_SPECULATIVE:-false}" = "true" ] && [ -n "${SPECULATIVE_CONFIG:-}" ]; then
  VLLM_ARGS+=(--speculative-config "$SPECULATIVE_CONFIG")
fi

vllm serve "${VLLM_ARGS[@]}" > "$WORKSPACE/run/vllm.log" 2>&1 &
VLLM_PID=$!
echo "$VLLM_PID" > "$WORKSPACE/run/vllm.pid"
trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

# --- 6. Health Check ----------------------------------------------------------
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null; then
    echo "vLLM ready after ${i}s"
    break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely. Last 40 lines of $WORKSPACE/run/vllm.log:"
    tail -n 40 "$WORKSPACE/run/vllm.log"
    exit 1
  fi
  sleep 1
done
curl -sf "http://127.0.0.1:${PORT}/v1/models" | python -m json.tool

# --- 7. Calibration -> Run Mode -> Validate -> Report -------------------------
RUN_OUT="$WORKSPACE/runs/${MODE}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_OUT"

python -m src.runner calibrate \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --model "$SERVED_MODEL_NAME" \
  --out "$RUN_OUT/calibration.json"

if [ "$MODE" = "pilot" ]; then
  echo "=== Running PILOT (30 validation episodes x 6 core arms; test.json stays SEALED) ==="
  python -m src.runner run \
    --config configs/arms.yaml \
    --instances instances/validation.json \
    --sample-instances instances/deadline_sample_val.json \
    --arms A0_online A2_sim10_guided A3_sim10_random B1_clock_1x B2_clock_10x_ample B3_clock_10x_tight \
    --limit 30 \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "$SERVED_MODEL_NAME" \
    --out "$RUN_OUT"
  ANALYZE_EXTRA="--pilot"
elif [ "$MODE" = "core" ]; then
  echo "=== Running CORE MAIN (144 sealed test episodes x 8 core arms) ==="
  python -m src.runner run \
    --config configs/arms.yaml \
    --instances instances/test.json \
    --sample-instances instances/deadline_sample_test.json \
    --arms A0_online A2_sim10_guided A3_sim10_random A4_sim10_faultywm B1_clock_1x B2_clock_10x_ample B3_clock_10x_tight B4_objective_10x \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "$SERVED_MODEL_NAME" \
    --out "$RUN_OUT"
  ANALYZE_EXTRA=""
else
  echo "=== Running FULL SUITE (144 sealed test episodes x all 16 arms) ==="
  python -m src.runner run \
    --config configs/arms.yaml \
    --instances instances/test.json \
    --sample-instances instances/deadline_sample_test.json \
    --base-url "http://127.0.0.1:${PORT}/v1" \
    --model "$SERVED_MODEL_NAME" \
    --out "$RUN_OUT"
  ANALYZE_EXTRA=""
fi

for d in "$RUN_OUT"/*/; do
  if [ -f "${d}summary.json" ]; then
    python -m src.runner validate --run-dir "$d" || true
  fi
done

python -m scripts.analyze --runs-dir "$RUN_OUT" --prereg configs/prereg.yaml --out "$RUN_OUT/report.md" $ANALYZE_EXTRA
echo "=== DONE ($MODE). Report: $RUN_OUT/report.md ==="
cat "$RUN_OUT/report.md"
