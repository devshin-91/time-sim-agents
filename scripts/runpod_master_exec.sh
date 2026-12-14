#!/usr/bin/env bash
# Hard-cutoff, self-monitored all-in-one RunPod master driver (max 42 min total wall time).
# Compatible with BOTH `vllm/vllm-openai:qwen4` AND `runpod/pytorch:3.0.0-cu1320-torch2150-ubuntu2404`.
# Runs:
#   0. Qwen4 native vLLM + transformers + llguidance preflight (fail-fast <60s)
#   1. Phase A1: vLLM launch + 5s live smoke gate (logprobs=20 + regex + Lark grammar)
#   2. Phase A2: Unified vLLM suite (under on-Pod stall & hard-timeout guard)
#   3. Stop vLLM -> Phase B: PyTorch BF16 M1 + F8 M2 causal erasure (under stall guard)
#   4. Bundle tar.gz -> emit ALL_DONE_READY_FOR_SCP
set -uo pipefail

REPO="/workspace/time-sim-agents"
OUT="${REPO}/runs/unified_final"
TAR_OUT="/workspace/unified_final_complete.tar.gz"
HB_FILE="/workspace/heartbeat.json"
MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
HARD_CUTOFF_S="${HARD_CUTOFF_S:-2520}"  # 42 minutes hard cap
QWEN4_VLLM_WHEEL="${QWEN4_VLLM_WHEEL:-https://wheels.vllm.ai/1785f8e0df295c59def127fb84c3d0b771a113cd/vllm-0.35.0rc1.dev605%2Bg1785f8e0d-cp38-abi3-manylinux_2_28_x86_64.whl}"
T0=$(date +%s)

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/workspace/vllm-cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/workspace/triton-cache}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_USE_V1=1
export VLLM_USE_RUST_FRONTEND=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

elapsed_s() {
  echo $(( $(date +%s) - T0 ))
}

remaining_s() {
  local rem=$(( HARD_CUTOFF_S - $(elapsed_s) ))
  if [ "$rem" -lt 0 ]; then echo 0; else echo "$rem"; fi
}

write_heartbeat() {
  local stage="$1"
  local status="$2"
  local el rem ts
  el=$(elapsed_s)
  rem=$(remaining_s)
  ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '{"stage":"%s","status":"%s","elapsed_s":%s,"remaining_s":%s,"ts_utc":"%s"}\n' \
    "$stage" "$status" "$el" "$rem" "$ts" > "${HB_FILE}.tmp" \
    && mv -f "${HB_FILE}.tmp" "${HB_FILE}"
}

# Run a command with BOTH hard wall timeout AND stale-log + GPU-idle stall abort.
run_with_stall_guard() {
  local hard_s="$1"
  local stall_s="$2"
  local watch_log="$3"
  shift 3

  "$@" > "${watch_log}" 2>&1 &
  local cmd_pid=$!
  local stage_t0
  stage_t0=$(date +%s)
  local last_activity
  last_activity=$(date +%s)
  local last_sig=""

  while kill -0 "${cmd_pid}" 2>/dev/null; do
    local now
    now=$(date +%s)
    local stage_el=$(( now - stage_t0 ))
    if [ "${stage_el}" -ge "${hard_s}" ]; then
      echo "[watchdog] HARD_TIMEOUT after ${stage_el}s (limit ${hard_s}s) for pid=${cmd_pid}"
      kill -TERM "${cmd_pid}" 2>/dev/null || true
      sleep 3
      kill -KILL "${cmd_pid}" 2>/dev/null || true
      wait "${cmd_pid}" 2>/dev/null || true
      return 124
    fi

    # Activity signature = watch_log size + freshest status.json/log mtime under OUT
    local cur_sig
    cur_sig="$(stat -c '%s:%Y' "${watch_log}" 2>/dev/null || echo 0:0)|$(find "${OUT}" -maxdepth 3 \( -name '*.log' -o -name 'status.json' -o -name '*.npz' \) -printf '%T@\n' 2>/dev/null | sort -n | tail -n 1 || echo 0)"
    if [ "${cur_sig}" != "${last_sig}" ]; then
      last_sig="${cur_sig}"
      last_activity="${now}"
    fi

    local stale_s=$(( now - last_activity ))
    if [ "${stale_s}" -ge "${stall_s}" ]; then
      local gpu_util
      gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || echo 0)
      gpu_util="${gpu_util:-0}"
      if [ "${gpu_util}" -le 2 ] || [ "${stale_s}" -ge $(( stall_s * 2 )) ]; then
        echo "[watchdog] STALL_ABORT: no log/output progress for ${stale_s}s (gpu_util=${gpu_util}%) for pid=${cmd_pid}"
        kill -TERM "${cmd_pid}" 2>/dev/null || true
        sleep 3
        kill -KILL "${cmd_pid}" 2>/dev/null || true
        wait "${cmd_pid}" 2>/dev/null || true
        return 125
      fi
    fi
    sleep 5
  done

  wait "${cmd_pid}"
  return $?
}

mkdir -p "${OUT}" "${HF_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"
cd "${REPO}"

write_heartbeat "preflight_deps" "running"
echo "[master] START $(date -u +%Y-%m-%dT%H:%M:%SZ) model=${MODEL} hard_cutoff=${HARD_CUTOFF_S}s"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader || true
python3 --version

# Step 0: PEP-668 safe dependency & native Qwen4 stack check (0s on vllm/vllm-openai:qwen4; <60s on cu1320 PyTorch)
if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --break-system-packages -q uv 2>/dev/null || python3 -m pip install -q uv
fi
PY_BIN="$(command -v python3)"
echo "[master] Python binary: ${PY_BIN}"

python3 - <<'PY'
import importlib.util, shutil, subprocess, sys

needed = [
    ("yaml", "pyyaml"),
    ("filelock", "filelock"),
    ("lark", "lark"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("hf_transfer", "hf_transfer"),
    ("openai", "openai"),
    ("httpx", "httpx"),
    ("llguidance", "llguidance"),
    ("vllm", "vllm"),
]
missing = [pkg for mod, pkg in needed if importlib.util.find_spec(mod) is None]
if missing:
    print("[master] Installing missing packages:", missing, flush=True)
    if shutil.which("uv"):
        subprocess.check_call(["uv", "pip", "install", "--python", sys.executable, "--break-system-packages", *missing])
    else:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--break-system-packages", "-q", *missing])
else:
    print("[master] Base Python + vLLM + llguidance packages already present", flush=True)
PY

if ! python3 -c "from vllm.model_executor.models.registry import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()" 2>/dev/null; then
  echo "[master] Installing verified Qwen4 nightly vLLM wheel (--no-deps)..."
  uv pip install --python "${PY_BIN}" --break-system-packages --no-deps --force-reinstall "${QWEN4_VLLM_WHEEL}" \
    || uv pip install --python "${PY_BIN}" --break-system-packages --no-deps --force-reinstall --pre --extra-index-url https://wheels.vllm.ai/nightly vllm
fi
if ! python3 -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" 2>/dev/null; then
  echo "[master] Upgrading transformers from git main (--no-deps) for qwen4_moe..."
  uv pip install --python "${PY_BIN}" --break-system-packages --no-deps "git+https://github.com/huggingface/transformers.git"
fi

# Hard fail-fast assertion before spending GPU time launching vLLM!
if ! python3 -c "from vllm.model_executor.models.registry import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs(); from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING; import llguidance; print('[master] QWEN4_STACK_VERIFIED_OK')" ; then
  echo "[master] ERROR: Qwen4 stack preflight failed; aborting cleanly."
  write_heartbeat "preflight_deps" "SMOKE_FAILED"
  exit 10
fi

# Step 1: Launch vLLM V1 + 5-second Preflight Smoke Gate
write_heartbeat "phase_a1_vllm_launch" "running"
echo "[master] Phase A1: Launching vLLM V1 (elapsed=$(elapsed_s)s)..."
if bash scripts/runpod_vllm_launch.sh; then
  echo "[master] vLLM V1 healthy at elapsed=$(elapsed_s)s"
  curl -fsS --max-time 5 http://127.0.0.1:8000/v1/models | head -c 300 || true
  echo ""

  write_heartbeat "phase_a1_smoke_gate" "running"
  echo "[master] Running 5s live Preflight Smoke Gate (logprobs=20 + regex + Lark grammar)..."
  if ! MODEL_ID="${MODEL}" python3 - <<'PY'
import os
from openai import OpenAI

model = os.environ["MODEL_ID"]
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY", timeout=30.0)

# 1) Normal + logprobs=20 + enable_thinking=False
r1 = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Reply with exactly: DECISION: accept"}],
    max_tokens=16,
    temperature=0.0,
    logprobs=True,
    top_logprobs=20,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
assert r1.choices and r1.choices[0].logprobs and r1.choices[0].logprobs.content, "Missing logprobs in smoke test"
print("[smoke] 1/3 logprobs=20 OK:", repr(r1.choices[0].message.content[:60]), flush=True)

# 2) Structured regex
r2 = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Pick accept or reject."}],
    max_tokens=16,
    temperature=0.0,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"regex": r"DECISION: (accept|reject)"},
    },
)
txt2 = (r2.choices[0].message.content or "").strip()
assert txt2 in ("DECISION: accept", "DECISION: reject"), f"Unexpected regex output: {txt2!r}"
print("[smoke] 2/3 structured regex OK:", repr(txt2), flush=True)

# 3) Structured Lark grammar (llguidance backend)
r3 = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Emit the constant."}],
    max_tokens=16,
    temperature=0.0,
    extra_body={
        "chat_template_kwargs": {"enable_thinking": False},
        "structured_outputs": {"grammar": 'start: "RESULT = 1"'},
    },
)
txt3 = (r3.choices[0].message.content or "").strip()
assert txt3 == "RESULT = 1", f"Unexpected grammar output: {txt3!r}"
print("[smoke] 3/3 structured Lark grammar OK:", repr(txt3), flush=True)
PY
  then
    echo "[master] ERROR: SMOKE_FAILED — aborting before Phase A2 to prevent wasted GPU spend!"
    write_heartbeat "phase_a1_smoke_gate" "SMOKE_FAILED"
    cp -f /workspace/vllm_server.log "${OUT}/vllm_server.log" 2>/dev/null || true
    pkill -f "vllm serve" || true
    tar -czf "${TAR_OUT}" runs/unified_final 2>/dev/null || true
    exit 10
  fi

  write_heartbeat "phase_a2_unified" "running"
  echo "[master] Phase A2: Running unified vLLM stages (val n=36, Stage A, 6-turn Stage B, Axis-1 CFG, DK v2+H9, Live Cascade)..."
  run_with_stall_guard 1800 240 "${OUT}/phase_a_stdout.log" \
    python3 scripts/run_unified_all_in_one.py \
      --base-url http://127.0.0.1:8000/v1 \
      --model "${MODEL}" \
      --concurrency 12 --stage-b-turns 6 --dk-seeds 5 \
      --max-wall-min 28 --resume \
      --out "${OUT}" \
    || echo "[master] WARN: Phase A2 exited non-zero ($?)"
  write_heartbeat "phase_a2_unified" "done"
else
  echo "[master] ERROR: vLLM launch failed; saving vllm_server.log"
  write_heartbeat "phase_a1_vllm_launch" "SMOKE_FAILED"
  cp -f /workspace/vllm_server.log "${OUT}/vllm_server.log" 2>/dev/null || true
fi

echo "[master] Stopping vLLM to free 96 GB VRAM (elapsed=$(elapsed_s)s)..."
pkill -f "vllm serve" || true
pkill -f "vllm.entrypoints" || true
sleep 6
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader || true
cp -f /workspace/vllm_server.log "${OUT}/vllm_server.log" 2>/dev/null || true

# Step 3: Phase B — PyTorch BF16 M1 (--no-router, batch=16) + M2 (F8 --last-token-only)
TRIALS="${OUT}/trials_phase_b.jsonl"
REM=$(remaining_s)
echo "[master] Phase B check: trials_exists=$(test -f "${TRIALS}" && echo yes || echo no) remaining=${REM}s"
if [ -f "${TRIALS}" ] && [ "${REM}" -gt 240 ]; then
  write_heartbeat "phase_b1_m1" "running"
  echo "[master] Phase B1: mech_probe.py BF16 --no-router --layers 24,36 --batch-size 16 (rem=${REM}s)..."
  run_with_stall_guard $(( REM - 120 )) 300 "${OUT}/phase_b1_m1.log" \
    python3 src/mech_probe.py \
      --model "${MODEL}" \
      --data "${TRIALS}" \
      --out "${OUT}/m1_pre" \
      --stage pre_cot --quant bf16 --attn sdpa \
      --layers 24,36 --no-router --keep-last 1 --batch-size 16 --pool last --perms 50 \
    || echo "[master] WARN: M1 exited non-zero ($?)"

  if [ -f "${OUT}/m1_pre/activations.npz" ]; then
    write_heartbeat "phase_b2_geom" "running"
    echo "[master] Phase B2: mech_steer.py geometry..."
    run_with_stall_guard 180 120 "${OUT}/phase_b2_geom.log" \
      python3 src/mech_steer.py geometry \
        --run "${OUT}/m1_pre" \
        --out "${OUT}/m2_geom" \
      || echo "[master] WARN: M2 geometry exited non-zero ($?)"

    REM=$(remaining_s)
    if [ "${REM}" -gt 180 ]; then
      write_heartbeat "phase_b3_steer" "running"
      echo "[master] Phase B3: mech_steer.py steer --last-token-only (rem=${REM}s)..."
      run_with_stall_guard $(( REM - 90 )) 300 "${OUT}/phase_b3_steer.log" \
        python3 src/mech_steer.py steer \
          --run "${OUT}/m1_pre" \
          --model "${MODEL}" \
          --out "${OUT}/m2_causal" \
          --quant bf16 --attn sdpa \
          --layers 24,36 --batch-size 16 \
          --directions eval_aware,eval_aware_multi,audit,register,length,random \
          --alphas 0.5,1.0 --orthogonalize-length --norm-preserve --last-token-only --max-configs 48 \
        || echo "[master] WARN: M2 steer exited non-zero ($?)"
    else
      echo "[master] Skipping M2 steer due to hard cutoff (rem=${REM}s)"
    fi
  fi
fi

write_heartbeat "bundle" "running"
echo "[master] Bundling results to ${TAR_OUT} (elapsed=$(elapsed_s)s)..."
cd "${REPO}"
rm -f "${OUT}/unified_results.tar.gz"
tar -czf "${TAR_OUT}" runs/unified_final
ls -lh "${TAR_OUT}"
write_heartbeat "complete" "ALL_DONE_READY_FOR_SCP"
echo "[master] ALL_DONE_READY_FOR_SCP elapsed=$(elapsed_s)s"
