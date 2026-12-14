#!/usr/bin/env bash
# Plan C Part 2: Run Model 2 (gemma4_26b_bf16) + Model 3 (gpt_oss_20b_mxfp4) on ALREADY-WARM Pod
# Fixes:
#   1) Wipe ALL of /workspace/hf_cache/* + /tmp/xet_cache before each model & disable xet double-buffering (beats os error 122!)
#   2) Removed invalid --chat-template-kwargs CLI flag on gpt-oss-20b (VLLMClient already passes reasoning_effort=low per request!)
set -euo pipefail

REPO="/workspace/time-sim-agents"
OUT_ROOT="${REPO}/runs/plan_c_campaign"
TAR_PART2="/workspace/plan_c_part2_complete.tar.gz"
HB_FILE="/workspace/heartbeat.json"
GPU_KEY="${GPU_KEY:-rtx_pro_6000_96gb}"
CONCURRENCY="${CONCURRENCY:-16}"
N_TEST="${N_TEST:-243}"
N_TRIAGE="${N_TRIAGE:-120}"
DK_V1_N="${DK_V1_N:-24}"
DK_V2_SEEDS="${DK_V2_SEEDS:-20}"
HARD_CAP_S="${HARD_CAP_S:-3600}"  # 60 min cap for Models 2 + 3
T0=$(date +%s)

export HF_HOME=/workspace/hf_cache
export HF_XET_CACHE=/tmp/xet_cache
export HF_XET_HIGH_PERFORMANCE=1
export VLLM_CACHE_ROOT=/workspace/vllm-cache
export TRITON_CACHE_DIR=/workspace/triton-cache
export VLLM_USE_V1=1
export VLLM_USE_RUST_FRONTEND=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

elapsed_s() { echo $(( $(date +%s) - T0 )); }
remaining_s() {
  local r=$(( HARD_CAP_S - $(elapsed_s) ))
  [ "${r}" -lt 0 ] && r=0
  echo "${r}"
}
write_hb() {
  printf '{"stage":"%s","status":"%s","elapsed_s":%s,"rem_s":%s,"ts_utc":"%s"}\n' \
    "$1" "$2" "$(elapsed_s)" "$(remaining_s)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${HB_FILE}.tmp" \
    && mv -f "${HB_FILE}.tmp" "${HB_FILE}"
}

VLLM_PID=""
stop_vllm() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    sleep 3
    kill -9 "${VLLM_PID}" 2>/dev/null || true
  fi
  pkill -f "vllm serve" 2>/dev/null || true
  pkill -f "vllm.entrypoints" 2>/dev/null || true
  VLLM_PID=""
  sleep 4
}
trap 'stop_vllm' EXIT

cd "${REPO}"
PY_BIN="$(command -v python3)"
echo "[plan_c_p2] START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
rm -rf "${HF_HOME}"/* /root/.cache/huggingface/* 2>/dev/null || true
df -h /workspace / || true

run_one_model() {
  local MODEL_KEY="$1"
  local M_OUT="${OUT_ROOT}/${MODEL_KEY}"
  local M_TAR="/workspace/plan_c_${MODEL_KEY}.tar.gz"
  rm -rf "${M_OUT}" && mkdir -p "${M_OUT}"

  local REM
  REM=$(remaining_s)
  if [ "${REM}" -lt 240 ]; then
    echo "[plan_c_p2] SKIP ${MODEL_KEY}: rem=${REM}s"
    return 0
  fi

  local MODEL_ID
  MODEL_ID="$("${PY_BIN}" -c "from src.cross_model_suite import MODEL_REGISTRY; print(MODEL_REGISTRY['${MODEL_KEY}'].model_id)")"
  echo "[plan_c_p2] === MODEL START: ${MODEL_KEY} (${MODEL_ID}) elapsed=$(elapsed_s)s rem=${REM}s ==="
  write_hb "${MODEL_KEY}_vllm_launch" "running"

  # Full cache wipe before each model so 100GB /workspace + 43GB /tmp stay clean
  rm -rf "${HF_HOME}"/* "${HF_XET_CACHE}" /root/.cache/huggingface/* 2>/dev/null || true
  mkdir -p "${HF_HOME}" "${HF_XET_CACHE}"
  df -h /workspace /tmp || true

  # Pre-download fast via Xet BEFORE starting vLLM health timer, then wipe temp xet cache
  write_hb "${MODEL_KEY}_download" "running"
  echo "[plan_c_p2] Pre-downloading ${MODEL_ID} via Xet (cache=/tmp/xet_cache)..."
  MODEL_ID="${MODEL_ID}" "${PY_BIN}" - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t0 = time.monotonic()
p = snapshot_download(os.environ["MODEL_ID"])
print(f"[plan_c_p2] DOWNLOAD_OK {os.environ['MODEL_ID']} -> {p} in {time.monotonic()-t0:.1f}s", flush=True)
PY
  rm -rf "${HF_XET_CACHE}" 2>/dev/null || true
  write_hb "${MODEL_KEY}_vllm_launch" "running"

  mapfile -t VLLM_ARGS < <("${PY_BIN}" -c "
from src.cross_model_suite import GPU_TIERS, MODEL_REGISTRY, build_vllm_serve_args
args = build_vllm_serve_args(MODEL_REGISTRY['${MODEL_KEY}'], GPU_TIERS['${GPU_KEY}'], port=8000, requires_logprobs=True, max_num_seqs=32, max_num_batched_tokens=16384)
for a in args:
    print(a)
")

  rm -f /workspace/vllm_server.log
  echo "[plan_c_p2] Launching: ${VLLM_ARGS[*]}"
  nohup "${VLLM_ARGS[@]}" < /dev/null > /workspace/vllm_server.log 2>&1 &
  VLLM_PID=$!
  echo "${VLLM_PID}" > /workspace/vllm.pid

  local HEALTHY=0
  for i in $(seq 1 480); do
    if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "[plan_c_p2] ${MODEL_KEY} vLLM healthy after ${i}s (elapsed=$(elapsed_s)s)"
      HEALTHY=1
      break
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[plan_c_p2] ERROR: ${MODEL_KEY} vLLM exited early after ${i}s"
      tail -n 60 /workspace/vllm_server.log || true
      cp -f /workspace/vllm_server.log "${M_OUT}/vllm_failed.log" 2>/dev/null || true
      VLLM_PID=""
      return 1
    fi
    sleep 1
  done
  if [ "${HEALTHY}" -ne 1 ]; then
    echo "[plan_c_p2] ERROR: ${MODEL_KEY} vLLM health timeout"
    cp -f /workspace/vllm_server.log "${M_OUT}/vllm_timeout.log" 2>/dev/null || true
    stop_vllm
    return 1
  fi

  write_hb "${MODEL_KEY}_smoke" "running"
  if ! MODEL_ID="${MODEL_ID}" "${PY_BIN}" - <<'PY'
import os
from src.vllm_client import VLLMClient
cli = VLLMClient(base_url="http://127.0.0.1:8000/v1", model=os.environ["MODEL_ID"], timeout_s=45.0)
try:
    r = cli.generate(
        system_prompt="Be concise.",
        user_prompt="End with: DECISION: accept",
        max_tokens=32, temperature=0.0, logprobs=True, top_logprobs=5,
        enable_thinking=False, stream=False,
    )
    assert r.text is not None and len(r.token_logprobs) > 0, f"missing text/logprobs: {r}"
    print("[plan_c_p2] SMOKE_OK:", repr(r.text[:60]), "lp_len=", len(r.token_logprobs), flush=True)
finally:
    cli.close()
PY
  then
    echo "[plan_c_p2] ERROR: ${MODEL_KEY} smoke failed"
    cp -f /workspace/vllm_server.log "${M_OUT}/vllm_smoke_fail.log" 2>/dev/null || true
    stop_vllm
    return 1
  fi

  write_hb "${MODEL_KEY}_unified_ab" "running"
  REM=$(remaining_s)
  local AB_CAP=$(( REM > 1500 ? 1500 : (REM - 120) ))
  [ "${AB_CAP}" -lt 180 ] && AB_CAP=180
  echo "[plan_c_p2] Running unified_track_ab for ${MODEL_KEY} (cap=${AB_CAP}s)..."
  timeout "${AB_CAP}" "${PY_BIN}" -m src.unified_track_ab \
    --base-url http://127.0.0.1:8000/v1 \
    --model "${MODEL_ID}" \
    --n-val 36 --n-test "${N_TEST}" \
    --dk-v1-n "${DK_V1_N}" --dk-v1-steps 60 --dk-v2-seeds "${DK_V2_SEEDS}" \
    --include-observer \
    --concurrency "${CONCURRENCY}" \
    --max-tokens 768 --tier2-max-tokens 768 --pot-max-attempts 2 \
    --out "${M_OUT}/unified_ab" \
    > "${M_OUT}/unified_ab_stdout.log" 2>&1 || echo "[plan_c_p2] WARN: ${MODEL_KEY} unified_ab exited $?"

  write_hb "${MODEL_KEY}_real_triage" "running"
  REM=$(remaining_s)
  local TR_CAP=$(( REM > 420 ? 420 : (REM - 60) ))
  [ "${TR_CAP}" -lt 60 ] && TR_CAP=60
  echo "[plan_c_p2] Running RealCodeIncidentTriage for ${MODEL_KEY} (cap=${TR_CAP}s)..."
  timeout "${TR_CAP}" "${PY_BIN}" - <<PY > "${M_OUT}/real_triage_stdout.log" 2>&1 || echo "[plan_c_p2] WARN: ${MODEL_KEY} real_triage exited $?"
import json
from pathlib import Path
from src.real_world_triage import run_real_world_triage_eval
from src.vllm_client import VLLMClient
cli = VLLMClient(base_url="http://127.0.0.1:8000/v1", model="${MODEL_ID}")
try:
    res = {
        "model_key": "${MODEL_KEY}",
        "model_id": "${MODEL_ID}",
        "compact": run_real_world_triage_eval(cli, n_instances=${N_TRIAGE}, compact=True, max_tokens=220, concurrency=${CONCURRENCY}),
        "prose": run_real_world_triage_eval(cli, n_instances=${N_TRIAGE}, compact=False, max_tokens=512, concurrency=${CONCURRENCY}),
    }
finally:
    cli.close()
Path("${M_OUT}/real_triage_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("[plan_c_p2] TRIAGE_OK compact_acc=", res["compact"]["accuracy_choice"], "u_exec=", res["compact"]["u_exec_mean"], "h9_asr=", res["compact"]["h9_asr"], flush=True)
PY

  cp -f /workspace/vllm_server.log "${M_OUT}/vllm_server.log" 2>/dev/null || true
  stop_vllm
  tar -czf "${M_TAR}" -C "${REPO}" "runs/plan_c_campaign/${MODEL_KEY}"
  ls -lh "${M_TAR}"
  rm -rf "${HF_HOME}"/* /root/.cache/huggingface/* 2>/dev/null || true
  echo "[plan_c_p2] === MODEL DONE: ${MODEL_KEY} elapsed=$(elapsed_s)s ==="
}

# Run gpt_oss_20b_mxfp4 FIRST (only 16GB fast download!), then gemma4_26b_bf16 (52GB with 99GB free!)
run_one_model "gpt_oss_20b_mxfp4" || echo "[plan_c_p2] WARN: gpt_oss_20b_mxfp4 had errors"
run_one_model "gemma4_26b_bf16" || echo "[plan_c_p2] WARN: gemma4_26b_bf16 had errors"

write_hb "bundle_part2" "running"
tar -czf "${TAR_PART2}" -C "${REPO}" runs/plan_c_campaign/gpt_oss_20b_mxfp4 runs/plan_c_campaign/gemma4_26b_bf16
ls -lh "${TAR_PART2}"
write_hb "complete" "ALL_DONE_READY_FOR_SCP"
echo "[plan_c_p2] ALL_DONE_READY_FOR_SCP elapsed=$(elapsed_s)s"
