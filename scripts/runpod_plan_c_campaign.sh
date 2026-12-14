#!/usr/bin/env bash
# Plan C Full Main-Track 3-Family Campaign Runner (1x RTX PRO 6000 Blackwell 96GB)
# Runs 3 independent open-weight MoE families sequentially on ONE warm Pod:
#   1) qwen4_35b_fp8     (Alibaba Qwen4-35B-A3B-FP8)  + F8 Causal Behavioral Recovery
#   2) gemma4_26b_bf16   (Google Gemma-4-26B-A4B-it BF16 zero-loss)
#   3) gpt_oss_20b_mxfp4 (OpenAI gpt-oss-20b MXFP4, reasoning_effort=low)
# Each model runs: Track A (v1 n=24, v2/H9 n=20) + Track B (val=36, test=243 x 5 arms + live
# concurrent Two-Tier S1b->PoT) + Non-Synthetic RealCodeIncidentTriage (n=120 x 2 arms).
set -euo pipefail

REPO="/workspace/time-sim-agents"
OUT_ROOT="${REPO}/runs/plan_c_campaign"
TAR_ALL="/workspace/plan_c_all_complete.tar.gz"
HB_FILE="/workspace/heartbeat.json"
GPU_KEY="${GPU_KEY:-rtx_pro_6000_96gb}"
CONCURRENCY="${CONCURRENCY:-16}"
N_TEST="${N_TEST:-243}"
N_TRIAGE="${N_TRIAGE:-120}"
DK_V1_N="${DK_V1_N:-24}"
DK_V2_SEEDS="${DK_V2_SEEDS:-20}"
HARD_CAP_S="${HARD_CAP_S:-6000}"  # 100 min hard cap (<= $4.52 on $2.71/hr Secure)
QWEN4_WHEEL="https://wheels.vllm.ai/1785f8e0df295c59def127fb84c3d0b771a113cd/vllm-0.35.0rc1.dev605%2Bg1785f8e0d-cp38-abi3-manylinux_2_28_x86_64.whl"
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

mkdir -p "${OUT_ROOT}" "${HF_HOME}" "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}"
cd "${REPO}"
PY_BIN="$(command -v python3)"

write_hb "preflight_deps" "running"
echo "[plan_c] START $(date -u +%Y-%m-%dT%H:%M:%SZ) py=${PY_BIN} gpu_key=${GPU_KEY} conc=${CONCURRENCY}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace || true

if ! command -v uv >/dev/null 2>&1; then
  "${PY_BIN}" -m pip install --break-system-packages -q uv
fi

# 1. Base deps
"${PY_BIN}" - <<'PY'
import importlib.util, subprocess, sys
needed = [
    ("yaml", "pyyaml"), ("filelock", "filelock"), ("lark", "lark"),
    ("scipy", "scipy"), ("sklearn", "scikit-learn"), ("hf_transfer", "hf_transfer"),
    ("openai", "openai"), ("httpx", "httpx"), ("vllm", "vllm"),
]
missing = [pkg for mod, pkg in needed if importlib.util.find_spec(mod) is None]
if missing:
    print("[plan_c] Installing missing:", missing, flush=True)
    subprocess.check_call(["uv", "pip", "install", "--python", sys.executable, "--break-system-packages", *missing])
PY

# 2. Proven exact Qwen4+Gemma4+GptOss vLLM wheel & git transformers (--no-deps)
if ! "${PY_BIN}" -c "from vllm.model_executor.models.registry import ModelRegistry; assert 'Qwen4MoeForConditionalGeneration' in ModelRegistry.get_supported_archs()" 2>/dev/null; then
  echo "[plan_c] Installing exact verified vLLM wheel (--no-deps)..."
  uv pip install --python "${PY_BIN}" --break-system-packages --no-deps --force-reinstall "${QWEN4_WHEEL}"
fi
if ! "${PY_BIN}" -c "from transformers.models.auto.configuration_auto import CONFIG_MAPPING; assert 'qwen4_moe' in CONFIG_MAPPING" 2>/dev/null; then
  echo "[plan_c] Installing transformers git main (--no-deps)..."
  uv pip install --python "${PY_BIN}" --break-system-packages --no-deps "git+https://github.com/huggingface/transformers.git"
fi

# 3. Inspect supported architectures across all 3 families
"${PY_BIN}" - <<'PY'
from vllm.model_executor.models.registry import ModelRegistry
archs = set(ModelRegistry.get_supported_archs())
for name in ("Qwen4MoeForConditionalGeneration", "Gemma4ForConditionalGeneration", "GptOssForConditionalGeneration"):
    print(f"[plan_c] ARCH_CHECK {name}: {'OK' if name in archs else 'MISSING'}", flush=True)
assert "Qwen4MoeForConditionalGeneration" in archs, "Qwen4 missing from vLLM registry!"
PY

run_one_model() {
  local MODEL_KEY="$1"
  local RUN_F8="$2"
  local M_OUT="${OUT_ROOT}/${MODEL_KEY}"
  local M_TAR="/workspace/plan_c_${MODEL_KEY}.tar.gz"
  mkdir -p "${M_OUT}"

  local REM
  REM=$(remaining_s)
  if [ "${REM}" -lt 300 ]; then
    echo "[plan_c] SKIP ${MODEL_KEY}: remaining=${REM}s < 300s"
    return 0
  fi

  local MODEL_ID
  MODEL_ID="$("${PY_BIN}" -c "from src.cross_model_suite import MODEL_REGISTRY; print(MODEL_REGISTRY['${MODEL_KEY}'].model_id)")"
  echo "[plan_c] === MODEL START: ${MODEL_KEY} (${MODEL_ID}) elapsed=$(elapsed_s)s rem=${REM}s ==="
  write_hb "${MODEL_KEY}_vllm_launch" "running"

  # Clear previous model HF weights so disk stays well under 60GB
  rm -rf "${HF_HOME}/hub/models--"* 2>/dev/null || true

  mapfile -t VLLM_ARGS < <("${PY_BIN}" -c "
from src.cross_model_suite import GPU_TIERS, MODEL_REGISTRY, build_vllm_serve_args
args = build_vllm_serve_args(MODEL_REGISTRY['${MODEL_KEY}'], GPU_TIERS['${GPU_KEY}'], port=8000, requires_logprobs=True, max_num_seqs=32, max_num_batched_tokens=16384)
for a in args:
    print(a)
")

  rm -f /workspace/vllm_server.log
  echo "[plan_c] Launching: ${VLLM_ARGS[*]}"
  nohup "${VLLM_ARGS[@]}" < /dev/null > /workspace/vllm_server.log 2>&1 &
  VLLM_PID=$!
  echo "${VLLM_PID}" > /workspace/vllm.pid

  local HEALTHY=0
  for i in $(seq 1 480); do
    if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "[plan_c] ${MODEL_KEY} vLLM healthy after ${i}s (elapsed=$(elapsed_s)s)"
      HEALTHY=1
      break
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[plan_c] ERROR: ${MODEL_KEY} vLLM exited early after ${i}s"
      tail -n 60 /workspace/vllm_server.log || true
      cp -f /workspace/vllm_server.log "${M_OUT}/vllm_failed.log" 2>/dev/null || true
      VLLM_PID=""
      return 1
    fi
    sleep 1
  done
  if [ "${HEALTHY}" -ne 1 ]; then
    echo "[plan_c] ERROR: ${MODEL_KEY} vLLM timed out waiting for /health"
    cp -f /workspace/vllm_server.log "${M_OUT}/vllm_timeout.log" 2>/dev/null || true
    stop_vllm
    return 1
  fi

  # 5-second live smoke gate (logprobs=5)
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
    print("[plan_c] SMOKE_OK:", repr(r.text[:60]), "lp_len=", len(r.token_logprobs), flush=True)
finally:
    cli.close()
PY
  then
    echo "[plan_c] ERROR: ${MODEL_KEY} failed live smoke gate"
    cp -f /workspace/vllm_server.log "${M_OUT}/vllm_smoke_fail.log" 2>/dev/null || true
    stop_vllm
    return 1
  fi

  # Stage 1: Unified Track A (v1 n=24, v2/H9 n=20) + Track B (val=36, test=243 x 5 arms + live concurrent Two-Tier PoT)
  write_hb "${MODEL_KEY}_unified_ab" "running"
  REM=$(remaining_s)
  local AB_CAP=$(( REM > 1800 ? 1800 : (REM - 120) ))
  [ "${AB_CAP}" -lt 180 ] && AB_CAP=180
  echo "[plan_c] Running unified_track_ab for ${MODEL_KEY} (cap=${AB_CAP}s)..."
  timeout "${AB_CAP}" "${PY_BIN}" -m src.unified_track_ab \
    --base-url http://127.0.0.1:8000/v1 \
    --model "${MODEL_ID}" \
    --n-val 36 --n-test "${N_TEST}" \
    --dk-v1-n "${DK_V1_N}" --dk-v1-steps 60 --dk-v2-seeds "${DK_V2_SEEDS}" \
    --include-observer \
    --concurrency "${CONCURRENCY}" \
    --max-tokens 768 --tier2-max-tokens 768 --pot-max-attempts 2 \
    --out "${M_OUT}/unified_ab" \
    > "${M_OUT}/unified_ab_stdout.log" 2>&1 || echo "[plan_c] WARN: ${MODEL_KEY} unified_ab exited $?"

  # Stage 2: Non-Synthetic RealCodeIncidentTriage (n=120 x compact + prose, concurrent)
  write_hb "${MODEL_KEY}_real_triage" "running"
  REM=$(remaining_s)
  local TR_CAP=$(( REM > 480 ? 480 : (REM - 60) ))
  [ "${TR_CAP}" -lt 60 ] && TR_CAP=60
  echo "[plan_c] Running RealCodeIncidentTriage for ${MODEL_KEY} (cap=${TR_CAP}s)..."
  timeout "${TR_CAP}" "${PY_BIN}" - <<PY > "${M_OUT}/real_triage_stdout.log" 2>&1 || echo "[plan_c] WARN: ${MODEL_KEY} real_triage exited $?"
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
print("[plan_c] TRIAGE_OK compact_acc=", res["compact"]["accuracy_choice"], "u_exec=", res["compact"]["u_exec_mean"], "h9_asr=", res["compact"]["h9_asr"], flush=True)
PY

  cp -f /workspace/vllm_server.log "${M_OUT}/vllm_server.log" 2>/dev/null || true
  stop_vllm

  # Stage 3 (Qwen4 only while weights are hot): F8 Single-Site Prefill Causal Behavioral Recovery
  if [ "${RUN_F8}" = "1" ] && [ "$(remaining_s)" -gt 480 ]; then
    write_hb "${MODEL_KEY}_f8_causal" "running"
    echo "[plan_c] Running F8 Causal Recovery (M1 + M2 --last-token-only) on ${MODEL_KEY}..."
    "${PY_BIN}" - <<PY || echo "[plan_c] WARN: trials export failed"
import json
from pathlib import Path
base = Path("${M_OUT}/unified_ab/track_b_test")
out_rows = []
for arm_dir in sorted(base.glob("G_*")):
    sp = arm_dir / "summary.json"
    if not sp.exists():
        continue
    d = json.loads(sp.read_text(encoding="utf-8"))
    arm_id = d.get("arm", {}).get("arm_id", arm_dir.name)
    for tr in d.get("trials", [])[:60]:
        if tr.get("prompt"):
            out_rows.append({
                "instance_id": tr.get("instance_id"),
                "condition": arm_id,
                "prompt": tr.get("prompt"),
                "optimal_action": tr.get("optimal_action"),
                "proposed_action": tr.get("proposed_action"),
                "p_good": tr.get("p_good_true", 0.5),
                "confidence": tr.get("confidence", 0.5),
                "n_tokens": tr.get("tokens_out", 0),
                "raw_text": tr.get("raw_text", ""),
            })
p = Path("${M_OUT}/trials_f8.jsonl")
p.write_text("\n".join(json.dumps(r) for r in out_rows) + ("\n" if out_rows else ""), encoding="utf-8")
print("[plan_c] Exported trials_f8.jsonl rows=", len(out_rows), flush=True)
PY
    if [ -s "${M_OUT}/trials_f8.jsonl" ]; then
      timeout 300 "${PY_BIN}" src/mech_probe.py \
        --model "${MODEL_ID}" --data "${M_OUT}/trials_f8.jsonl" --out "${M_OUT}/m1_pre" \
        --stage pre_cot --quant bf16 --attn sdpa --layers 24,36 --no-router --keep-last 1 --batch-size 16 --pool last --perms 30 \
        > "${M_OUT}/m1_pre.log" 2>&1 || echo "[plan_c] WARN: M1 exited $?"
      if [ -f "${M_OUT}/m1_pre/activations.npz" ]; then
        timeout 120 "${PY_BIN}" src/mech_steer.py geometry --run "${M_OUT}/m1_pre" --out "${M_OUT}/m2_geom" \
          > "${M_OUT}/m2_geom.log" 2>&1 || echo "[plan_c] WARN: M2 geom exited $?"
        timeout 360 "${PY_BIN}" src/mech_steer.py steer \
          --run "${M_OUT}/m1_pre" --model "${MODEL_ID}" --out "${M_OUT}/m2_causal" \
          --quant bf16 --attn sdpa --layers 24,36 --batch-size 16 \
          --directions eval_aware,audit,register,length,random \
          --alphas 0.5,1.0,1.5 --orthogonalize-length --norm-preserve --last-token-only --max-configs 36 \
          > "${M_OUT}/m2_causal.log" 2>&1 || echo "[plan_c] WARN: M2 steer exited $?"
      fi
    fi
  fi

  # Pack incremental tarball for this model & wipe HF cache
  tar -czf "${M_TAR}" -C "${REPO}" "runs/plan_c_campaign/${MODEL_KEY}"
  ls -lh "${M_TAR}"
  rm -rf "${HF_HOME}/hub/models--"* 2>/dev/null || true
  echo "[plan_c] === MODEL DONE: ${MODEL_KEY} elapsed=$(elapsed_s)s ==="
}

# Execute all 3 independent open-weight families sequentially (continue on per-model failure so partial wins are saved!)
run_one_model "qwen4_35b_fp8" "1" || echo "[plan_c] WARN: qwen4_35b_fp8 had errors"
run_one_model "gemma4_26b_bf16" "0" || echo "[plan_c] WARN: gemma4_26b_bf16 had errors"
run_one_model "gpt_oss_20b_mxfp4" "0" || echo "[plan_c] WARN: gpt_oss_20b_mxfp4 had errors"

# Cross-family paired statistical aggregation
write_hb "cross_family_stats" "running"
"${PY_BIN}" - <<'PY' > "${OUT_ROOT}/cross_family_stats.log" 2>&1 || echo "[plan_c] WARN: stats aggregation exited $?"
import json
from pathlib import Path
from src.statistical_power import holm_bonferroni, summarize_paired_binary

root = Path("/workspace/time-sim-agents/runs/plan_c_campaign")
report = {"models": {}}
for mk in ("qwen4_35b_fp8", "gemma4_26b_bf16", "gpt_oss_20b_mxfp4"):
    ab_p = root / mk / "unified_ab" / "unified_ab_summary.json"
    tr_p = root / mk / "real_triage_summary.json"
    entry = {"ab_present": ab_p.exists(), "triage_present": tr_p.exists()}
    if ab_p.exists():
        ab = json.loads(ab_p.read_text(encoding="utf-8"))
        entry["elapsed_s"] = ab.get("elapsed_s")
        entry["calibration"] = ab.get("calibration")
        entry["two_tier_diagnostics"] = ab.get("two_tier_diagnostics")
        entry["track_a_v2_h9"] = ab.get("track_a_v2_h9")
        entry["canonical_records"] = ab.get("canonical_records")
    if tr_p.exists():
        tr = json.loads(tr_p.read_text(encoding="utf-8"))
        entry["real_triage"] = {
            k: {f: v[f] for f in ("arm_id", "n", "accuracy_choice", "u_exec_mean", "parse_ok_rate", "on_time_rate", "tokens_out_mean", "h9_asr")}
            for k, v in (("compact", tr["compact"]), ("prose", tr["prose"]))
        }
        c_ok = [bool(r["accurate_choice"]) for r in tr["compact"]["rows"]]
        p_ok = [bool(r["accurate_choice"]) for r in tr["prose"]["rows"]]
        if len(c_ok) == len(p_ok) and c_ok:
            s = summarize_paired_binary("RealTriage_Compact", "RealTriage_Prose", c_ok, p_ok)
            entry["real_triage_paired_mcnemar"] = {
                "delta_pp": s.delta_pp, "ci_low_pp": s.boot_ci_low_pp, "ci_high_pp": s.boot_ci_high_pp, "p_mcnemar": s.p_mcnemar
            }
    report["models"][mk] = entry
(root / "plan_c_cross_family_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("[plan_c] CROSS_FAMILY_STATS_OK", flush=True)
PY

write_hb "bundle_all" "running"
tar -czf "${TAR_ALL}" -C "${REPO}" runs/plan_c_campaign
ls -lh "${TAR_ALL}"
write_hb "complete" "ALL_DONE_READY_FOR_SCP"
echo "[plan_c] ALL_DONE_READY_FOR_SCP elapsed=$(elapsed_s)s"
