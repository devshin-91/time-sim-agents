# Unified Single-Pod RunPod Execution Runbook — ALL 15 Corpora & 5 Axes (Hardened Anti-Hang v2)

> **Zero-Redundancy All-In-One Plan (Loop Engineering Run 4 + Anti-Hang & Qwen4 Native Preflight):**
> Reuses every result already saved on disk (`G0_baseline`, `S2_pot_sandbox`, `S_observer_acc`, `AMP_machine_log`, `router_jsd.csv`, `expert_selectivity.csv`, `DK v1`, `DK v2` offline 500 eps) and executes ALL remaining open hypotheses — **including compressed 6-turn Stage B (`A2` + F8 `prefill_last_token` `A3`/`A4`) + Axis-1 CFG + Axis-2 Live Cascade + Axis-3 DK v2 Real-LLM & H9 Injection + Phase B BF16 `M1/M2` Causal Erasure** — in **ONE `1× RTX PRO 6000 96GB` Pod session** with **zero silent hangs**.

---

## Verified Pod Image & Cost Envelope (`1× RTX PRO 6000 96GB`)
- **Recommended RunPod Template (100% RunPod SSH + CUDA 13.2 + PyTorch 2.15 preinstalled):**
  - **Image:** `runpod/pytorch:3.0.0-cu1320-torch2150-ubuntu2404` *(DO NOT use `cu1281`! `cu1320` matches Blackwell driver 595.91 + Qwen4 nightly vLLM wheel `vllm-0.35.0rc1.dev605+g1785f8e0d` in `< 60s` without re-downloading 4 GB of CUDA/torch).*
  - **Alternative Image (0s vLLM install, requires RunPod custom entrypoint JSON for `sshd`):** `vllm/vllm-openai:qwen4`
  - **Disk:** Container `>= 60 GB`, Volume `/workspace >= 100 GB`, Host RAM `>= 64 GB` (for Qwen4 20.5 GB N-gram offload).
- **Cost Estimate:**
  - Community Cloud (`~$1.69/hr`): ~25–34 min = **\$0.70 – \$0.96** (hard cap 42 min ≤ **\$1.18**)
  - Secure Cloud (`~$2.72/hr`): ~25–34 min = **\$1.13 – \$1.54** (hard cap 42 min ≤ **\$1.90**)
  - Fail-fast Smoke Gate aborts any broken server in **< 4 min (≤ \$0.18)**.

---

## Bulletproof Anti-Hang & Active 2-Minute Monitoring SOP

**Rule 1 — NEVER call raw `ssh`/`scp` without `scripts/ssh_watchdog.py`!**
Every remote command MUST go through `scripts/ssh_watchdog.py`, which enforces:
- `-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o TCPKeepAlive=yes`
- Hard local subprocess kill timeout (`--timeout`, returns exit code `124` — physically impossible to hang).
- Automatic CRLF→LF + UTF-8 BOM stripping (eliminates PowerShell 5.1 quoting/BOM bugs).

**Rule 2 — Detached Launch + Recurring 2-Minute Active Monitor:**
1. Upload bundle via bounded SCP (`--timeout 120`):
   ```powershell
   python scripts/ssh_watchdog.py upload --host <IP> --port <PORT> --local runs/code.tar.gz --remote /workspace/code.tar.gz --timeout 120
   ```
2. Launch `scripts/runpod_master_exec.sh` **detached** (returns in `< 5s`, zero fragile 30-min SSH pipe):
   ```powershell
   python scripts/ssh_watchdog.py launch --host <IP> --port <PORT> --local-script scripts/runpod_master_exec.sh --timeout 30
   ```
3. Immediately start a **recurring 2-minute `schedule` monitor** (`CronExpression="*/2 * * * *"`) that calls:
   ```powershell
   python scripts/ssh_watchdog.py monitor --host <IP> --port <PORT> --timeout 20
   ```
   - Inspects: `alive`, `pid`, `vllm_healthy`, `gpu_util_pct`, `vram_used_mib`, `log_age_s` (freshest file across `master_exec.log`, `vllm_server.log`, `runs/unified_final/*.log`, `status.json`), `heartbeat.json`, `hang_detected`, `error_detected`, `all_done`.
   - **Auto-flag HANG (`exit 125`)** if `log_age_s > 120s` AND `gpu_util_pct <= 2%`, or if `log_age_s > 360s`, or if SSH probe fails!
   - **On-Pod double protection:** `runpod_master_exec.sh` also runs `run_with_stall_guard` locally on the Pod to abort stalled stages (`240s` Phase A / `300s` Phase B) and enforce the `42 min` hard cutoff.
4. On `all_done == true`:
   - Cancel the 2-minute monitor schedule.
   - Download `/workspace/unified_final_complete.tar.gz` via `ssh_watchdog.py download --timeout 180` and verify `tar -tzf`.
   - **Immediately terminate ONLY our newly created Pod** (NEVER touch any pre-existing Pod!) and verify `\$0.000/hr`.

---

## Inside `scripts/runpod_master_exec.sh` (Automated 4-Stage Pipeline)
0. **Preflight (< 60s):** Verifies `Qwen4MoeForConditionalGeneration` in `ModelRegistry`, `qwen4_moe` in `transformers.CONFIG_MAPPING`, and `llguidance` installed (auto-installs verified wheel `vllm-0.35.0rc1.dev605+g1785f8e0d` + `transformers` git `--no-deps` if on `cu1320` PyTorch; 0s no-op on `vllm/vllm-openai:qwen4`).
1. **Phase A1 (~3–5 min):** Launches `scripts/runpod_vllm_launch.sh` (`VLLM_USE_RUST_FRONTEND=1`, `--max-logprobs 20`, `--language-model-only`, APC, `llguidance` backend, `540s` wait with `240s` startup stall abort) → runs **5-second Preflight Smoke Gate** verifying `top_logprobs=20`, `structured_outputs.regex`, and `structured_outputs.grammar` (Lark).
2. **Phase A2 (~10–14 min):** Runs `scripts/run_unified_all_in_one.py` (`val n=36` → Stage A → 6-turn Stage B + immediate `trials_phase_b.jsonl` export → Axis-1 CFG → Axis-3 DK v2 + H9 → Axis-2 Live Cascade `c=1`).
3. **Phase B (~10–13 min):** Stops vLLM (frees 96 GB VRAM) → runs `src/mech_probe.py` (`BF16`, `--no-router --layers 24,36 --keep-last 1 --batch-size 16`) → `src/mech_steer.py geometry` → `src/mech_steer.py steer` (`--last-token-only` F8).
4. **Bundle & Signal (< 30s):** Writes `/workspace/unified_final_complete.tar.gz`, sets `heartbeat.json` to `ALL_DONE_READY_FOR_SCP`.
