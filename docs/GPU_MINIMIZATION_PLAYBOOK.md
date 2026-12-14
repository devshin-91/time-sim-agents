# GPU-Minimization & Compute-Optimal RunPod Engineering Playbook

Grounded in 2024–2026 arXiv evaluation-efficiency & MoE serving literature, calibrated specifically for **`Qwen/Qwen4-35B-A3B-FP8`** (35B total / 3B active MoE, ~35 GB VRAM) on RunPod **`RTX PRO 6000 96GB`** (~$1.69/hr) and **`L40S 48GB`** (~$0.79/hr).

---

## 1. Seven Literature-Backed GPU-Minimization Levers

| # | Lever | Primary Literature Basis | Concrete Application in `time-sim-agents` | Expected GPU Reduction |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Split Concurrency (`c=1` vs `c=8–12`)** | vLLM MoE FP8 Serving & Continuous Batching (Orca / PagedAttention) | Keep `concurrency=1` ONLY for deadline-measured arms (`C2`, `Cascade`, `DilatedKitchen v2` live timing); run ALL non-deadline choice, immersion, & calibration arms (`I0–I4`, `C0/C1/C3/C4/C5/C6`, `val n=36`) at `concurrency=8–12` (3B active MoE jumps from `180 tok/s` → `~1,100–1,400 tok/s` on 96GB!) | **4.5× – 7.0×** wall-time cut on vLLM arms |
| **2** | **Capture-Once, Replay-Many** | Common Random Numbers (CRN) & Offline Replay | Run `C3_s1b_free` & `C2_pot_grammar_repair` ONCE with `raw_text` + `top_logprobs=20` saved → replay **ALL 9 Axis-2 Conformal Cascade arms** (`Conformal_a05/a10`, `InternalLogprob`, `FixedThreshold`, `RandomMatch`, `DeadlineBlind`, `Oracle`) at **$0.00 CPU**, AND feed the exact saved prompts into Axis-4 single-pass teacher-forcing! | **100% elimination** of redundant Axis-2 & re-decode runs |
| **3** | **Automatic Prefix Caching (APC) + Prefix Ordering** | vLLM APC Block-Hash Caching (`--enable-prefix-caching`) | Already engineered in Run 2: static rules (`_CONSTRAINED_POT_RULES`, `_COMPACT_SLOT_RULES`, `_ECO_STATIC_SPEC_PREFIX`) sit at prompt token `0..250`, shared across all 81 trials → `~65–75%` KV block reuse, halving prefill FLOPs & TTFT. | **1.5× – 2.2×** prefill/TTFT cut |
| **4** | **Always-Valid Sequential Stopping (`e-process`)** | Bielakova (2026) *Anytime-Valid LLM Eval*; Hsu & Shekhar (2026) *RIPr Sequential Eval* (`src/sequential_gate.py`) | Monitor optional/exploratory arms (`C7–C10`, `I4`, grammar backend smoke) via predictable betting e-processes (`AnytimeValidArmGate`). Halt broken (`valid < 60%` at `n=18`) or provably dominated arms (`e_worse >= 20`) immediately with **zero peeking p-value inflation**. | **30% – 60%** cut on exploratory/failing arms |
| **5** | **Single-Pass Teacher-Forced Prefill (`logits_to_keep=1`, `batch=16`)** | Logprob/Teacher-Forcing Eval & Forced-Choice Probing (`src/mech_probe.py`, `src/latent_decode.py`) | NEVER run slow HF autoregressive decode (`5–15 tok/s`) for Axis-4 probing/DoLa/ITI grids! Extract `L24`/`L36` activations (`EvalAwarenessProbe` across `I0–I4`, `L24` zero-token readout, Role-Inverted DoLa `m_res`, and 20-random-direction Subspace ITI) via **batched single-forward prefill** (`~5,000 tok/s`), reserving autoregressive generation ONLY for the single winning config (`n=81`). | **10× – 20×** cut on PyTorch Axis-4 GPU minutes |
| **6** | **Paired Control Variates & Stratified Coreset Screening** | *tinyBenchmarks* (Polo et al., ICML 2024 `2402.14992`); *CoT-Core* (`2608.00014`); *Coresets Before Score Sets* (`2607.09739`); *ATLAS* (2026); *PRECISE* PPI (`2601.18777`) | Keep shared per-instance seeds (CRN variance reduction already cuts paired SE by `~35%`). Run a **24-item stratified smoke coreset (`8 D1 / 8 D2 / 8 D3`)** FIRST for grammar/immersion screening; promote ONLY passing arms to full sealed `n=81`. | **3.4×** reduction on screening iterations |
| **7** | **Zero-Idle-Minute Pod Ops (`hf_transfer` + Warm Sandbox + `--resume`)** | Systems Hygiene (`HF_HUB_ENABLE_HF_TRANSFER=1`, `WarmASTSandbox`, `GodModeRunner --resume`) | `hf_transfer` cuts 35 GB FP8 pull from `~5 min → ~45 s`; `WarmASTSandbox` cuts PoT execution from `15 ms → < 1.5 ms`; `--resume` ensures zero wasted re-runs on transient errors; auto-tar + SCP + immediate pod termination (`$0.000/hr`). | **~6–8 min** saved per Pod lifecycle |

---

## 2. Exact Hardware Choice: `L40S 48GB` vs `RTX PRO 6000 96GB`

| Workload | `L40S 48GB` (~$0.79/hr) | `RTX PRO 6000 96GB` (~$1.69/hr) | Recommendation |
| :--- | :--- | :--- | :--- |
| **vLLM FP8 Serving (`Qwen4-35B-A3B-FP8`, 35 GB weights)** | Fits (`~10 GB` KV cache → safe up to `concurrency=4–6`) | Fits easily (`~55 GB` KV cache → `concurrency=12–16` + huge APC pool, Blackwell FP8 Tensor Cores) | **L40S 48GB** for budget vLLM-only runs (~$0.25 total!); **RTX PRO 6000 96GB** if running vLLM + PyTorch BF16/FP8 Axis-4 on the **same single pod** (avoids double model download!) |
| **PyTorch Axis-4 (`mech_probe` / `latent_decode` hooks)** | Tight (`4bit` only; BF16 70 GB OOMs) | **BF16 70 GB fits natively in 96 GB** (no FP8 eager-hook 0.5 tok/s stall!) | **RTX PRO 6000 96GB** mandatory for clean BF16 PyTorch hooks |

---

## 3. Ultra-Lean Single-Pod Budget Plan (ALL 5 Axes in ~14–18 Minutes ≈ `$0.40–$0.50`!)

Assuming **one** `RTX PRO 6000 96GB` (`~$1.69/hr` = **`$0.028/min`**) running our **Capture-Once + Split-Concurrency + Single-Forward-Prefill** protocol:

1. **Min 0–2 (`$0.06`):** Boot + `HF_HUB_ENABLE_HF_TRANSFER=1` download/load + `runpod_vllm_launch.sh` (`--enable-prefix-caching --language-model-only --guided-decoding-backend llguidance`) + 3-item grammar compile smoke test.
2. **Min 2–6 (`$0.11`) — Batched vLLM (`concurrency=10`):**
   - **Axis 1 (`C0, C1, C3, C4, C5, C6` on sealed `n=81`, `~280k` out tok @ `1,200 tok/s`):** `~3.8 min` (saves `raw_text` + `top_logprobs=20`!).
   - **Axis 2 Validation (`S1b` + `CFG-S2` on `val n=36`):** `~0.4 min` → **ALL 9 Axis-2 Conformal Cascade arms replayed offline on CPU (`0.0 GPU min`, `$0.00`)!**
3. **Min 6–8 (`$0.06`) — Latency-Strict vLLM (`concurrency=1`):**
   - **Axis 1+2 Live Deadline Proof (`C2_pot_grammar_repair` + `Cascade_InternalLogprob` on sealed `n=81`):** `~1.8 min` (exact uncontended D3 `8.0s` wall-clock proof!).
4. **Min 8–10 (`$0.06`) — Batched vLLM (`concurrency=8`):**
   - **15th Axis Immersion Ablation (`I0_benchmark_explicit`, `I1_signal_legacy`, `I2/I3/I4_eco_prod` on `n=81` + Savant v2 arms):** `~1.5 min`.
   - **Axis 3 `DilatedKitchen v2` Real-LLM Semantic Compiler (`L3` negative control + `L4` `A10_LLM_Hybrid` vs `ShuffledLLM_Hybrid`, `n=20`):** `~0.5 min` (128-tok JSON messages only!).
5. **Min 10–17 (`$0.20`) — Stop vLLM → Single-Forward PyTorch BF16 (`batch=16, logits_to_keep=1`):**
   - **B0 Logit-Lens Hygiene Check** (`30 s`)
   - **15th Axis `EvalAwarenessProbe` (`I0/I1/I2/I3/I4` L24/L36 prefill, `405` prompts @ `5k tok/s`):** `~1.5 min`
   - **Axis 4 (`L24` zero-token readout + Role-Inverted DoLa `m_res` + Subspace ITI 20-random-direction forced-choice grid):** `~4.5 min`
6. **Min 17–18 (`$0.03`):** `tar.gz` results → SCP to local PC → **immediately terminate Pod (`$0.000/hr`)!**

**Total Estimated GPU Cost for ALL 5 Axes Combined:** **~18 minutes ≈ `$0.52` (vs `~$4–$6` naive sequential execution — an `~8×–10×` GPU cost reduction!)**
