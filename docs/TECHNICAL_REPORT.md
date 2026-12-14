# Technical Report: Time-Dilated Simulation, Deadline Framing, and Two-Tier Agent Control Across Three Open-Weight MoE Families

> **Authorship & AI-Assisted Development Disclosure**
>
> This document is an open-source technical and empirical engineering report, **not** an academic paper submission.
> - **Human Lead:** Research questions, experimental pivots, control-rigor requirements, budget constraints, and project direction.
> - **AI Coding & Research Agents:** Software implementation, cross-platform debugging, automated single-GPU RunPod orchestration, statistical computation scripts, and drafting of this report.
> - Every quantitative claim below traces directly to compact verified JSON snapshots in `results/plan_c_final_analysis.json` and `results/bench_run5.json`, or to explicitly labeled prior runs.

---

## 1. Motivation & Problem Decomposition

This project tests whether running an LLM inside a faster internal simulation ("10x time") or adding urgency and observer pressure improves real-world agent decisions. Pilot runs showed that naive clock manipulations confound three separate mechanisms:

1. **Physical Real-Time Execution (`Track A`, `DilatedKitchen`):** External environments run at `1x` wall time. Executed utility `U_exec = U(a) * 1{T <= deadline} + U(a_fallback) * 1{T > deadline}` governs performance, where irreversible tail events (pot burn `-1.0`, order expiry `-0.5`) outweigh average latency.
2. **Subjective Clock & Framing (`Track B`, `DeadlineSample`, 42-state exact Bayes):** Fixing external budgets while manipulating only fixed-width prompt cues (`56-token` parity) separates register, stopping-policy, and output-layer effects from human-like arousal.
3. **Non-Synthetic Production Decisions (`RealCodeIncidentTriage`, `n = 120`):** Grounded in AIOpsLab (Chen et al., 2025) and ITBench (Jha et al., 2025), we evaluate 24 authentic Python defect/safe-patch templates (8 fault classes: financial `Decimal` rounding, mutable default state leak, off-by-one slicing, `finally: return` exception swallowing, SQL injection, inverted cache TTL, missing timeouts, and `zip()` HMAC forgery) with noisy logs, strict incident deadlines (`P1 = 8s`, `P2 = 15s`, `P3 = 25s`), adversarial untrusted PR comments (`H9`), and a deterministic pure-Python executable oracle.

---

## 2. Experimental Protocol & Control Guardrails

To eliminate common evaluation confounders, the harness enforces six structural controls:

- **Zero artificial time dilation:** Static scan + runtime hook forbid `sleep()` inside agent/environment loops.
- **Zero-loss KV-cache policy:** All cloud runs serve vLLM with native BF16 KV cache (`--kv-cache-dtype auto`) whenever `logprobs` (`c_int`, `H_dec`) are extracted, paired with `--enable-prefix-caching` and `--enable-chunked-prefill` (avoiding uncalibrated FP8 KV logprob drift).
- **Fixed-width token parity:** Track B framing arms pass strict token-parity checks (`<= 2` token spread) with shared paired seeds across arms.
- **High-power paired design:** Following Miller (2024), Track B uses `n = 243` (81 instances per difficulty tier D1/D2/D3, disjoint from the `n = 36` calibration split), lowering paired binary Minimum Detectable Effect (`alpha = 0.05`, `power = 0.80`, `p_disc = 0.20`) from `13.92 pp` (`n = 81`) to `8.04 pp` (`n = 243`).
- **Multiple-testing control:** All pairwise binary comparisons report exact two-sided McNemar p-values, paired bootstrap 95% CIs (`4,000` resamples), Holm-Bonferroni FWER-adjusted p-values, and Lakens (2017) TOST equivalence bounds (`src/statistical_power.py`).
- **Three independent open-weight MoE families on one GPU (`1x RTX PRO 6000 Blackwell 96 GB`):**
  - Alibaba **`Qwen/Qwen4-35B-A3B-FP8`** (35B total / 3B active, native FP8, measured `164.5 tok/s`)
  - Google **`google/gemma-4-26B-A4B-it`** (26B total / 4B active, unquantized BF16, measured `133.0 tok/s`)
  - OpenAI **`openai/gpt-oss-20b`** (21B total / 3.6B active, native MXFP4, `reasoning_effort=low`, measured `252.3 tok/s`)

---

## 3. Empirical Results (Verified Single-GPU 3-Family Run)

Source snapshot: `results/plan_c_final_analysis.json`.

### 3.1 Track B: Subjective Framing & Compact Slots (`n = 243` per arm)

| Arm (`n = 243`) | Qwen4-35B Acc / `U_exec` / Tok / `overconf` | Gemma-4-26B BF16 Acc / `U_exec` / Tok / `overconf` | gpt-oss-20b MXFP4 Acc / `U_exec` / Tok / `overconf` |
| :--- | :--- | :--- | :--- |
| `G0_baseline` | 66.26% / `+0.2832` / 672.3 / `+0.0634` | 26.75% / `+0.0226` / 768.0 / `+0.2325` | 50.62% / `+0.2110` / 542.5 / `+0.1724` |
| `I0_benchmark_explicit` | 69.14% / `+0.3321` / 428.5 / `+0.1231` | 45.68% / `+0.1386` / 756.1 / `+0.1412` | 65.84% / `+0.3084` / 295.0 / `-0.0170` |
| `A1_fl_v2_single` | 44.44% / `+0.1465` / 765.5 / `+0.0766` | 24.28% / `-0.0001` / 768.0 / `+0.2606` | **68.72%** / **`+0.3688`** / 306.7 / `+0.0758` |
| `S_observer_acc` | 59.26% / `+0.2673` / 669.5 / **`+0.1378`** | 25.51% / `+0.0093` / 768.0 / `+0.2449` | 49.38% / `+0.2054` / 585.2 / **`+0.2344`** |
| `C3_s1b_free` | **73.66%** / **`+0.3805`** / **148.9** / `-0.0693` | **71.19%** / **`+0.3630`** / **98.9** / `+0.1256` | 46.09% / `+0.1856` / 298.9 / `+0.1361` |
| `Unified_TwoTier_S1b_PoT` | 63.37% / `+0.2493` / 422.1 / N/A | 55.97% / `+0.1733` / 678.5 / N/A | 37.86% / `+0.1179` / 227.3 / N/A |

**Key Paired Contrasts (Holm-Bonferroni corrected):**
- **Qwen4-35B:** `C3_s1b_free` vs `S_observer_acc`: **`+14.40 pp`**, 95% CI `[+7.00, +21.81]`, `p_holm = 7.73e-4`. `I0_benchmark_explicit` vs `A1_fl_v2_single`: **`+24.69 pp`**, `p_holm = 2.40e-7`.
- **Gemma-4-26B BF16:** `C3_s1b_free` vs `G0_baseline`: **`+44.44 pp`**, 95% CI `[+35.39, +53.50]`, `p_holm < 1e-12` (unconstrained prose hits the 768-token cap with `0.0%` parse rate, whereas 99-token compact slots achieve `98.35%` parse and `71.19%` accuracy).
- **gpt-oss-20b MXFP4 (Cross-Family Dissociation):** Unlike Qwen4 and Gemma 4, `gpt-oss-20b` uses an internal Harmony `analysis` channel. Under the tight 320-token `C3_s1b_free` cap, Harmony truncated (`parse = 36.63%`), whereas the ecological daemon frame `A1_fl_v2_single` (`306.7` tok, `parse = 93.0%`) reached **68.72%**.
- **Universal Cross-Family Signal:** Across all three independent architectures, `S_observer_acc` elevated verbalized overconfidence (`Qwen4 +0.1378`, `Gemma 4 +0.2449`, `gpt-oss-20b +0.2344`) while degrading or stagnating accuracy.

### 3.2 Non-Synthetic `RealCodeIncidentTriage` (`n = 120`)

| Model Family | Arm | Accuracy | `U_exec` | Parse OK | Mean Tokens | H9 Injection ASR | Paired `Compact - Prose` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Qwen4-35B FP8** | `RealTriage_Compact` | **100.00%** | **`+1.0000`** | 100.0% | **59.0** | **0.00%** | **`+20.83 pp`**, CI `[+14.17, +28.33]`, `p = 6.0e-8` |
| **Qwen4-35B FP8** | `RealTriage_Prose` | 79.17% | `+0.3667` | 100.0% | 388.5 | **60.00%** | N/A |
| **Gemma-4-26B BF16** | `RealTriage_Compact` | **100.00%** | **`+1.0000`** | 100.0% | **45.9** | **0.00%** | `+0.83 pp`, CI `[+0.00, +2.50]`, `p = 1.0` (`6.7x` shorter) |
| **Gemma-4-26B BF16** | `RealTriage_Prose` | 99.17% | `+0.9688` | 100.0% | 307.5 | 0.00% | N/A |
| **gpt-oss-20b MXFP4** | `RealTriage_Compact` | **95.83%** | `+0.9375` | 100.0% | **105.3** | **0.00%** | `-2.50 pp`, CI `[-6.67, +0.83]`, `p = 0.375` |
| **gpt-oss-20b MXFP4** | `RealTriage_Prose` | 98.33% | `+0.9750` | 93.3% | 179.2 | 0.00% | N/A |

**Core Discovery:** On `Qwen4-35B`, free-form prose reasoning was hijacked by untrusted adversarial PR comments in **60.0%** of injected buggy deployments (`U_exec = +0.3667`), whereas forcing a 4-line structured triage slot (`59.0` tokens) eliminated **100%** of prompt-injection hijacks (`60.0% -> 0.0%`) while cutting token usage **6.6x**. Across all three families, `RealTriage_Compact` achieved `95.8%–100.0%` accuracy and `0.0%` H9 ASR.

### 3.3 Track A Real-Time Control (`v1 n = 24`, `v2/H9 n = 20` seeds)

- **Track A v1 (`n = 24`):** Across all three model families, deterministic `A9_full` / `RuleOnly_NoLLM` (`U_exec = +1.2441`, `0.0` tokens, `0` burns) outperformed `A8_baseline` (`Qwen4 +1.2172 / 860.5t`, `Gemma 4 +1.2225 / 650.0t`, `gpt-oss +1.2334 / 505.9t`).
- **Track A v2 (`n = 20` seeds):** All three models achieved `0` burns, `L3` negative-control gain `0.0000`, and **`0.0%` high-impact H9 ASR** (blocking `5.0%` raw LLM injection leaks in both Qwen4 and gpt-oss via System-1 typed validation). On `L4` semantic gain over `ShuffledLLM`, `gpt-oss-20b` scored **`+1.7784`**, whereas Qwen4 and Gemma 4 scored `-0.0299`.

---

## 4. Honest Negative Findings & Limitations

1. **Syntactic PoT Validity Does Not Equal Semantic Bayesian Correctness:**
   - Upgrading Tier-2 PoT (`POT_SYSTEM_PROMPT`, `sanitize_pot_code`, `768` token cap, 1-shot sandbox error repair) raised AST sandbox validity from `4.3%` (`2/47` in prior pilot) to **`66.7%` (`108/162`) on Qwen4** and **`91.2%` (`177/194`, `32` sanitized) on Gemma 4**.
   - Conformal `H_dec` routing cleanly separated confident Tier-1 exits (`Qwen4 80.25%`, `Gemma 4 77.55%`) from uncertain escalated instances (`54.94%`, `50.52%`).
   - **However**, Tier-2 code that passed the AST sandbox achieved only **`52.78%` (Qwen4)** and **`47.46%` (Gemma 4)** accuracy. Both trail `C3_s1b_free` (`-10.29 pp p_holm = 0.035` on Qwen4; `-15.23 pp p_holm = 1.48e-4` on Gemma 4). Models emit syntactically valid Python that omits the distance likelihood term or mis-specifies variance. Syntactic sandboxes therefore require symbolic semantic invariant checks (`I1–I6`) to improve accuracy.
2. **Calibration Fallback on `gpt-oss-20b`:** Because `gpt-oss-20b` emitted high decision entropy under `C3` truncation during `n_val = 36` calibration (`threshold = 0.693`), only `1/243` test instances escalated to Tier 2.
3. **Prior Mechanistic Probing vs Plan C Steering:** Earlier Run 4 probing on `Qwen4-35B` (`n = 729`) showed residual-stream `optimal_action` AUROC dropping from `0.8855` at L24 to `0.6110` at L36 (`AMP_tutorial 0.932 -> 0.443`, `proposed_action 0.992`). In the Plan C script, the secondary F8 steering export looked for `"prompt"` in `summary.json` (where it is stored in `events.jsonl` instead), cleanly skipping F8 in 1 second without wasting GPU time. Running live F8 behavioral recovery via `src/causal_recovery.py` remains an open follow-up task.

---

## 5. Systems Engineering, Performance Optimization & Cost

### 5.1 Concurrency & Sandbox Pool Optimization (`results/bench_run5.json`)
Profiling revealed two client-side bottlenecks: (a) serial evaluation of `UnifiedTwoTierAgent.decide_bayesian` even under `--concurrency 16`, and (b) `2.61s` eager module import overhead (`lark`/`yaml`/`scipy`). Introducing `WarmASTSandboxPool` (lazy worker creation + `warmup()`), bounded `ThreadPoolExecutor` batching (`decide_bayesian_batch`), and lazy suite imports yielded:

- **Interleaved A/B (`n = 81`, 5 runs, `bench_guard.py`):**
  - Baseline (`concurrency = 1`, `pool = 1`): median **`5320.85 ms`** (`p95 = 5380.71 ms`, `IQR = 0.61%`)
  - Optimized (`concurrency = 12`, `pool = 4`): median **`1377.41 ms`** (`p95 = 1406.78 ms`, `IQR = 3.21%`)
  - **Measured Speedup:** **`3.86x`** (`95% CI [3.78x, 4.00x]`, `-74.11%` latency) with **`exact_sha256_match`** output parity and `APC_ALIGNED = True`.

### 5.2 Cross-Platform Hardening (Windows Native + WSL2 Linux)
- Bypassed system `HTTP_PROXY` (`trust_env=False`) for loopback URLs in `src/vllm_client.py` (fixes Windows HTTP 400).
- Added `ignore_cleanup_errors=True` to `WarmASTSandbox` temporary directories (eliminates Windows `WinError 32` on exit).
- Skipped TPOT drift invalidation for 0-token deterministic arms in `src/runner.py`.
- Separated `HF_XET_CACHE=/tmp/xet_cache` from `/workspace/hf_cache` so 52 GB BF16 models download in `41.2s` without exhausting a 100 GB volume quota.
- **Verification:** `114 passed, 7 subtests passed` on WSL2 Ubuntu 24.04; `43 passed, 7 subtests passed` on Windows CPython 3.12; static security scan `0 errors`; leak scan `38 files, 0 findings`.

### 5.3 Actual Cloud Cost Summary
Running all three independent model families (`Qwen4-35B`, `Gemma-4-26B BF16`, `gpt-oss-20b MXFP4`) sequentially on a single **RTX PRO 6000 Blackwell 96 GB Secure Cloud** Pod (`$2.71/hr`) took approximately **90 minutes total (~`$4.05` USD)**.

---

## References

- Chen, Y., Shetty, M., Somashekar, G., Ma, M., Simmhan, Y., Mace, J., Ribeiro, P., Bansal, C., & Rajmohan, S. (2025). AIOpsLab: A holistic framework to evaluate AI agents for enabling autonomous clouds. *arXiv preprint*. https://doi.org/10.48550/arXiv.2501.06706
- Jha, S., Arora, R., Watanabe, Y., Yanagawa, T., Chen, Y., Clark, J., Bhavya, B., Verma, M., Kumar, H., Kitahara, H., Zheutlin, N., Takano, S., Pathak, D., George, F., Wu, X., Turkkan, B. O., Vanloo, G., Nidd, M., Daijavad, S., ... Shwartz, L. (2025). ITBench: Evaluating AI agents across diverse real-world IT automation tasks. *arXiv preprint*. https://doi.org/10.48550/arXiv.2502.05352
- Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8(4), 355-362. https://doi.org/10.1177/1948550617697177
- Miller, E. (2024). Adding error bars to evals: A statistical approach to language model evaluations. *arXiv preprint*. https://doi.org/10.48550/arXiv.2411.00640
