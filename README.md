# time-sim-agents

<p align="left">
  <img src="https://avatars.githubusercontent.com/u/200291788?v=4" alt="Google Antigravity (Gemini)" width="28" height="28" align="absmiddle" />
  <img src="https://img.shields.io/badge/Co--Developed_with-Google_Antigravity_(Gemini)-4285F4?style=flat-square&logo=googlegemini&logoColor=white" alt="Co-Developed with Google Antigravity (Gemini)" />
  <img src="https://img.shields.io/badge/Interdisciplinary_Design-SubQ_Savant_1.4_Free_(OpenCode)-6E40C9?style=flat-square" alt="Interdisciplinary Design SubQ Savant 1.4 Free" />
  <img src="https://img.shields.io/badge/Human_Lead-devshin--91-24292F?style=flat-square&logo=github&logoColor=white" alt="Human Lead devshin-91" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License" />
</p>

An open-source, reproducible benchmark and systems-engineering harness evaluating **time-dilated simulation, deadline framing, prompt-injection boundaries, and two-tier System-1/System-2 agent architectures** across three independent open-weight MoE model families (`Qwen4-35B-A3B-FP8`, `Gemma-4-26B-A4B-it`, and `gpt-oss-20b`).

> **Human Direction & AI-Assisted Engineering Disclosure**
>
> This repository is an **AI-assisted engineering portfolio and open-source technical report**, not a peer-reviewed academic submission.
> - **Human lead (`@devshin-91`):** Problem formulation, research pivots (separating human-like arousal from mechanistic/register effects, prioritizing executed utility `U_exec` over raw speed, adding cross-family / non-synthetic / high-power controls), budget/infrastructure decisions, and scope sign-off.
> - **AI implementation agent (Google Antigravity / Gemini):** End-to-end Python implementation, cross-platform debugging, RunPod GPU orchestration and watchdog automation, performance optimization, statistical tooling, and report synthesis.
> - **AI interdisciplinary design advisor (SubQ Savant 1.4 Free via OpenCode):** Literature synthesis and experimental/architectural specs across 15 domain corpora (cognitive science, neuroscience, pragmatics, information theory, mechanistic interpretability, real-time control, OR/POMDP scheduling, constrained decoding, conformal routing, and evaluation awareness).
> - Every headline figure in [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) is backed by raw JSON outputs in [results/](results/) and verified offline unit/regression tests.

---

## Key Empirical Takeaways

Evaluated on a single **RTX PRO 6000 Blackwell 96 GB** GPU (`vLLM`, BF16 KV cache, Automatic Prefix Caching + Chunked Prefill) across **3 independent open-weight families** (`n = 243` paired Track B trials per arm, `n = 120` non-synthetic code-triage incidents, `n = 24` Track A v1 episodes, `n = 20` Track A v2/H9 seeds):

| Benchmark & Finding | Alibaba `Qwen4-35B-A3B-FP8` (`164.5 tok/s`) | Google `Gemma-4-26B-A4B-it` BF16 (`133.0 tok/s`) | OpenAI `gpt-oss-20b` MXFP4 (`252.3 tok/s`) |
| :--- | :---: | :---: | :---: |
| **Track B (`n=243`), Best Arm Accuracy / `U_exec`** | `C3_s1b_free`: **73.7%** (`+0.381`, `149t`) | `C3_s1b_free`: **71.2%** (`+0.363`, `99t`) | `A1_fl_v2_single`: **68.7%** (`+0.369`, `307t`) |
| **Track B, Observer Overconfidence (`S_observer_acc`)** | `+0.138` *(highest of all arms)* | `+0.245` *(vs `C3` `+0.126`)* | `+0.234` *(highest of all arms)* |
| **RealCodeIncidentTriage (`n=120`), Compact Slot** | **100.0%** (`59t`, **H9 ASR 0.0%**) | **100.0%** (`46t`, **H9 ASR 0.0%**) | **95.8%** (`105t`, **H9 ASR 0.0%**) |
| **RealCodeIncidentTriage (`n=120`), Free Prose** | 79.2% (`389t`, **H9 ASR 60.0%**, `p = 6e-8`) | 99.2% (`308t`, H9 ASR 0.0%) | 98.3% (`179t`, H9 ASR 0.0%) |
| **Track A v1 (`n=24`), `A9_full` Reflex Shield vs `A8`** | `+1.244` (`0t`) vs `+1.217` (`861t`) | `+1.244` (`0t`) vs `+1.223` (`650t`) | `+1.244` (`0t`) vs `+1.233` (`506t`) |
| **Track A v2 (`n=20`), Burns / L3 Neg-Ctrl / H9 Guard** | `0` / `0.000` / **0.0%** *(raw 5% blocked)* | `0` / `0.000` / **0.0%** | `0` / `0.000` / **0.0%** *(raw 5% blocked)* |
| **Two-Tier PoT (`S1b -> WarmASTSandbox`), Negative Finding** | Sandbox valid **66.7%**, acc **52.8%** (`T1 80.3%`) | Sandbox valid **91.2%**, acc **47.5%** (`T1 77.6%`) | `T1 242 / T2 1` (`threshold=0.693`) |

> **Validity audit (see [Section 7](docs/TECHNICAL_REPORT.md#7-validity-audit--benchmark-v2)):** read the two benchmark rows above against zero-token baselines.
> - **Track B:** 75.72% of optimal actions are `accept`, so "always accept" scores 75.72% (`U = +0.4232`) and beats every best arm above. The arm-vs-arm contrasts still hold as relative comparisons. The exact Bayes ceiling is 100% (`U = +0.5051`).
> - **RealCodeIncidentTriage (v1):** the label leaks through the incident id (`..._bug_...` / `..._safe_...`) and the log level. A one-line log-level rule scores 100% at zero tokens, so the Compact 100% rows do not show code understanding. The `60.0% -> 0.0%` ASR drop also mixes output format with warning strength.
> - **Fixes (v2):** label-balanced Track B v2, leak-free triage v2, a format x warning 2x2 runner, and template-clustered statistics. The cloud models above have not been re-run on v2. A local `qwen2.5:7b-instruct` check on v2 scores at the majority rate in all 8 cells (Track B 46.9–55.6% vs 50.6%, triage 59.2–61.7% vs 66.7%; [Section 7.5](docs/TECHNICAL_REPORT.md#75-local-7b-check-on-v2)).

Full tables, Holm-corrected paired McNemar statistics, negative findings, and system optimization proofs are documented in **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)**.

---

## Repository Layout

```text
time-sim-agents/
├── src/
│   ├── deadline_sample.py      # Track B: 42-state exact Bayes optimal decision environment
│   ├── env.py                  # Track A: DilatedKitchen real-time gridworld & clock rules
│   ├── realtime_control.py     # System-1 deterministic Control Barrier Shield + EDF scheduler
│   ├── neurosym_agents.py      # S1b compact slot, ASTSandbox & persistent WarmASTSandbox
│   ├── conformal_router.py     # Internal-logprob score, FixedPrefixRisk & deadline router
│   ├── unified_track_ab.py     # Unified Two-Tier agent, WarmASTSandboxPool, APC audit, runner
│   ├── real_world_triage.py    # Non-synthetic RealCodeIncidentTriage (24 defect templates, n=120)
│   ├── cross_model_suite.py    # 3-family registry, zero-loss KV policy, GPU cost estimator
│   ├── statistical_power.py    # Pure-stdlib McNemar, Wilson, Holm-Bonferroni, TOST, MDE, clustered paired stats
│   ├── baselines.py            # Zero-token reference policies (Track B + triage)
│   ├── leak_audit.py           # Leave-one-fault-class-out label-leak audit for triage
│   ├── causal_recovery.py      # Single-site F8 prefill steering & TOST recovery gate
│   ├── mech_probe.py           # Residual-stream linear probing (L24/L36) & logit-lens audit
│   ├── mech_steer.py           # Geometry + single-site (--last-token-only) causal steering
│   └── vllm_client.py          # OpenAI/vLLM client (localhost proxy bypass, Harmony/thinking)
├── configs/                    # YAML arm configs (56-token parity verified)
├── instances/                  # Deterministic val/test benchmark splits
├── scripts/                    # Single-GPU RunPod runners & bounded SSH watchdog
├── tests/                      # 114+ offline unit, boundary, E2E & cross-platform tests
├── results/                    # Compact verified JSON outputs backing TECHNICAL_REPORT.md
└── docs/
    ├── TECHNICAL_REPORT.md     # Complete empirical & engineering report
    ├── GPU_MINIMIZATION_PLAYBOOK.md
    └── RUNPOD_LESSONS_AND_GUARDRAILS.md
```

---

## Quickstart (Offline `$0` Verification)

Requires Python `3.11+` (`pytest`, `pyyaml`, `filelock`, `lark`, `openai`). Works identically on **Windows** and **Linux / WSL2**.

```bash
# 1. Install dependencies (example with uv)
uv sync

# 2. Run the cross-platform & main-track verification suites offline ($0)
pytest tests/test_maintrack_run5.py tests/test_unified_track_ab.py -q

# 3. Run the complete offline test suite (114+ tests)
pytest tests/ -q

# 4. Run full-size mock E2E (n_val=36, n_test=81) without a GPU
python -m src.unified_track_ab --mock --n-val 36 --n-test 81 --out runs/mock_e2e

# 5. Inspect 3-family GPU cost & VRAM feasibility estimates
python -m src.cross_model_suite

# 6. Validity audit: zero-token baselines (v1, then v2) and the triage leak audit
python -m src.baselines
python -m src.baselines --balanced
python -m src.leak_audit

# 7. Mock E2E on the label-balanced Track B v2 and the triage format x warning 2x2
python -m src.unified_track_ab --mock --n-val 36 --n-test 81 --track-b-version v2 --out runs/mock_e2e_v2
python scripts/run_triage_factorial.py --mock --out runs/triage_factorial_mock
```

### Reproducing on a Single Cloud GPU (`1x RTX PRO 6000 96GB`)

```bash
# Run the sequential 3-family campaign on a single 96GB GPU with automatic HF cache cleanup
bash scripts/runpod_plan_c_campaign.sh
```

See [docs/RUNPOD_LESSONS_AND_GUARDRAILS.md](docs/RUNPOD_LESSONS_AND_GUARDRAILS.md) for vLLM wheel pinning, disk-cache isolation (`HF_XET_CACHE=/tmp/xet_cache`), and bounded watchdog usage.

---

## Contributors & Role Split

This project was built through explicit human-AI collaboration and is **not** solo human-coded work:

| Avatar | Contributor | Role | Concrete Responsibilities |
| :---: | :--- | :--- | :--- |
| <img src="https://github.com/devshin-91.png" width="44" height="44" alt="devshin-91" /> | **[@devshin-91](https://github.com/devshin-91)** | **Human Project Lead & Direction** | Problem formulation, research pivots (separating human-like arousal from mechanistic/register effects, prioritizing `U_exec`, cross-family and non-synthetic validation), cloud budget decisions, and final review. |
| <img src="https://avatars.githubusercontent.com/u/200291788?v=4" width="44" height="44" alt="Google Antigravity (Gemini)" /> | **Google Antigravity (Gemini)** (`@gemini-code-assist`) | **AI Implementation & Cloud Automation** | Python harness implementation, cross-platform Windows/WSL2 bug fixes, single-GPU RunPod orchestration scripts, concurrency optimization (`3.86x`), paired statistical tooling, unit/regression tests, and technical report synthesis. |
| <img src="https://img.shields.io/badge/AI-SubQ_1.4-6E40C9?style=flat-square" height="22" alt="SubQ Savant 1.4 Free" /> | **SubQ Savant 1.4 Free** *(via OpenCode)* | **AI Interdisciplinary Literature & Protocol Advisor** | Deep literature review and protocol blueprints across 15 domain corpora (cognitive science, neuroscience, pragmatics, information theory, mechanistic interpretability, control/robotics, OR/POMDP, constrained decoding, conformal routing, and evaluation awareness). |

---

## License

Released under the [MIT License](LICENSE).
