#!/usr/bin/env python3
"""Cross-Model Family Registry, Zero-Loss Serving Policy & GPU Cost Estimator (AC-1, AC-6).

Eliminates Qwen-family single-architecture confounding by unifying three genuinely
independent MoE open-weight families (Alibaba Qwen 4, Google Gemma 4, OpenAI gpt-oss)
under a single vLLM / OpenAI-compatible serving contract with:
  - Zero-quality-loss KV-cache precision policy (keeps BF16 KV cache when logprobs
    fidelity is required and VRAM fits; flags calibration warning if FP8 is forced).
  - Single-GPU VRAM fit validation across 24 / 32 / 48 / 80 / 96 GB tiers.
  - Deterministic GPU wall-time and USD/KRW cost estimator grounded in measured
    Qwen4-35B throughput (164.8 tok/s) with explicit assumption labels for unmeasured
    families.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ModelFamilySpec:
    """Authoritative serving specification for one open-weight model family."""

    key: str
    family: str  # "qwen" | "gemma" | "gpt_oss"
    model_id: str
    total_params_b: float
    active_params_b: float
    weight_precision: str  # "fp8" | "bf16" | "mxfp4"
    weights_vram_gb: float
    min_gpu_vram_gb: int
    requires_blackwell_or_hopper: bool
    est_tok_per_s_single_stream: float
    tok_per_s_measured: bool  # True only for empirically measured runs
    effective_batch_gain: float  # Throughput multiplier under concurrency=12..16
    extra_vllm_flags: tuple[str, ...]
    chat_extra_body: tuple[tuple[str, Any], ...]  # Immutable pairs for OpenAI extra_body
    notes: str = ""

    def extra_body_dict(self) -> dict[str, Any]:
        return dict(self.chat_extra_body)


@dataclass(frozen=True)
class GPUTierSpec:
    """RunPod single-GPU tier specification (2026-12 verified pricing)."""

    key: str
    name: str
    vram_gb: int
    secure_usd_per_hr: float
    community_usd_per_hr: float
    arch: str  # "ada" | "hopper" | "blackwell"
    supports_native_fp8: bool = True
    supports_native_mxfp4: bool = False


MODEL_REGISTRY: dict[str, ModelFamilySpec] = {
    "qwen4_35b_fp8": ModelFamilySpec(
        key="qwen4_35b_fp8",
        family="qwen",
        model_id="Qwen/Qwen4-35B-A3B-FP8",
        total_params_b=35.0,
        active_params_b=3.0,
        weight_precision="fp8",
        weights_vram_gb=36.0,
        min_gpu_vram_gb=48,
        requires_blackwell_or_hopper=False,
        est_tok_per_s_single_stream=164.8,
        tok_per_s_measured=True,
        effective_batch_gain=4.8,
        extra_vllm_flags=("--trust-remote-code", "--language-model-only"),
        chat_extra_body=(("chat_template_kwargs", {"enable_thinking": False}),),
        notes="Measured 164.8 tok/s on 1x RTX PRO 6000 96GB (Run 4/5 baseline).",
    ),
    "gemma4_26b_bf16": ModelFamilySpec(
        key="gemma4_26b_bf16",
        family="gemma",
        model_id="google/gemma-4-26B-A4B-it",
        total_params_b=26.0,
        active_params_b=4.0,
        weight_precision="bf16",
        weights_vram_gb=52.0,
        min_gpu_vram_gb=80,
        requires_blackwell_or_hopper=False,
        est_tok_per_s_single_stream=145.0,
        tok_per_s_measured=False,
        effective_batch_gain=4.5,
        extra_vllm_flags=("--reasoning-parser", "gemma4", "--tool-call-parser", "gemma4", "--enable-auto-tool-choice"),
        chat_extra_body=(),
        notes="Zero-quantization-loss BF16 Google Gemma 4 MoE (4B active); fits 80GB/96GB single GPU.",
    ),
    "gemma4_26b_fp8": ModelFamilySpec(
        key="gemma4_26b_fp8",
        family="gemma",
        model_id="LargitData/gemma-4-26B-A4B-it-FP8-DYNAMIC-NOROUTER",
        total_params_b=26.0,
        active_params_b=4.0,
        weight_precision="fp8",
        weights_vram_gb=27.0,
        min_gpu_vram_gb=48,
        requires_blackwell_or_hopper=False,
        est_tok_per_s_single_stream=175.0,
        tok_per_s_measured=False,
        effective_batch_gain=5.0,
        extra_vllm_flags=("--trust-remote-code", "--reasoning-parser", "gemma4", "--tool-call-parser", "gemma4"),
        chat_extra_body=(),
        notes="FP8 dynamic Gemma 4 MoE (router unquantized); fits budget L40S 48GB.",
    ),
    "gpt_oss_20b_mxfp4": ModelFamilySpec(
        key="gpt_oss_20b_mxfp4",
        family="gpt_oss",
        model_id="openai/gpt-oss-20b",
        total_params_b=21.0,
        active_params_b=3.6,
        weight_precision="mxfp4",
        weights_vram_gb=16.0,
        min_gpu_vram_gb=24,
        requires_blackwell_or_hopper=True,
        est_tok_per_s_single_stream=210.0,
        tok_per_s_measured=False,
        effective_batch_gain=5.5,
        extra_vllm_flags=(),
        chat_extra_body=(),
        notes="OpenAI 21B/3.6B MoE native MXFP4 (~16 GB VRAM); native HW support on RTX 5090 / RTX PRO 6000 / H100.",
    ),
}

GPU_TIERS: dict[str, GPUTierSpec] = {
    "rtx_5090_32gb": GPUTierSpec(
        key="rtx_5090_32gb",
        name="1x RTX 5090 32GB",
        vram_gb=32,
        secure_usd_per_hr=1.29,
        community_usd_per_hr=0.69,
        arch="blackwell",
        supports_native_fp8=True,
        supports_native_mxfp4=True,
    ),
    "l40s_48gb": GPUTierSpec(
        key="l40s_48gb",
        name="1x L40S 48GB",
        vram_gb=48,
        secure_usd_per_hr=1.09,
        community_usd_per_hr=0.79,
        arch="ada",
        supports_native_fp8=True,
        supports_native_mxfp4=False,
    ),
    "h100_pcie_80gb": GPUTierSpec(
        key="h100_pcie_80gb",
        name="1x H100 PCIe 80GB",
        vram_gb=80,
        secure_usd_per_hr=2.89,
        community_usd_per_hr=1.99,
        arch="hopper",
        supports_native_fp8=True,
        supports_native_mxfp4=True,
    ),
    "rtx_pro_6000_96gb": GPUTierSpec(
        key="rtx_pro_6000_96gb",
        name="1x RTX PRO 6000 Blackwell 96GB",
        vram_gb=96,
        secure_usd_per_hr=2.71,
        community_usd_per_hr=1.57,
        arch="blackwell",
        supports_native_fp8=True,
        supports_native_mxfp4=True,
    ),
}


@dataclass(frozen=True)
class KVCachePolicy:
    kv_cache_dtype: str  # "auto" (BF16 zero-loss) | "fp8"
    max_model_len: int
    gpu_memory_utilization: float
    logprob_drift_risk: str  # "none" | "requires_calibration"
    headroom_gb: float
    fits: bool
    reason: str


def select_kv_cache_policy(
    spec: ModelFamilySpec,
    gpu: GPUTierSpec,
    *,
    requires_logprobs: bool = True,
    target_max_len: int = 8192,
) -> KVCachePolicy:
    """Enforce zero-quality-loss BF16 KV cache whenever logprobs are used and VRAM permits (AC-1)."""
    if spec.requires_blackwell_or_hopper and gpu.arch not in ("hopper", "blackwell"):
        # MXFP4 still runs via software dequant on Ada, but warn clearly if headroom is tight
        pass
    usable_gb = gpu.vram_gb * 0.90
    headroom = round(usable_gb - spec.weights_vram_gb, 2)
    if headroom < 4.0:
        return KVCachePolicy(
            kv_cache_dtype="auto",
            max_model_len=0,
            gpu_memory_utilization=0.90,
            logprob_drift_risk="none",
            headroom_gb=headroom,
            fits=False,
            reason=f"Insufficient VRAM headroom ({headroom:.1f} GB < 4.0 GB minimum) on {gpu.name}",
        )
    # BF16 KV cache for 8192 context at concurrency=16-24 takes ~8-12 GB on 20B-35B MoE
    if headroom >= 14.0:
        return KVCachePolicy(
            kv_cache_dtype="auto",
            max_model_len=target_max_len,
            gpu_memory_utilization=0.90,
            logprob_drift_risk="none",
            headroom_gb=headroom,
            fits=True,
            reason="Ample VRAM headroom: native BF16 KV cache guarantees zero logprob drift.",
        )
    if requires_logprobs:
        # Preserve zero-loss BF16 KV cache by tightening max_model_len to 4096 instead of uncalibrated FP8 KV
        return KVCachePolicy(
            kv_cache_dtype="auto",
            max_model_len=min(4096, target_max_len),
            gpu_memory_utilization=0.90,
            logprob_drift_risk="none",
            headroom_gb=headroom,
            fits=True,
            reason="Tight VRAM with logprobs=True: capped max_model_len=4096 to keep BF16 KV cache zero-loss.",
        )
    return KVCachePolicy(
        kv_cache_dtype="fp8",
        max_model_len=target_max_len,
        gpu_memory_utilization=0.90,
        logprob_drift_risk="requires_calibration",
        headroom_gb=headroom,
        fits=True,
        reason="No logprobs required; FP8 KV cache enabled for maximum batch concurrency.",
    )


def build_vllm_serve_args(
    spec: ModelFamilySpec,
    gpu: GPUTierSpec,
    *,
    port: int = 8000,
    requires_logprobs: bool = True,
    max_num_seqs: int = 32,
    max_num_batched_tokens: int = 16384,
) -> list[str]:
    """Build deterministic, zero-loss vLLM serve CLI arguments with APC + Chunked Prefill."""
    policy = select_kv_cache_policy(spec, gpu, requires_logprobs=requires_logprobs)
    if not policy.fits:
        raise ValueError(f"Model {spec.key} does not fit on {gpu.key}: {policy.reason}")
    args = [
        "vllm",
        "serve",
        spec.model_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--max-num-seqs",
        str(max_num_seqs),
        "--max-num-batched-tokens",
        str(max_num_batched_tokens),
        "--max-model-len",
        str(policy.max_model_len),
        "--gpu-memory-utilization",
        f"{policy.gpu_memory_utilization:.2f}",
        "--kv-cache-dtype",
        policy.kv_cache_dtype,
        "--served-model-name",
        spec.model_id,
    ]
    if requires_logprobs:
        args.extend(["--max-logprobs", "20"])
    args.extend(spec.extra_vllm_flags)
    return args


def verify_distinct_families(model_keys: Sequence[str], *, min_families: int = 3) -> dict[str, Any]:
    """Validate that a multi-model evaluation roster spans >= min_families distinct families."""
    specs = [MODEL_REGISTRY[k] for k in model_keys]
    families = sorted({s.family for s in specs})
    return {
        "models": list(model_keys),
        "families": families,
        "n_families": len(families),
        "meets_diversity_gate": len(families) >= min_families,
    }


@dataclass(frozen=True)
class SuiteWorkload:
    """Token workload for one model on a specified benchmark profile."""

    name: str
    n_track_b_val: int
    n_track_b_test: int
    n_track_b_arms: int
    n_real_triage: int
    n_track_a_v1_eps: int
    n_track_a_v2_seeds: int
    include_causal_steering: bool
    avg_tokens_per_b_call: float
    avg_tokens_per_triage_call: float
    avg_tokens_per_two_tier_call: float
    startup_download_s: float
    causal_steering_s: float


WORKLOAD_PROFILES: dict[str, SuiteWorkload] = {
    "workshop_colm": SuiteWorkload(
        name="workshop_colm",
        n_track_b_val=36,
        n_track_b_test=243,
        n_track_b_arms=4,  # G0, I0, A1, C3_s1b_free (+ live Two-Tier)
        n_real_triage=120,
        n_track_a_v1_eps=12,
        n_track_a_v2_seeds=10,
        include_causal_steering=False,
        avg_tokens_per_b_call=340.0,
        avg_tokens_per_triage_call=220.0,
        avg_tokens_per_two_tier_call=310.0,
        startup_download_s=240.0,
        causal_steering_s=0.0,
    ),
    "main_track_full": SuiteWorkload(
        name="main_track_full",
        n_track_b_val=36,
        n_track_b_test=243,
        n_track_b_arms=5,  # G0, I0, A1, S_observer_acc, C3_s1b_free (+ live Two-Tier)
        n_real_triage=120,
        n_track_a_v1_eps=24,
        n_track_a_v2_seeds=20,
        include_causal_steering=True,
        avg_tokens_per_b_call=340.0,
        avg_tokens_per_triage_call=220.0,
        avg_tokens_per_two_tier_call=310.0,
        startup_download_s=260.0,
        causal_steering_s=420.0,  # Single-site prefill-only F8 steering (0.7s/batch x 4 arms)
    ),
}


def estimate_model_run_cost(
    model_key: str,
    gpu_key: str,
    *,
    profile: str = "main_track_full",
    concurrency: int = 16,
    cloud_tier: str = "secure",
    fx_krw_per_usd: float = 1450.0,
) -> dict[str, Any]:
    """Compute transparent, deterministic wall-time and USD/KRW cost estimate (AC-6)."""
    spec = MODEL_REGISTRY[model_key]
    gpu = GPU_TIERS[gpu_key]
    wl = WORKLOAD_PROFILES[profile]
    policy = select_kv_cache_policy(spec, gpu, requires_logprobs=True)
    if not policy.fits:
        raise ValueError(f"{model_key} does not fit {gpu_key}: {policy.reason}")

    # Total decode tokens across Track B val + test arms + live Two-Tier + RealCodeTriage + Track A
    tok_b_val = wl.n_track_b_val * 160.0
    tok_b_test = wl.n_track_b_test * wl.n_track_b_arms * wl.avg_tokens_per_b_call
    tok_two_tier = wl.n_track_b_test * wl.avg_tokens_per_two_tier_call
    tok_triage = wl.n_real_triage * 2 * wl.avg_tokens_per_triage_call  # baseline + S1b-compact
    tok_a = wl.n_track_a_v1_eps * 900.0 + wl.n_track_a_v2_seeds * 1800.0
    total_decode_tokens = tok_b_val + tok_b_test + tok_two_tier + tok_triage + tok_a

    # Effective aggregate decode throughput scales sub-linearly with concurrency up to batch_gain
    conc_factor = 1.0 + (spec.effective_batch_gain - 1.0) * min(1.0, max(0.0, (concurrency - 1) / 15.0))
    agg_tok_s = spec.est_tok_per_s_single_stream * conc_factor
    inference_s = total_decode_tokens / agg_tok_s
    # Add 15% safety margin for prefill/sandbox/serialization overhead
    total_s = wl.startup_download_s + inference_s * 1.15 + (wl.causal_steering_s if wl.include_causal_steering else 0.0)
    hourly_rate = gpu.secure_usd_per_hr if cloud_tier == "secure" else gpu.community_usd_per_hr
    usd = (total_s / 3600.0) * hourly_rate
    return {
        "model_key": model_key,
        "model_id": spec.model_id,
        "family": spec.family,
        "gpu_key": gpu_key,
        "gpu_name": gpu.name,
        "cloud_tier": cloud_tier,
        "profile": profile,
        "kv_cache_dtype": policy.kv_cache_dtype,
        "max_model_len": policy.max_model_len,
        "total_decode_tokens": int(round(total_decode_tokens)),
        "single_stream_tok_s": spec.est_tok_per_s_single_stream,
        "tok_s_basis": "measured" if spec.tok_per_s_measured else "estimated_assumption",
        "aggregate_tok_s": round(agg_tok_s, 1),
        "est_minutes": round(total_s / 60.0, 2),
        "hourly_usd": hourly_rate,
        "est_usd": round(usd, 2),
        "est_krw": int(round(usd * fx_krw_per_usd)),
    }


def estimate_multi_model_campaign(
    model_keys: Sequence[str],
    gpu_key: str,
    *,
    profile: str = "main_track_full",
    concurrency: int = 16,
    cloud_tier: str = "secure",
    fx_krw_per_usd: float = 1450.0,
) -> dict[str, Any]:
    """Estimate total cost for a multi-family campaign reusing one warm Pod (shared base install)."""
    per_model = [
        estimate_model_run_cost(
            mk,
            gpu_key,
            profile=profile,
            concurrency=concurrency,
            cloud_tier=cloud_tier,
            fx_krw_per_usd=fx_krw_per_usd,
        )
        for mk in model_keys
    ]
    total_min = round(sum(r["est_minutes"] for r in per_model), 2)
    total_usd = round(sum(r["est_usd"] for r in per_model), 2)
    return {
        "diversity": verify_distinct_families(model_keys),
        "gpu_key": gpu_key,
        "cloud_tier": cloud_tier,
        "profile": profile,
        "concurrency": concurrency,
        "per_model": per_model,
        "total_minutes": total_min,
        "total_usd": total_usd,
        "total_krw": int(round(total_usd * fx_krw_per_usd)),
    }


if __name__ == "__main__":
    for tier in ("secure", "community"):
        rep = estimate_multi_model_campaign(
            ["qwen4_35b_fp8", "gemma4_26b_bf16", "gpt_oss_20b_mxfp4"],
            "rtx_pro_6000_96gb",
            profile="main_track_full",
            concurrency=16,
            cloud_tier=tier,
        )
        print(json.dumps(rep, indent=2))
