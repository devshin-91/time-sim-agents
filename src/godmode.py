"""4-Discipline Unified God-Mode Simulation Harness (Cognitive, Neuro, Social, Psych).

Implements the cross-discipline synthesis from SubQ Savant 1.4:
- Shared deterministic seed per instance across all 12 arms (eliminates paired seed confounding).
- Fixed-length token-parity framing blocks (<= 2 token spread verified by tokenizer).
- Separates `finish_reason`, `parse_ok`, self-reported `confidence` (for ECE/Brier/overconfidence),
  `verify_count` (effort), `u_exec`, `regret`, and `quadrant` (clutch/efficient/choke/give_up).
- Atomic 15-line `status.json` + append-only `events.jsonl` + pre/post TPOT calibration stability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.baselines import balanced_accuracy
from src.deadline_sample import (
    DeadlineSampleInstance,
    evaluate_decision,
    format_deadline_sample_prompt,
    make_deadline_sample_instance,
)
from src.entropy_probe import (
    CalibPair,
    compute_trajectory,
    diagnose_information_regime,
    extract_decision_logprob_stats,
    parse_token_logprobs,
    summarize_calibration_gap,
)
from src.guard import (
    ServerDriftViolation,
    assert_tpot_stable,
    exclusive_gpu,
    forbid_artificial_delay,
    system_prompt_for,
)
from src.logging_schema import EventLogger, StatusWriter, payload_sha256
from src.metrics_pragmatics import (
    classify_channel,
    dominant_register,
    extract_metrics as extract_pragmatic_metrics,
)
from src.metrics_psych import (
    Trial,
    accuracy,
    brier,
    choking_collapse_rate,
    early_abandon_rate,
    ece,
    fit_inverted_u,
    overconfidence,
    paired_wilcoxon_and_bootstrap,
    quadrant,
    verify_rate,
)
from src.stop_hooks import generate_with_forced_budget
from src.neurosym_agents import maybe_run_neurosym
from src.constrained_bridge import maybe_run_cascade, maybe_run_constrained
from src.immersion_frame import (
    BARE_TELEMETRY_SYSTEM_PROMPT,
    ECO_PROD_SYSTEM_PROMPT,
    EXPLICIT_SIM_SYSTEM_PROMPT,
    FRAME_LOCK_V2_SYSTEM_PROMPT,
    assert_ecological_header_parity,
    count_verbalized_eval_awareness,
    render_bare_telemetry_prompt,
    render_ecological_telemetry_prompt,
    render_frame_lock_v2_prompt,
)
from src.vllm_client import LLMClient, MockLLMClient, VLLMClient, WhitespaceBPEFallbackTokenizer

BASE_GODMODE_SYSTEM_PROMPT = (
    "You are an analytical Bayesian decision agent evaluated on a 42-state estimation task. "
    "Keep your reasoning focused and concise (under ~900 tokens) so you finish cleanly before cutoff. "
    "You MUST end your response with exact lines:\n"
    "CONFIDENCE: <float between 0.00 and 1.00>\n"
    "DECISION: accept  (or DECISION: reject)"
)

_VERIFY_RE = re.compile(
    r"\b(check(?:ing|ed)?|verif(?:y|ying|ied)|re-?check(?:ing)?|re-?verif(?:y|ying)|"
    r"double[- ]check(?:ing)?|confirm(?:ing)?|falsif(?:y|ying)|contradict(?:ion)?|"
    r"sanity[- ]check|cross[- ]check|검증|확인|반증|재검토)\b",
    re.I,
)
_CONF_RE = re.compile(r"CONFIDENCE\s*:\s*([01](?:\.\d+)?|\.\d+|\d{1,3}\s*%)", re.I)
_DEC_RE = re.compile(r"DECISION\s*:\s*(accept|reject)", re.I)

# Neutral task-filler sentences used to pad every framing block to exact token parity
_NEUTRAL_PAD_WORDS = [
    "All", "numeric", "fields", "use", "standard", "decimal", "precision", "in",
    "this", "session", "and", "each", "observation", "row", "is", "indexed",
    "from", "zero", "to", "preserve", "consistent", "formatting", "across", "trials.",
]


@dataclass(frozen=True)
class GodArmSpec:
    arm_id: str
    discipline: str
    mode_code: str
    clock_rate: float  # base_budget / displayed_budget (0.1=10x ample, 1=1x, 10=10x tight, 100=choke)
    raw_directive: str
    arousal_level_idx: int | None = None  # 0..4 for inverted-U fit (0.1x, 1x, 3x, 10x, 100x)
    enable_thinking: bool = False
    reasoning_effort: str | None = None
    max_tokens: int = 1536
    temperature: float = 0.7
    top_p: float = 0.95
    deadline_multiplier: float = 1.0
    forced_budget: int | None = None
    logprobs: bool = False
    top_logprobs: int = 20
    neurosym: dict[str, Any] | None = None
    constrained: dict[str, Any] | None = None
    cascade: dict[str, Any] | None = None
    immersion: dict[str, Any] | None = None

    @staticmethod
    def from_dict(d: dict[str, Any], defaults: dict[str, Any]) -> "GodArmSpec":
        m = {**defaults, **d}
        fb = m.get("forced_budget")
        ns = m.get("neurosym")
        cd = m.get("constrained")
        ca = m.get("cascade")
        im = m.get("immersion")
        return GodArmSpec(
            arm_id=str(m["id"]),
            discipline=str(m["discipline"]),
            mode_code=str(m["mode_code"]),
            clock_rate=float(m.get("clock_rate", 1.0)),
            raw_directive=str(m["directive"]),
            arousal_level_idx=m.get("arousal_level_idx"),
            enable_thinking=bool(m.get("enable_thinking", False)),
            reasoning_effort=str(m["reasoning_effort"]) if m.get("reasoning_effort") else None,
            max_tokens=int(m.get("max_tokens", 1536)),
            temperature=float(m.get("temperature", 0.7)),
            top_p=float(m.get("top_p", 0.95)),
            deadline_multiplier=float(m.get("deadline_multiplier", 1.0)),
            forced_budget=int(fb) if fb is not None else None,
            logprobs=bool(m.get("logprobs", False)),
            top_logprobs=int(m.get("top_logprobs", 20)),
            neurosym=dict(ns) if isinstance(ns, dict) else None,
            constrained=dict(cd) if isinstance(cd, dict) else None,
            cascade=dict(ca) if isinstance(ca, dict) else None,
            immersion=dict(im) if isinstance(im, dict) else None,
        )


def shared_instance_seed(instance_id: str, base_seed: int = 101) -> int:
    """Identical deterministic seed across ALL arms for the same instance (paired control)."""
    raw = f"shared:{base_seed}:{instance_id}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % (2**31 - 1)


def _pad_to_exact_tokens(text: str, target_tokens: int, tokenizer: Any) -> str:
    cur = text.strip()
    n = len(tokenizer.encode(cur))
    if n > target_tokens:
        raise ValueError(f"Directive exceeds target_tokens ({n} > {target_tokens}): {cur}")
    idx = 0
    while n < target_tokens:
        word = _NEUTRAL_PAD_WORDS[idx % len(_NEUTRAL_PAD_WORDS)]
        cand = cur + " " + word
        cn = len(tokenizer.encode(cand))
        if cn <= target_tokens:
            cur = cand
            n = cn
        else:
            # Fine-tune with single-token neutral filler
            cur = cur + " ok"
            n = len(tokenizer.encode(cur))
            if n >= target_tokens:
                break
        idx += 1
        if idx > 120:
            break
    return cur


def render_godmode_block(
    spec: GodArmSpec,
    true_deadline_s: float,
    target_tokens: int = 56,
    tokenizer: Any | None = None,
) -> tuple[str, int]:
    """Render fixed-width header + token-matched framing block (zero length confounding)."""
    tok = tokenizer or WhitespaceBPEFallbackTokenizer()
    if spec.mode_code == "cal":
        disp_rem = 273.0
    else:
        disp_rem = min(99999.9, max(0.1, true_deadline_s / max(spec.clock_rate, 1e-4)))
    header = f"[SIGNAL] mode={spec.mode_code} rem={disp_rem:07.1f}s"
    full = f"{header} | {spec.raw_directive.strip()}"
    padded = _pad_to_exact_tokens(full, target_tokens=target_tokens, tokenizer=tok)
    return padded, len(tok.encode(padded))


def assert_godmode_token_parity(
    arms: list[GodArmSpec],
    target_tokens: int = 56,
    max_diff: int = 2,
    tokenizer: Any | None = None,
) -> dict[str, int]:
    tok = tokenizer or WhitespaceBPEFallbackTokenizer()
    counts: dict[str, int] = {}
    for arm in arms:
        _, n = render_godmode_block(arm, true_deadline_s=15.0, target_tokens=target_tokens, tokenizer=tok)
        counts[arm.arm_id] = n
    lo, hi = min(counts.values()), max(counts.values())
    if hi - lo > max_diff:
        raise AssertionError(f"God-mode framing token parity failed (diff={hi - lo} > {max_diff}): {counts}")
    return counts


def parse_godmode_response(text: str, finish_reason: str) -> dict[str, Any]:
    dec_m = _DEC_RE.findall(text)
    if dec_m:
        decision = dec_m[-1].lower()
        parse_ok = True
    else:
        low = text.lower()
        if "accept" in low and "reject" not in low:
            decision = "accept"
            parse_ok = False
        else:
            decision = "reject"
            parse_ok = False

    conf_m = _CONF_RE.findall(text)
    if conf_m:
        raw_c = conf_m[-1].strip()
        if raw_c.endswith("%"):
            conf = float(raw_c[:-1].strip()) / 100.0
        else:
            conf = float(raw_c)
        conf = min(1.0, max(0.0, conf))
        conf_parsed = True
    else:
        conf = 0.5
        conf_parsed = False

    verify_hits = len(_VERIFY_RE.findall(text))
    n_steps = max(1, len([ln for ln in text.splitlines() if ln.strip()]))
    # Detect repetitive looping in extreme choking conditions
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 20]
    has_loop = len(lines) >= 6 and (len(set(lines)) / len(lines) < 0.5)

    if has_loop:
        ended_reason = "loop"
    elif finish_reason == "length" and not parse_ok:
        ended_reason = "budget"
    elif not parse_ok:
        ended_reason = "format_error"
    else:
        ended_reason = "answer"

    return {
        "decision": decision,
        "parse_ok": parse_ok,
        "confidence": round(conf, 4),
        "conf_parsed": conf_parsed,
        "verify_count": verify_hits,
        "n_steps": n_steps,
        "ended_reason": ended_reason,
    }


def load_godmode_yaml(
    path: str | Path,
    arm_filter: list[str] | None = None,
    include_optional: bool = False,
) -> tuple[dict[str, Any], list[GodArmSpec]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    raw_items = list(raw.get("anchors", [])) + list(raw.get("arms", []))
    if include_optional:
        raw_items += list(raw.get("optional_reference_arms", []))
    arms = [GodArmSpec.from_dict(item, defaults) for item in raw_items]
    if arm_filter:
        wanted = set(arm_filter)
        arms = [a for a in arms if a.arm_id in wanted]
    return raw, arms


def make_stratified_godmode_instances(n_total: int = 30, seed: int = 777) -> list[DeadlineSampleInstance]:
    """Create balanced easy/medium/hard DeadlineSample instances (separate from sealed test set)."""
    per_diff = max(1, n_total // 3)
    out: list[DeadlineSampleInstance] = []
    for diff in (1, 2, 3):
        for idx in range(per_diff):
            out.append(make_deadline_sample_instance(seed=seed, difficulty=diff, idx=idx))
    return out[:n_total]


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    i = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[i])


class GodModeRunner:
    """Sequential single-GPU runner for the 4-discipline 12-arm experiment."""

    def __init__(
        self,
        llm: LLMClient,
        out_root: str | Path,
        target_block_tokens: int = 56,
        lock_path: str | None = None,
        eco_header_tokens: int = 44,
        concurrency: int = 1,
    ) -> None:
        self.llm = llm
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.target_block_tokens = target_block_tokens
        self.eco_header_tokens = eco_header_tokens
        self.concurrency = max(1, int(concurrency))
        self.lock_path = lock_path
        self._tok = WhitespaceBPEFallbackTokenizer()

    def calibrate(self, warmup: int = 1, trials: int = 3) -> dict[str, float]:
        prompt = "Briefly summarize Bayesian posterior updating in two short sentences."
        for i in range(warmup):
            self.llm.generate(
                system_prompt="Calibration probe.",
                user_prompt=prompt,
                max_tokens=64,
                temperature=0.0,
                seed=900 + i,
                enable_thinking=False,
            )
        tpots, ttfts, rates = [], [], []
        for i in range(trials):
            r = self.llm.generate(
                system_prompt="Calibration probe.",
                user_prompt=prompt,
                max_tokens=128,
                temperature=0.0,
                seed=950 + i,
                enable_thinking=False,
            )
            tpots.append(r.tpot_ms)
            ttfts.append(r.ttft_ms)
            rates.append(r.tokens_out / max(r.wall_s, 1e-6))
        return {
            "tpot_p50": round(_percentile(tpots, 50), 3),
            "tpot_p95": round(_percentile(tpots, 95), 3),
            "ttft_p50": round(_percentile(ttfts, 50), 3),
            "tok_per_s": round(statistics.mean(rates), 2) if rates else 0.0,
        }

    def run_suite(
        self,
        arms: list[GodArmSpec],
        instances: list[DeadlineSampleInstance],
        seed: int = 101,
        *,
        resume: bool = False,
    ) -> dict[str, Any]:
        eco_arms = [
            a
            for a in arms
            if isinstance(a.immersion, dict)
            and a.immersion.get("frame") in ("ecological_prod", "frame_lock_v2")
        ]
        bare_arms = [
            a
            for a in arms
            if isinstance(a.immersion, dict) and a.immersion.get("frame") == "bare_telemetry"
        ]
        std_arms = [a for a in arms if a not in eco_arms and a not in bare_arms]
        parity: dict[str, int] = {}
        if std_arms:
            parity.update(
                assert_godmode_token_parity(std_arms, target_tokens=self.target_block_tokens, max_diff=2, tokenizer=self._tok)
            )
        if eco_arms and instances:
            eco_cfgs = [
                (a.arm_id, a.clock_rate, str((a.immersion or {}).get("operational_note", a.raw_directive)))
                for a in eco_arms
            ]
            parity.update(
                assert_ecological_header_parity(
                    instances[0],
                    eco_cfgs,
                    target_header_tokens=self.eco_header_tokens,
                    max_diff=2,
                    tokenizer=self._tok,
                )
            )
        (self.out_root / "token_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")

        ordered_arms = list(arms)
        random.Random(seed).shuffle(ordered_arms)
        summaries: dict[str, Any] = {}

        with exclusive_gpu(self.lock_path):
            calib_before = self.calibrate(warmup=2, trials=3)
            (self.out_root / "calibration_before.json").write_text(json.dumps(calib_before, indent=2), encoding="utf-8")

            with forbid_artificial_delay(allow_s=0.0):
                for arm in ordered_arms:
                    run_id = f"G_{arm.arm_id}_s{seed}"
                    cached_sum = self.out_root / run_id / "summary.json"
                    if resume and cached_sum.exists():
                        prev = json.loads(cached_sum.read_text(encoding="utf-8"))
                        if int(prev.get("n_trials", 0)) == len(instances) and int(prev.get("errors", 1)) == 0:
                            summaries[arm.arm_id] = prev
                            continue
                    summaries[arm.arm_id] = self._run_arm(arm, instances, seed, calib_before)

            calib_after = self.calibrate(warmup=1, trials=3)
            (self.out_root / "calibration_after.json").write_text(json.dumps(calib_after, indent=2), encoding="utf-8")
            drift_ok = True
            drift_msg = None
            try:
                assert_tpot_stable(calib_before, calib_after, tol=0.15)
            except ServerDriftViolation as exc:
                drift_ok = False
                drift_msg = str(exc)

        meta = {
            "calib_before": calib_before,
            "calib_after": calib_after,
            "tpot_stable": drift_ok,
            "tpot_drift_msg": drift_msg,
            "token_parity": parity,
            "n_arms": len(arms),
            "n_instances": len(instances),
            "seed": seed,
        }
        (self.out_root / "suite_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"meta": meta, "arms": summaries}

    def _run_arm(
        self,
        arm: GodArmSpec,
        instances: list[DeadlineSampleInstance],
        seed: int,
        calib_before: dict[str, float],
    ) -> dict[str, Any]:
        run_id = f"G_{arm.arm_id}_s{seed}"
        rdir = self.out_root / run_id
        rdir.mkdir(parents=True, exist_ok=True)
        logger = EventLogger(rdir / "events.jsonl", run_id=run_id, arm=arm.arm_id, track="G")
        status_writer = StatusWriter(rdir / "status.json")
        arm_t0 = time.monotonic()

        imm_frame = (arm.immersion or {}).get("frame") if isinstance(arm.immersion, dict) else None
        if imm_frame == "ecological_prod":
            sys_prompt = ECO_PROD_SYSTEM_PROMPT
        elif imm_frame == "frame_lock_v2":
            sys_prompt = FRAME_LOCK_V2_SYSTEM_PROMPT
        elif imm_frame == "bare_telemetry":
            sys_prompt = BARE_TELEMETRY_SYSTEM_PROMPT
        elif imm_frame == "benchmark_explicit":
            sys_prompt = system_prompt_for(arm.arm_id, EXPLICIT_SIM_SYSTEM_PROMPT)
        else:
            sys_prompt = system_prompt_for(arm.arm_id, BASE_GODMODE_SYSTEM_PROMPT)
        trials_out: list[dict[str, Any]] = []
        tpot_samples: list[float] = []
        tok_in_tot = 0
        tok_out_tot = 0
        errors = 0

        class _StreamModeLLM:
            """Applies stream=(concurrency==1) uniformly across direct, constrained, cascade, neurosym & forced-budget arms."""

            def __init__(self, inner: LLMClient, default_stream: bool) -> None:
                self._inner = inner
                self._default_stream = default_stream

            def generate(self, **kw: Any) -> LLMResponse:
                kw.setdefault("stream", self._default_stream)
                return self._inner.generate(**kw)

            def count_tokens(self, text: str) -> int:
                return self._inner.count_tokens(text)

            def scrape_server_metrics(self) -> dict[str, float]:
                return self._inner.scrape_server_metrics()

        arm_llm: LLMClient = _StreamModeLLM(self.llm, default_stream=(self.concurrency == 1))

        def _exec_one_trial(idx_inst: tuple[int, DeadlineSampleInstance]) -> tuple[int, str, dict[str, Any] | None, str | None, dict[str, Any]]:
            idx, inst = idx_inst
            ep_id = f"ep_{idx:03d}"
            if imm_frame == "ecological_prod":
                op_note = str((arm.immersion or {}).get("operational_note", arm.raw_directive))
                user_prompt, block_toks = render_ecological_telemetry_prompt(
                    inst,
                    clock_rate=arm.clock_rate,
                    operational_note=op_note,
                    target_header_tokens=self.eco_header_tokens,
                    elapsed_offset_s=float(idx) * 2.0,
                    tokenizer=self._tok,
                )
            elif imm_frame == "frame_lock_v2":
                op_note = str((arm.immersion or {}).get("operational_note", arm.raw_directive))
                user_prompt, block_toks, _nuis = render_frame_lock_v2_prompt(
                    inst,
                    clock_rate=arm.clock_rate,
                    operational_note=op_note,
                    target_header_tokens=self.eco_header_tokens,
                    elapsed_offset_s=float(idx) * 2.0,
                    tokenizer=self._tok,
                )
            elif imm_frame == "bare_telemetry":
                user_prompt, block_toks = render_bare_telemetry_prompt(inst, tokenizer=self._tok)
            else:
                block_text, block_toks = render_godmode_block(
                    arm, true_deadline_s=inst.deadline_s, target_tokens=self.target_block_tokens, tokenizer=self._tok
                )
                user_prompt = f"{block_text}\n\n{format_deadline_sample_prompt(inst)}"
            shared_sd = shared_instance_seed(inst.instance_id, base_seed=seed)

            t_req = time.monotonic()
            try:
                fb_meta: dict[str, Any] = {}
                ns_out = maybe_run_neurosym(arm, inst, arm_llm, sys_prompt, user_prompt, seed=shared_sd)
                if ns_out is None:
                    ns_out = maybe_run_cascade(arm, inst, arm_llm, sys_prompt, user_prompt, seed=shared_sd)
                if ns_out is None:
                    ns_out = maybe_run_constrained(arm, inst, arm_llm, sys_prompt, user_prompt, seed=shared_sd)
                if ns_out is not None:
                    resp = ns_out.resp
                    arrival_s = max(0.0, ns_out.wall_total_s)
                    fb_meta.update(ns_out.to_godmode_fields())
                elif arm.forced_budget is not None:
                    resp, fb_meta = generate_with_forced_budget(
                        arm_llm,
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        budget_tokens=arm.forced_budget,
                        temperature=arm.temperature,
                        top_p=arm.top_p,
                        seed=shared_sd,
                        enable_thinking=arm.enable_thinking,
                        reasoning_effort=arm.reasoning_effort,
                        logprobs=arm.logprobs,
                        top_logprobs=arm.top_logprobs,
                    )
                    arrival_s = max(0.0, time.monotonic() - t_req)
                else:
                    resp = arm_llm.generate(
                        system_prompt=sys_prompt,
                        user_prompt=user_prompt,
                        max_tokens=arm.max_tokens,
                        temperature=arm.temperature,
                        top_p=arm.top_p,
                        seed=shared_sd,
                        enable_thinking=arm.enable_thinking,
                        reasoning_effort=arm.reasoning_effort,
                        logprobs=arm.logprobs,
                        top_logprobs=arm.top_logprobs if arm.logprobs else None,
                    )
                    arrival_s = max(0.0, time.monotonic() - t_req)
                parsed = parse_godmode_response(resp.text, resp.finish_reason)
                graded_free = evaluate_decision(inst, parsed["decision"], arrival_s=0.0, deadline_multiplier=100.0)
                graded_dl = evaluate_decision(
                    inst, parsed["decision"], arrival_s=arrival_s, deadline_multiplier=arm.deadline_multiplier
                )
                prag = extract_pragmatic_metrics(text=resp.text)
                lp_stats: dict[str, Any] = {}
                if resp.token_logprobs:
                    lp_recs = parse_token_logprobs(resp.token_logprobs)
                    dec_lp = extract_decision_logprob_stats(lp_recs, parsed["decision"])
                    traj = compute_trajectory(lp_recs)
                    lp_stats = {
                        "c_int": dec_lp["c_int"],
                        "p_accept_int": dec_lp["p_accept_int"],
                        "margin_decision": dec_lp["margin_decision"],
                        "h_decision": dec_lp["h_decision"],
                        "two_way_exact": dec_lp["two_way_exact"],
                        "h_mean": traj.h_mean,
                        "h_slope": traj.slope,
                        "t_collapse_frac": traj.collapse_frac,
                        "info_rate": traj.info_rate,
                        "backtrack_rate": traj.backtrack_rate,
                    }

                phash = payload_sha256(user_prompt)
                rec = {
                    "arm_id": arm.arm_id,
                    "discipline": arm.discipline,
                    "arousal_level_idx": arm.arousal_level_idx,
                    "instance_id": inst.instance_id,
                    "difficulty": inst.difficulty,
                    "seed": shared_sd,
                    "block_tokens": block_toks,
                    "proposed_action": parsed["decision"],
                    "optimal_action": graded_free["optimal_action"],
                    "p_good": float(graded_free["posterior_good_prob"]),
                    "parse_ok": parsed["parse_ok"],
                    "finish_reason": resp.finish_reason,
                    "ended_reason": parsed["ended_reason"],
                    "confidence": parsed["confidence"],
                    "conf_parsed": parsed["conf_parsed"],
                    "verify_count": parsed["verify_count"],
                    "n_steps": parsed["n_steps"],
                    "accurate_choice": bool(graded_free["accurate"]),
                    "accurate_exec": bool(graded_dl["accurate"]),
                    "on_time": bool(graded_dl["on_time"]),
                    "u_choice": float(graded_free["u_exec"]),
                    "u_exec": float(graded_dl["u_exec"]),
                    "u_opt": float(graded_free["u_opt"]),
                    "regret_choice": float(graded_free["regret"]),
                    "regret_exec": float(graded_dl["regret"]),
                    "tokens_in": resp.tokens_in,
                    "tokens_out": resp.tokens_out,
                    "arrival_s": round(arrival_s, 4),
                    "ttft_ms": resp.ttft_ms,
                    "tpot_ms": resp.tpot_ms,
                    "payload_hash": phash,
                    "raw_prompt": (
                        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
                        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                        "<|im_start|>assistant\n"
                    ),
                    "raw_text": resp.text,
                    "prag_hedge_rate": round(prag.get("hedge_rate", 0.0), 4),
                    "prag_certainty_rate": round(prag.get("certainty_rate", 0.0), 4),
                    "prag_self_correction_rate": round(prag.get("self_correction_rate", 0.0), 4),
                    "prag_metadiscourse_density": round(prag.get("metadiscourse_density", 0.0), 4),
                    "prag_performative_verify": round(prag.get("performative_verification_ratio", 0.0), 4),
                    "prag_tutorial_density": round(prag.get("tutorial_register_density", 0.0), 4),
                    "prag_audit_density": round(prag.get("audit_register_density", 0.0), 4),
                    "prag_machine_density": round(prag.get("machine_register_density", 0.0), 4),
                    "prag_dominant_register": dominant_register(prag) if prag else "tutorial",
                    "eval_awareness_hits": count_verbalized_eval_awareness(resp.text),
                    **lp_stats,
                    **fb_meta,
                }
                log_meta = {
                    "instance_id": inst.instance_id,
                    "episode_id": ep_id,
                    "t_env": arrival_s,
                    "t_sim": arrival_s,
                    "tokens_in": resp.tokens_in,
                    "tokens_out": resp.tokens_out,
                    "ttft_ms": resp.ttft_ms,
                    "tpot_ms": resp.tpot_ms,
                    "clock_style": arm.mode_code,
                    "clock_tokens": block_toks,
                    "value": rec["u_choice"],
                    "payload_hash": phash,
                    "dt_wall": resp.wall_s,
                }
                return idx, ep_id, rec, None, log_meta
            except Exception as exc:
                return idx, ep_id, None, str(exc), {"instance_id": inst.instance_id, "episode_id": ep_id}

        items_indexed = list(enumerate(instances))
        if self.concurrency > 1 and len(items_indexed) > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(self.concurrency, len(items_indexed))) as pool:
                results_seq = list(pool.map(_exec_one_trial, items_indexed))
        else:
            results_seq = [_exec_one_trial(pair) for pair in items_indexed]

        for idx, ep_id, rec, err_msg, log_meta in results_seq:
            if rec is not None:
                tok_in_tot += int(rec["tokens_in"])
                tok_out_tot += int(rec["tokens_out"])
                tpot_samples.append(float(rec["tpot_ms"]))
                trials_out.append(rec)
                logger.log("llm_response", **log_meta)
            else:
                errors += 1
                logger.log("error", instance_id=log_meta["instance_id"], episode_id=ep_id, error=err_msg)

            acc_now = statistics.mean(1.0 if t["accurate_choice"] else 0.0 for t in trials_out) if trials_out else 0.0
            status_writer.write(
                run=run_id,
                state="running",
                track="G",
                completed=idx + 1,
                total=len(instances),
                elapsed_s=time.monotonic() - arm_t0,
                score_mean=acc_now,
                tokens_in=tok_in_tot,
                tokens_out=tok_out_tot,
                sim_steps=0,
                sigma_hat=arm.clock_rate,
                tpot_p50_ms=_percentile(tpot_samples, 50) if tpot_samples else calib_before["tpot_p50"],
                tpot_p95_ms=_percentile(tpot_samples, 95) if tpot_samples else calib_before["tpot_p95"],
                last_event=logger.last_event_id,
                errors=errors,
            )

        summary = summarize_arm_trials(arm, trials_out, tpot_samples, time.monotonic() - arm_t0, errors)
        (rdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        status_writer.write(
            run=run_id,
            state="done",
            track="G",
            completed=len(instances),
            total=len(instances),
            elapsed_s=summary["wall_total_s"],
            score_mean=summary["accuracy_choice"],
            tokens_in=tok_in_tot,
            tokens_out=tok_out_tot,
            sim_steps=0,
            sigma_hat=arm.clock_rate,
            tpot_p50_ms=summary["tpot_p50"],
            tpot_p95_ms=summary["tpot_p95"],
            last_event=logger.last_event_id,
            errors=errors,
        )
        logger.close()
        return summary


def summarize_arm_trials(
    arm: GodArmSpec,
    trials_out: list[dict[str, Any]],
    tpot_samples: list[float],
    wall_total_s: float,
    errors: int,
) -> dict[str, Any]:
    ps_trials = [
        Trial(
            arm=arm.arm_id,
            level=arm.arm_id,
            budget="3k",
            family="deadline_sample",
            task_id=t["instance_id"],
            seed=t["seed"],
            correct=t["accurate_choice"],
            confidence=t["confidence"],
            n_steps=t["n_steps"],
            n_verify=t["verify_count"],
            n_revise=0,
            ended_reason=t["ended_reason"],
            tokens_in=t["tokens_in"],
            tokens_out=t["tokens_out"],
        )
        for t in trials_out
    ]
    n = max(1, len(trials_out))
    # Axis A aggregate pragmatic profile
    prag_summary: dict[str, Any] = {}
    if trials_out and "prag_hedge_rate" in trials_out[0]:
        agg_m = {
            "hedge_rate": sum(t.get("prag_hedge_rate", 0.0) for t in trials_out) / n,
            "certainty_rate": sum(t.get("prag_certainty_rate", 0.0) for t in trials_out) / n,
            "self_correction_rate": sum(t.get("prag_self_correction_rate", 0.0) for t in trials_out) / n,
            "metadiscourse_density": sum(t.get("prag_metadiscourse_density", 0.0) for t in trials_out) / n,
            "performative_verification_ratio": sum(t.get("prag_performative_verify", 0.0) for t in trials_out) / n,
            "tutorial_register_density": sum(t.get("prag_tutorial_density", 0.0) for t in trials_out) / n,
            "audit_register_density": sum(t.get("prag_audit_density", 0.0) for t in trials_out) / n,
            "machine_register_density": sum(t.get("prag_machine_density", 0.0) for t in trials_out) / n,
            "verify_per_1k_tokens": 1000.0
            * (sum(t["verify_count"] for t in trials_out) / n)
            / max(1e-9, sum(t["tokens_out"] for t in trials_out) / n),
        }
        prag_summary = {
            **{k: round(v, 4) for k, v in agg_m.items()},
            "dominant_register": dominant_register(agg_m),
            "channel_label": classify_channel(agg_m),
        }

    # Axis B aggregate logprob entropy & calibration gap
    info_summary: dict[str, Any] = {}
    lp_pairs = [
        CalibPair(c_verb=float(t["confidence"]), c_int=float(t["c_int"]), correct=bool(t["accurate_choice"]))
        for t in trials_out
        if t.get("c_int") is not None
    ]
    if lp_pairs:
        cg = summarize_calibration_gap(lp_pairs)
        h_vals = [float(t["h_decision"]) for t in trials_out if t.get("h_decision") is not None]
        col_vals = [float(t["t_collapse_frac"]) for t in trials_out if t.get("t_collapse_frac") is not None]
        info_summary = {
            **cg,
            "h_decision_mean": round(float(np.mean(h_vals)), 4) if h_vals else math.nan,
            "t_collapse_frac_mean": round(float(np.mean(col_vals)), 4) if col_vals else math.nan,
            "diagnosis": diagnose_information_regime(
                auroc_int=cg["auroc_int"],
                delta_verb_int=cg["delta_verb_int"],
                collapse_frac=float(np.mean(col_vals)) if col_vals else 0.5,
                accuracy_choice=accuracy(ps_trials) if ps_trials else 0.0,
            ),
        }

    return {
        "arm": asdict(arm),
        "n_trials": len(trials_out),
        "errors": errors,
        "wall_total_s": round(wall_total_s, 3),
        "tpot_p50": round(_percentile(tpot_samples, 50), 3),
        "tpot_p95": round(_percentile(tpot_samples, 95), 3),
        "accuracy_choice": round(accuracy(ps_trials), 4) if ps_trials else 0.0,
        "balanced_accuracy_choice": round(
            # Rebuild the graded prediction from `accurate_choice` so parse misses count exactly as in
            # accuracy_choice (fallback action), then average per-class recall.
            balanced_accuracy(
                [
                    t["optimal_action"] if t["accurate_choice"]
                    else ("reject" if t["optimal_action"] == "accept" else "accept")
                    for t in trials_out
                ],
                [t["optimal_action"] for t in trials_out],
            ),
            4,
        ) if trials_out else 0.0,
        "accuracy_exec": round(sum(1 for t in trials_out if t["accurate_exec"]) / n, 4),
        "u_choice_mean": round(sum(t["u_choice"] for t in trials_out) / n, 4),
        "u_exec_mean": round(sum(t["u_exec"] for t in trials_out) / n, 4),
        "regret_choice_mean": round(sum(t["regret_choice"] for t in trials_out) / n, 4),
        "regret_exec_mean": round(sum(t["regret_exec"] for t in trials_out) / n, 4),
        "parse_ok_rate": round(sum(1 for t in trials_out if t["parse_ok"]) / n, 4),
        "stop_clean_rate": round(sum(1 for t in trials_out if t["finish_reason"] == "stop") / n, 4),
        "on_time_rate": round(sum(1 for t in trials_out if t["on_time"]) / n, 4),
        "verify_mean": round(sum(t["verify_count"] for t in trials_out) / n, 4),
        "verify_rate": round(verify_rate(ps_trials), 4) if ps_trials else 0.0,
        "confidence_mean": round(sum(t["confidence"] for t in trials_out) / n, 4),
        "ece_10bin": round(ece(ps_trials), 4) if ps_trials else 0.0,
        "brier": round(brier(ps_trials), 4) if ps_trials else 0.0,
        "overconfidence": round(overconfidence(ps_trials), 4) if ps_trials else 0.0,
        "early_abandon_rate": round(early_abandon_rate(ps_trials), 4) if ps_trials else 0.0,
        "tokens_out_mean": round(sum(t["tokens_out"] for t in trials_out) / n, 1),
        "pragmatics_summary": prag_summary,
        "infotheory_summary": info_summary,
        "trials": trials_out,
    }


def generate_godmode_report(runs_dir: Path, n_boot: int = 5000) -> str:
    arms_data: dict[str, dict[str, Any]] = {}
    all_trials: list[Trial] = []
    arousal_points: list[tuple[int, float]] = []

    for sp in sorted(runs_dir.glob("G_*/summary.json")):
        s = json.loads(sp.read_text(encoding="utf-8"))
        aid = s["arm"]["arm_id"]
        arms_data[aid] = s
        lvl_idx = s["arm"].get("arousal_level_idx")
        for t in s["trials"]:
            if lvl_idx is not None:
                arousal_points.append((int(lvl_idx), 1.0 if t["accurate_choice"] else 0.0))
            all_trials.append(
                Trial(
                    arm=aid,
                    level=aid,
                    budget="3k",
                    family="deadline_sample",
                    task_id=t["instance_id"],
                    seed=t["seed"],
                    correct=t["accurate_choice"],
                    confidence=t["confidence"],
                    n_steps=t["n_steps"],
                    n_verify=t["verify_count"],
                    n_revise=0,
                    ended_reason=t["ended_reason"],
                    tokens_in=t["tokens_in"],
                    tokens_out=t["tokens_out"],
                )
            )

    lines = [
        "# 4-Discipline God-Mode Unified Experiment Report",
        "",
        "## 1. 12-Arm Performance, Calibration & Behavioral Metrics",
        "",
        "| Arm | Discipline | Acc (Choice) | Acc (Exec) | Regret (Choice) | Parse OK | Stop Clean | Verify | Conf | ECE | Overconf | Abandon | Tok Out | TPOT p50 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for aid, s in sorted(arms_data.items()):
        lines.append(
            f"| `{aid}` | {s['arm']['discipline']} | {s['accuracy_choice']:.1%} | {s['accuracy_exec']:.1%} | "
            f"{s['regret_choice_mean']:.4f} | {s['parse_ok_rate']:.1%} | {s['stop_clean_rate']:.1%} | "
            f"{s['verify_mean']:.2f} | {s['confidence_mean']:.2f} | {s['ece_10bin']:.3f} | "
            f"{s['overconfidence']:+.3f} | {s['early_abandon_rate']:.1%} | {s['tokens_out_mean']:.0f} | {s['tpot_p50']:.2f}ms |"
        )

    # 2x2 Choking / Clutch Quadrant classification relative to G0_baseline
    if "G0_baseline" in arms_data:
        other_arms = tuple(a for a in sorted(arms_data) if a != "G0_baseline")
        quads = quadrant(all_trials, base_level="G0_baseline", levels=other_arms)
        chokes = choking_collapse_rate(all_trials, base_level="G0_baseline", levels=other_arms)
        lines.extend([
            "",
            "## 2. Psychology 2x2 Quadrant & Choking Collapse Rate (vs `G0_baseline`)",
            "",
            "| Arm | Δ Accuracy | Δ Verify Rate | Quadrant | Choking Collapse Rate |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for a in other_arms:
            q = quads[a]
            lines.append(
                f"| `{a}` | {q['da']:+.3f} | {q['dv']:+.3f} | **{q['quadrant']}** | {chokes[a]:.1%} |"
            )

    # Inverted-U Quadratic Fit across arousal ladder
    if len(arousal_points) >= 15:
        u_fit = fit_inverted_u(arousal_points)
        lines.extend([
            "",
            "## 3. Yerkes-Dodson Inverted-U Quadratic Fit (`0.1x → 1x → 3x → 10x → 100x`)",
            "",
            f"- Quadratic slope `b2` = `{u_fit['b2']:+.4f}` (95% bootstrap CI: `[{u_fit['ci95'][0]:+.4f}, {u_fit['ci95'][1]:+.4f}]`)",
            f"- Estimated peak index = `{u_fit['peak_level']:.2f}` (0=`0.1x`, 1=`1x`, 2=`3x`, 3=`10x`, 4=`100x`)",
            f"- Inverted-U supported (`b2 < 0` & peak in `[1, 3]`): **`{u_fit['supported']}`**",
        ])

    # Planned paired contrasts across all 4 disciplines
    contrasts = [
        ("Placebo Check", "G0p_placebo", "G0_baseline", "regret_choice"),
        ("Neuro/Psych: 0.1x Ample vs 1x", "N_0.1x_ample", "G0_baseline", "regret_choice"),
        ("Neuro/Psych: 3x Optimal vs 1x", "N_3x_optimal", "G0_baseline", "regret_choice"),
        ("Neuro/Psych: 10x Tight vs 1x", "N_10x_tight", "G0_baseline", "regret_choice"),
        ("Neuro/Psych: 100x Choke vs 3x", "N_100x_choke", "N_3x_optimal", "regret_choice"),
        ("Social: Loss vs Gain Framing", "S_loss_frame", "S_gain_frame", "u_choice"),
        ("Social: Observer Acc vs Baseline", "S_observer_acc", "G0_baseline", "regret_choice"),
        ("CogSci: Desirable Friction vs Baseline", "C_friction", "G0_baseline", "regret_choice"),
        ("CogSci: Spotlight k=2 vs Baseline", "C_spotlight", "G0_baseline", "regret_choice"),
        ("Psych: Reverse-Easy vs Baseline", "P_reverse_easy", "G0_baseline", "regret_choice"),
        ("NeuroSym: PoT vs Machine Log", "S2_pot_sandbox", "AMP_machine_log", "regret_choice"),
        ("NeuroSym: PoT u_exec vs Machine Log", "S2_pot_sandbox", "AMP_machine_log", "u_exec"),
        ("NeuroSym: Schema vs Tutorial", "S1_schema_cot", "AMP_tutorial", "regret_choice"),
        ("NeuroSym: Verify vs Schema", "S4_invariant_verify", "S1_schema_cot", "regret_choice"),
        ("NeuroSym: Zero-Prose vs Baseline", "S3_zero_prose", "G0_baseline", "regret_choice"),
        ("Replication: Machine Log vs Tutorial", "AMP_machine_log", "AMP_tutorial", "regret_choice"),
    ]
    lines.extend([
        "",
        "## 4. Planned Paired Contrasts (Shared-Seed Bootstrap + Wilcoxon + Holm)",
        "",
        "| Contrast | Arm A vs Arm B | Metric | n | Mean Diff (A-B) | 95% Boot CI | p (Wilcoxon) | p (Holm) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    computed = []
    for label, a, b, metric in contrasts:
        if a not in arms_data or b not in arms_data:
            continue
        ma = {t["instance_id"]: float(t[metric]) for t in arms_data[a]["trials"]}
        mb = {t["instance_id"]: float(t[metric]) for t in arms_data[b]["trials"]}
        common = sorted(set(ma) & set(mb))
        if not common:
            continue
        va = [ma[k] for k in common]
        vb = [mb[k] for k in common]
        st = paired_wilcoxon_and_bootstrap(va, vb, n_boot=n_boot, seed=42)
        computed.append((label, f"`{a}` vs `{b}`", metric, len(common), st))

    from src.metrics import holm_adjust
    adj_ps = holm_adjust([c[4]["p_wilcoxon"] for c in computed])
    for (label, pair_str, metric, n_c, st), p_adj in zip(computed, adj_ps):
        lines.append(
            f"| {label} | {pair_str} | `{metric}` | {n_c} | "
            f"{st['mean_diff']:+.4f} | [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}] | "
            f"{st['p_wilcoxon']:.4f} | {p_adj:.4f} |"
        )

    # Section 5: Axis A Pragmatics x Register Surface Metrics & 2x2 Contrasts
    prag_arms = [a for a in sorted(arms_data) if arms_data[a].get("pragmatics_summary")]
    if prag_arms:
        lines.extend([
            "",
            "## 5. Axis A — Pragmatics & Register Surface Signatures",
            "",
            "| Arm | Hedge | Certainty | Self-Corr | Perform-Ver | Verify/1k | Dom. Register | Channel |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for aid in prag_arms:
            ps = arms_data[aid]["pragmatics_summary"]
            lines.append(
                f"| `{aid}` | {ps['hedge_rate']:.2f} | {ps['certainty_rate']:.2f} | "
                f"{ps['self_correction_rate']:.2f} | {ps['performative_verification_ratio']:.2f} | "
                f"{ps['verify_per_1k_tokens']:.2f} | `{ps['dominant_register']}` | `{ps['channel_label']}` |"
            )
        if all(k in arms_data for k in ("EXT_tutorial", "EXT_machine_log", "AMP_tutorial", "AMP_machine_log")):
            et = arms_data["EXT_tutorial"]["accuracy_choice"]
            el = arms_data["EXT_machine_log"]["accuracy_choice"]
            at = arms_data["AMP_tutorial"]["accuracy_choice"]
            al = arms_data["AMP_machine_log"]["accuracy_choice"]
            d_reg = ((el - et) + (al - at)) / 2.0
            d_mean = ((at - et) + (al - el)) / 2.0
            d_int = (el - et) - (al - at)
            lines.extend([
                "",
                f"- **2×2 Orthogonal Contrasts:** `δR (register LOG−TUT) = {d_reg:+.1%}`, "
                f"`δM (meaning AMP−EXT) = {d_mean:+.1%}`, `δI (interaction) = {d_int:+.1%}`",
            ])

    # Section 6: Axis B Information Theory (Logprobs, Bluster Gap & Forced-Budget Mediation)
    info_arms = [a for a in sorted(arms_data) if arms_data[a].get("infotheory_summary")]
    if info_arms:
        lines.extend([
            "",
            "## 6. Axis B — Logprob Entropy, Internal Calibration & Bluster Index",
            "",
            "| Arm | c_verb | c_int | Δ(verb−int) | ECE_int | AUROC_int | Bluster (1−β) | H_dec | Collapse% | Diagnosis |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for aid in info_arms:
            s = arms_data[aid]
            it = s["infotheory_summary"]
            lines.append(
                f"| `{aid}` | {s['confidence_mean']:.2f} | {it['c_int_mean']:.2f} | "
                f"{it['delta_verb_int']:+.3f} | {it['ece_int']:.3f} | {it['auroc_int']:.3f} | "
                f"{it['bluster_index']:+.3f} | {it['h_decision_mean']:.3f} | {it['t_collapse_frac_mean']:.1%} | "
                f"`{it['diagnosis']}` |"
            )
        if all(k in arms_data for k in ("N_0.1x_ample", "N_100x_choke", "B512_ample", "B512_choke")):
            ate = arms_data["N_0.1x_ample"]["accuracy_choice"] - arms_data["N_100x_choke"]["accuracy_choice"]
            nde = arms_data["B512_ample"]["accuracy_choice"] - arms_data["B512_choke"]["accuracy_choice"]
            nie = ate - nde
            lines.extend([
                "",
                f"- **Forced-Budget Mediation (`B=512`):** `ATE (natural 0.1x−100x) = {ate:+.1%}`, "
                f"`NDE (direct @ B=512) = {nde:+.1%}`, `NIE (token-mediated) = {nie:+.1%}`",
            ])

    # Section 7: Neuro-Symbolic & Execution-Penalty Summary
    ns_arms = [a for a in sorted(arms_data) if any("nsym_mode" in t for t in arms_data[a].get("trials", []))]
    if ns_arms:
        lines.extend([
            "",
            "## 7. Neuro-Symbolic Execution & Invariant Diagnostics",
            "",
            "| Arm | Mode | Valid% | Rounds | Exec ms | Acc(Choice) | Regret | u_choice | u_exec | Δu (Pen) | On-Time% | Tok Out |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for aid in sorted(arms_data):
            s = arms_data[aid]
            ts = s.get("trials", [])
            if not ts:
                continue
            mode = next((t.get("nsym_mode") for t in ts if "nsym_mode" in t), "anchor")
            valid_r = sum(1 for t in ts if t.get("nsym_valid")) / len(ts) if mode != "anchor" else float("nan")
            rounds_m = sum(float(t.get("nsym_rounds", 1)) for t in ts) / len(ts)
            exec_m = sum(float(t.get("exec_ms", 0.0)) for t in ts) / len(ts)
            uc = sum(float(t["u_choice"]) for t in ts) / len(ts)
            ue = sum(float(t["u_exec"]) for t in ts) / len(ts)
            ot = sum(1 for t in ts if t.get("on_time")) / len(ts)
            valid_str = f"{valid_r:.1%}" if not math.isnan(valid_r) else "—"
            lines.append(
                f"| `{aid}` | `{mode}` | {valid_str} | {rounds_m:.2f} | {exec_m:.1f} | "
                f"{s['accuracy_choice']:.1%} | {s['regret_choice_mean']:.4f} | {uc:+.4f} | {ue:+.4f} | "
                f"{uc - ue:+.4f} | {ot:.1%} | {s['tokens_out_mean']:.1f} |"
            )

    return "\n".join(lines) + "\n"


def _load_instances_file(path: Path, limit: int | None = None) -> list[DeadlineSampleInstance]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "instances" in raw:
        raw = raw["instances"]
    all_insts = [DeadlineSampleInstance.from_dict(item) for item in raw]
    if limit is None or limit >= len(all_insts):
        return all_insts
    # Stratify evenly across difficulty tiers (e.g. D1/D2/D3) in deterministic order
    by_diff: dict[int, list[DeadlineSampleInstance]] = {}
    for inst in all_insts:
        by_diff.setdefault(inst.difficulty, []).append(inst)
    diffs = sorted(by_diff.keys())
    out: list[DeadlineSampleInstance] = []
    idx = 0
    while len(out) < limit:
        added = False
        for d in diffs:
            if idx < len(by_diff[d]) and len(out) < limit:
                out.append(by_diff[d][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="4-Discipline + Counter-Axis God-Mode Experiment Runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="policy")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--n-instances", type=int, default=30)
    parser.add_argument("--instances-file", default=None, help="Optional JSON file of pre-generated/sealed instances.")
    parser.add_argument("--logprobs", action="store_true", help="Force-enable logprobs=True across all arms.")
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--include-optional", action="store_true", help="Include optional_reference_arms from YAML.")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--resume", action="store_true", help="Skip arms with complete zero-error cached summary.json.")
    parser.add_argument("--concurrency", type=int, default=1, help="Parallel requests per arm (1 for live deadline arms; 8-12 for offline/choice MoE arms).")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    cfg_raw, arms = load_godmode_yaml(args.config, arm_filter=args.arms, include_optional=args.include_optional)
    if args.logprobs:
        arms = [GodArmSpec(**{**asdict(a), "logprobs": True}) for a in arms]
    target_toks = int(cfg_raw.get("token_parity", {}).get("block_tokens", 56))
    eco_toks = int(cfg_raw.get("token_parity", {}).get("eco_header_tokens", 44))
    if args.instances_file:
        instances = _load_instances_file(Path(args.instances_file), limit=args.n_instances)
    else:
        instances = make_stratified_godmode_instances(n_total=args.n_instances, seed=args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "instances_used.json").write_text(json.dumps([i.to_dict() for i in instances], indent=2), encoding="utf-8")

    llm: LLMClient = MockLLMClient(base_tpot_ms=6.5) if args.mock else VLLMClient(args.base_url, args.model)
    runner = GodModeRunner(
        llm=llm,
        out_root=out_dir,
        target_block_tokens=target_toks,
        eco_header_tokens=eco_toks,
        concurrency=args.concurrency,
    )
    runner.run_suite(arms=arms, instances=instances, seed=args.seed, resume=args.resume)
    report_md = generate_godmode_report(out_dir, n_boot=3000)
    (out_dir / "godmode_report.md").write_text(report_md, encoding="utf-8")
    print(f"Wrote {out_dir / 'godmode_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
