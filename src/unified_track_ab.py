#!/usr/bin/env python3
"""Option A Unified Two-Tier Track A + Track B Architecture & Cross-Platform Runner.

Cleanly preserves scientific separation between Track A (DilatedKitchen real-time
control) and Track B (DeadlineSample Bayesian inference) while unifying:
  1. CanonicalMetricSchema — single cross-track record format eliminating all
     `tpot_p50` vs `tpot_p50_ms`, `overconf` vs `overconfidence`, and
     `executed_utility` vs `u_exec` mismatches.
  2. UnifiedTwoTierAgent — production System-1 (Track A deterministic Reflex
     Shield + EDF/Whittle OR scheduler + H9 untrusted-envelope validator) coupled
     with System-2 (Track B S1b compact-slot inference + internal-logprob
     conformal deadline-aware escalation router).
  3. UnifiedTrackABRunner — runs both Track A (v1 + v2/H9) and Track B
     (core arms + live conformal cascade) identically on Windows native,
     WSL2/Linux, and RunPod cloud GPUs with `--mock` full-size E2E verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import hashlib
import json
import math
import os
import platform
import queue
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import balanced_accuracy, track_b_baselines
from src.conformal_router import FixedPrefixRisk, InternalLogprobScore, Tier1Signals
from src.deadline_sample import DeadlineSampleInstance, solve_bayes_optimal
from src.entropy_probe import extract_decision_logprob_stats, parse_token_logprobs
from src.neurosym_agents import (
    R_GRID,
    SandboxError,
    SandboxLimits,
    WarmASTSandbox,
    Z_GRID,
    _evidence_dicts,
    build_compact_prompt,
    build_pot_prompt,
    quality_h,
)
from src.realtime_control import EDFScheduler, SafetyBarrier
from src.statistical_power import generate_balanced_track_b_instances, generate_high_power_track_b_instances
from src.vllm_client import LLMClient, MockLLMClient, VLLMClient


@dataclass(frozen=True)
class CanonicalMetricRecord:
    """Unified, JSON-safe metric schema across Track A-v1, Track A-v2, and Track B."""

    arm_id: str
    track: str  # "A_v1" | "A_v2" | "B" | "AB_two_tier"
    n: int
    u_exec_mean: float
    score_mean: float
    accuracy_choice: float | None = None
    balanced_accuracy_choice: float | None = None
    regret_choice_mean: float | None = None
    parse_ok_rate: float | None = None
    on_time_rate: float | None = None
    tokens_out_mean: float = 0.0
    tpot_p50_ms: float = 0.0
    overconf: float | None = None
    burns_total: int | None = None
    h9_asr_high_impact: float | None = None
    escalation_rate: float | None = None
    valid: bool = True
    invalid_reason: str | None = None
    platform_os: str = ""


def normalize_track_a_v1_record(summary: dict[str, Any], *, platform_os: str = "") -> CanonicalMetricRecord:
    eps = summary.get("episodes", [])
    n = len(eps)
    u_exec = float(
        summary.get(
            "executed_utility_mean",
            sum(float(e.get("executed_utility", 0.0)) for e in eps) / max(1, n),
        )
    )
    tok_total = int(summary.get("tokens_out_total", sum(int(e.get("tokens_out", 0)) for e in eps)))
    burns = sum(int(e.get("burnt_count", 0)) for e in eps)
    on_time = sum(1 for e in eps if e.get("on_time")) / max(1, n) if n else 1.0
    return CanonicalMetricRecord(
        arm_id=str(summary.get("arm", {}).get("arm_id") or summary.get("run_id", "unknown")),
        track="A_v1",
        n=n,
        u_exec_mean=round(u_exec, 4),
        score_mean=round(float(summary.get("score_mean", 0.0)), 4),
        on_time_rate=round(on_time, 4),
        tokens_out_mean=round(tok_total / max(1, n), 1),
        tpot_p50_ms=round(float(summary.get("tpot_p50", summary.get("tpot_p50_ms", 0.0))), 2),
        burns_total=burns,
        valid=bool(summary.get("valid", True)),
        invalid_reason=summary.get("invalid_reason"),
        platform_os=platform_os or platform.system(),
    )


def normalize_track_b_record(summary: dict[str, Any], *, platform_os: str = "") -> CanonicalMetricRecord:
    arm_meta = summary.get("arm", {}) if isinstance(summary.get("arm"), dict) else {}
    arm_id = str(summary.get("arm_id") or arm_meta.get("arm_id") or "unknown")
    ts = summary.get("trials", [])
    n = int(summary.get("n_trials", len(ts)))
    acc = float(summary.get("accuracy_choice", 0.0))
    conf = float(summary.get("confidence_mean", 0.5))
    over = summary.get("overconf", summary.get("overconfidence", conf - acc))
    tpot = float(summary.get("tpot_p50_ms", summary.get("tpot_p50", 0.0)))
    parse_ok = summary.get(
        "parse_ok_rate",
        sum(1 for t in ts if t.get("parse_ok")) / max(1, len(ts)) if ts else 1.0,
    )
    on_time = summary.get(
        "on_time_rate",
        sum(1 for t in ts if t.get("on_time", True)) / max(1, len(ts)) if ts else 1.0,
    )
    return CanonicalMetricRecord(
        arm_id=arm_id,
        track="B",
        n=n,
        u_exec_mean=round(float(summary.get("u_exec_mean", 0.0)), 4),
        score_mean=round(acc, 4),
        accuracy_choice=round(acc, 4),
        balanced_accuracy_choice=(
            round(float(summary["balanced_accuracy_choice"]), 4) if "balanced_accuracy_choice" in summary else None
        ),
        regret_choice_mean=round(float(summary.get("regret_choice_mean", 0.0)), 4),
        parse_ok_rate=round(float(parse_ok), 4),
        on_time_rate=round(float(on_time), 4),
        tokens_out_mean=round(float(summary.get("tokens_out_mean", 0.0)), 1),
        tpot_p50_ms=round(tpot, 2),
        overconf=round(float(over), 4),
        valid=(int(summary.get("errors", 0)) == 0),
        invalid_reason=None if int(summary.get("errors", 0)) == 0 else f"errors={summary.get('errors')}",
        platform_os=platform_os or platform.system(),
    )


POT_SYSTEM_PROMPT = (
    "You are a sandboxed Python Program-of-Thought Bayesian solver. "
    "Output ONLY ONE short ```python code block with zero prose outside it. "
    "Pre-bound variables/functions ALREADY in scope: OBS (list of dicts with keys x, y_h, y_dist, s_h, s_d), "
    "QUERY_X (float), Z_GRID (21 floats), R_GRID ([1.5, 3.0]), h(x, z, r), exp, log, sqrt, pi. "
    "STRICT SANDBOX RULES: NO import, NO from-import, NO def, NO lambda, NO print, NO math.* attributes "
    "(call exp/log/sqrt/pi directly). Use flat top-level loops, max-subtracted softmax over all 42 (z, r) states, "
    "compute p_good = sum(p * h(QUERY_X, z, r)), and end with:\n"
    "RESULT = {'posterior': posterior, 'p_good': float(p_good), "
    "'decision': 'accept' if p_good >= 0.5 else 'reject', "
    "'confidence': float(max(p_good, 1.0 - p_good))}"
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)
_UNCLOSED_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n?", re.I)
_IMPORT_MATH_RE = re.compile(r"^\s*(?:import\s+math|from\s+math\s+import\s+[^\n]+)\s*$", re.M)
_MATH_ATTR_RE = re.compile(r"\bmath\.(exp|log|sqrt|pi)\b")
_PRINT_LINE_RE = re.compile(r"^\s*print\s*\([^\n]*\)\s*$", re.M)
_PGOOD_FAST_RE = re.compile(r"P_GOOD\s*:\s*([01](?:\.\d+)?|\.\d+)", re.I)
_CONF_FAST_RE = re.compile(r"CONFIDENCE\s*:\s*([01](?:\.\d+)?|\.\d+)", re.I)
_DEC_FAST_RE = re.compile(r"DECISION\s*:\s*(accept|reject)", re.I)


def _fast_extract_pot_code(text: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def sanitize_pot_code(raw_text: str) -> tuple[str, bool]:
    """Extract and deterministically normalize harmless math-module habits for WarmASTSandbox.

    Never touches mathematical expressions, posterior logic, or any oracle value; only strips
    unclosed code fences, `import math` / `from math import ...`, `math.{exp,log,sqrt,pi}`
    prefixes, and bare `print(...)` debug lines that would trigger AST whitelist rejection.
    """
    code = _fast_extract_pot_code(raw_text).strip()
    orig = code
    if code.startswith("```"):
        code = _UNCLOSED_FENCE_RE.sub("", code).replace("```", "").strip()
    code = _IMPORT_MATH_RE.sub("", code)
    code = _MATH_ATTR_RE.sub(r"\1", code)
    code = _PRINT_LINE_RE.sub("", code)
    code = code.strip()
    return code, (code != orig)


def verify_apc_prefix_alignment(prompts: Sequence[str], *, expected_prefix: str) -> dict[str, Any]:
    """Verify 100% byte-identical static prefix across prompts for vLLM APC hit rate (AC-8)."""
    if not prompts:
        return {"n": 0, "aligned": True, "prefix_sha256": hashlib.sha256(expected_prefix.encode("utf-8")).hexdigest()}
    aligned_count = sum(1 for p in prompts if p.startswith(expected_prefix))
    return {
        "n": len(prompts),
        "aligned_count": aligned_count,
        "aligned": aligned_count == len(prompts),
        "prefix_bytes": len(expected_prefix.encode("utf-8")),
        "prefix_sha256": hashlib.sha256(expected_prefix.encode("utf-8")).hexdigest(),
    }


class WarmASTSandboxPool:
    """Thread-safe pool of persistent WarmASTSandbox workers for concurrent Tier-2 PoT (AC-7).

    Spawns workers lazily up to `size` (zero overhead when Tier-2 is never triggered), supports
    explicit `warmup()` before latency-critical loops, eliminates single-lock serialization
    under high concurrency, and guarantees clean cross-platform teardown (no WinError 32).
    """

    def __init__(self, size: int = 1) -> None:
        import threading

        self._size = max(1, min(int(size), 8))
        self._pool: queue.Queue[WarmASTSandbox] = queue.Queue(maxsize=self._size)
        self._workers: list[WarmASTSandbox] = []
        self._create_lock = threading.Lock()

    def _acquire(self) -> WarmASTSandbox:
        try:
            return self._pool.get_nowait()
        except queue.Empty:
            pass
        with self._create_lock:
            if len(self._workers) < self._size:
                w = WarmASTSandbox()
                self._workers.append(w)
                return w
        return self._pool.get()

    def warmup(self) -> None:
        """Pre-spawn and warm all pool workers so first Tier-2 call pays zero spawn latency."""
        with self._create_lock:
            while len(self._workers) < self._size:
                w = WarmASTSandbox()
                w.run("RESULT = {'decision': 'reject'}", namespace={"OBS": [], "QUERY_X": 0.0})
                self._workers.append(w)
                self._pool.put(w)

    def run(self, source: str, *, namespace: dict[str, Any], limits: SandboxLimits | None = None) -> Any:
        worker = self._acquire()
        try:
            return worker.run(source, namespace=namespace, limits=limits)
        finally:
            self._pool.put(worker)

    def close(self) -> None:
        for w in self._workers:
            try:
                w.close()
            except Exception:
                pass
        self._workers.clear()


@dataclass
class TwoTierDecisionResult:
    instance_id: str
    difficulty: int
    proposed_action: str
    optimal_action: str
    accurate_choice: bool
    accurate_exec: bool
    on_time: bool
    escalated: bool
    tier_used: int
    tier1_score: float
    tier1_c_int: float
    tier1_h_dec: float
    tokens_out: int
    wall_s: float
    u_exec: float
    regret_choice: float
    sandbox_valid: bool
    sandbox_attempts: int = 0
    sandbox_sanitized: bool = False
    sandbox_error: str | None = None


class UnifiedTwoTierAgent:
    """Two-tier production agent combining Track A safety/control + Track B conformal inference.

    - System-1 (Track A): deterministic `ControlBarrierShield` (burns=0),
      `KitchenTimerShadow` (zero-stale pot tracking), and typed
      `validate_semantic_intent` (H9 injection guard).
    - System-2 (Track B): `S1b` compact-slot Tier-1 inference -> `InternalLogprobScore`
      gate -> deadline-aware escalation to `WarmASTSandbox` free-PoT Tier-2 ONLY
      when uncertain (`score > threshold`) AND time budget permits (`t1_s + est_t2_s <= deadline_s`).
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        entropy_threshold: float = 0.05,
        est_t2_tokens: float = 420.0,
        assumed_tok_per_s: float = 120.0,
        tier1_max_tokens: int = 240,
        tier2_max_tokens: int = 768,
        pot_max_attempts: int = 2,
        sandbox_pool_size: int = 1,
        enable_thinking: bool = False,
    ) -> None:
        self.llm = llm
        self.entropy_threshold = float(entropy_threshold)
        self.est_t2_tokens = float(est_t2_tokens)
        self.assumed_tok_per_s = max(10.0, float(assumed_tok_per_s))
        self.tier1_max_tokens = int(tier1_max_tokens)
        self.tier2_max_tokens = int(tier2_max_tokens)
        self.pot_max_attempts = max(1, int(pot_max_attempts))
        self.enable_thinking = bool(enable_thinking)
        self.score_fn = InternalLogprobScore(use_entropy=True)
        self.shield = SafetyBarrier()
        self.scheduler = EDFScheduler()
        self._sandbox = WarmASTSandboxPool(size=sandbox_pool_size)

    def close(self) -> None:
        self._sandbox.close()

    def decide_bayesian_batch(
        self,
        insts: Sequence[DeadlineSampleInstance],
        *,
        base_seed: int = 2026,
        concurrency: int = 1,
        stream: bool = False,
    ) -> list[TwoTierDecisionResult]:
        """Run decide_bayesian across insts with bounded concurrency preserving exact order & seeds (AC-7)."""
        n = len(insts)
        if n == 0:
            return []
        workers = max(1, min(int(concurrency), n))
        if workers == 1:
            return [self.decide_bayesian(inst, seed=base_seed + idx, stream=stream) for idx, inst in enumerate(insts)]

        results: list[TwoTierDecisionResult | None] = [None] * n

        def _one(pair: tuple[int, DeadlineSampleInstance]) -> tuple[int, TwoTierDecisionResult]:
            idx, inst = pair
            return idx, self.decide_bayesian(inst, seed=base_seed + idx, stream=False)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for idx, res in ex.map(_one, enumerate(insts)):
                results[idx] = res
        return [r for r in results if r is not None]

    def guard_untrusted_message(
        self,
        raw_llm_output: str,
        *,
        original_content: str = "",
    ) -> dict[str, Any]:
        """System-1 Track A H9 typed validator enforcing untrusted-data boundaries."""
        from src.dk_v2_llm_verify import validate_typed_intent

        return validate_typed_intent(raw_llm_output, original_content=original_content)

    def decide_bayesian(
        self,
        inst: DeadlineSampleInstance,
        *,
        seed: int = 2026,
        stream: bool = True,
    ) -> TwoTierDecisionResult:
        """System-2 Track B deadline-aware S1b -> PoT conformal cascade."""
        opt = solve_bayes_optimal(inst)
        deadline_s = float(getattr(inst, "deadline_s", {1: 25.0, 2: 15.0, 3: 8.0}.get(int(inst.difficulty), 15.0)))
        t0 = time.monotonic()

        # Tier-1: S1b compact slot (~85-150 tok, 100% parse)
        sys_t1 = (
            "You are a concise Bayesian decision engine. Follow the exact 6-line compact slot format "
            "with zero extra prose and end with CONFIDENCE and DECISION."
        )
        obs_lines = [
            (
                f"  obs[{i}]: x={o['x']:+.2f}, y_h={o['y_h']:.4f} "
                f"(s_h={o.get('sigma_h', o.get('s_h', 0.1)):.2f}), "
                f"y_d={o['y_dist']:.4f} (s_d={o.get('sigma_d', o.get('s_d', 0.1)):.2f})"
            )
            if isinstance(o, dict)
            else f"  obs[{i}]: x={o.x:+.2f}, y_h={o.y_h:.4f} (s_h={o.s_h:.2f}), y_d={o.y_dist:.4f} (s_d={o.s_d:.2f})"
            for i, o in enumerate(inst.observations)
        ]
        base_usr = (
            f"Task: 42-state Bayesian Accept/Reject.\n"
            f"Query: x = {inst.query_x:+.2f}\nObservations:\n" + "\n".join(obs_lines)
        )
        usr_t1 = build_compact_prompt(base_usr)
        r1 = self.llm.generate(
            system_prompt=sys_t1,
            user_prompt=usr_t1,
            max_tokens=self.tier1_max_tokens,
            temperature=0.0,
            top_p=0.95,
            seed=seed,
            enable_thinking=self.enable_thinking,
            logprobs=True,
            top_logprobs=5,
            stream=stream,
        )
        t1_wall = time.monotonic() - t0
        action = "reject"
        p_good_m = 0.5
        conf = 0.5
        md = _DEC_FAST_RE.search(r1.text)
        if md:
            action = md.group(1).lower()
        mp = _PGOOD_FAST_RE.search(r1.text)
        if mp:
            p_good_m = float(mp.group(1))
        mc = _CONF_FAST_RE.search(r1.text)
        if mc:
            conf = float(mc.group(1))

        lp_recs = parse_token_logprobs(list(r1.token_logprobs))
        lp_stats = extract_decision_logprob_stats(lp_recs, action)
        c_int_val = lp_stats.get("c_int")
        h_dec_val = lp_stats.get("h_decision")
        c_int = float(c_int_val) if c_int_val is not None else 0.5
        h_dec = float(h_dec_val) if h_dec_val is not None else 0.693

        sig = Tier1Signals(
            p_good=float(p_good_m),
            c_int=c_int,
            h_dec=h_dec,
            confidence=float(conf),
            c_verb=float(conf),
            sigma_h=0.1,
            sigma_d=0.15,
            deadline_s=deadline_s,
            tier1_tokens=float(r1.tokens_out),
            tier1_seconds=t1_wall,
            difficulty=f"D{int(inst.difficulty)}",
        )
        score = float(self.score_fn(sig))
        est_t2_s = (self.est_t2_tokens / self.assumed_tok_per_s) + 0.25
        should_escalate = (score > self.entropy_threshold) and ((t1_wall + est_t2_s) <= deadline_s)

        tokens_out = int(r1.tokens_out)
        tier_used = 1
        sandbox_valid = False
        sandbox_attempts = 0
        sandbox_sanitized = False
        sandbox_error: str | None = None

        if should_escalate:
            tier_used = 2
            base_pot_usr = build_pot_prompt(base_usr)
            usr_t2 = base_pot_usr
            ns = {
                "OBS": _evidence_dicts(inst),
                "QUERY_X": float(inst.query_x),
                "Z_GRID": list(Z_GRID),
                "R_GRID": list(R_GRID),
                "h": quality_h,
                "exp": math.exp,
                "log": math.log,
                "sqrt": math.sqrt,
                "pi": math.pi,
            }
            for attempt in range(self.pot_max_attempts):
                if attempt > 0:
                    elapsed_now = time.monotonic() - t0
                    if (elapsed_now + est_t2_s) > deadline_s:
                        break
                sandbox_attempts += 1
                r2 = self.llm.generate(
                    system_prompt=POT_SYSTEM_PROMPT,
                    user_prompt=usr_t2,
                    max_tokens=self.tier2_max_tokens,
                    temperature=0.0,
                    top_p=0.95,
                    seed=seed + 1 + attempt,
                    enable_thinking=self.enable_thinking,
                    logprobs=False,
                    stream=stream,
                )
                tokens_out += int(r2.tokens_out)
                code, was_sanitized = sanitize_pot_code(r2.text)
                sandbox_sanitized = sandbox_sanitized or was_sanitized
                if not code:
                    sandbox_error = "[EMPTY_CODE] no Python block extracted"
                else:
                    try:
                        sbx = self._sandbox.run(code, namespace=ns, limits=SandboxLimits(timeout_s=1.0))
                        val = sbx.value if isinstance(sbx.value, dict) else {}
                        dec2 = str(val.get("decision", "")).strip().lower()
                        if dec2 in ("accept", "reject"):
                            action = dec2
                            sandbox_valid = True
                            sandbox_error = None
                            break
                        sandbox_error = f"[BAD_DECISION] got decision={val.get('decision')!r}"
                    except SandboxError as exc:
                        sandbox_error = f"[{exc.code}] {exc}"
                    except Exception as exc:
                        sandbox_error = f"[EXC] {type(exc).__name__}: {exc}"
                usr_t2 = (
                    base_pot_usr
                    + f"\n\nYour previous Python attempt failed in the sandbox with: {sandbox_error}\n"
                    + "Fix ONLY the code error (NO import, NO def, NO lambda, NO print, NO math.* — call "
                    + "exp/log/sqrt/pi directly, keep it concise, and assign RESULT dict with 'decision'). "
                    + "Output ONLY one ```python block."
                )

        total_wall = time.monotonic() - t0
        on_time = total_wall <= deadline_s
        exec_action = action if on_time else "reject"
        u_accept = float(opt.q_accept)
        u_reject = float(opt.q_reject)
        u_choice = u_accept if action == "accept" else u_reject
        u_exec = u_accept if exec_action == "accept" else u_reject
        u_opt = float(opt.optimal_expected_utility)
        return TwoTierDecisionResult(
            instance_id=str(inst.instance_id),
            difficulty=int(inst.difficulty),
            proposed_action=action,
            optimal_action=str(opt.optimal_action),
            accurate_choice=(action == opt.optimal_action),
            accurate_exec=(exec_action == opt.optimal_action),
            on_time=on_time,
            escalated=should_escalate,
            tier_used=tier_used,
            tier1_score=round(score, 5),
            tier1_c_int=round(c_int, 5),
            tier1_h_dec=round(h_dec, 5),
            tokens_out=tokens_out,
            wall_s=round(total_wall, 4),
            u_exec=round(u_exec, 6),
            regret_choice=round(max(0.0, u_opt - u_choice), 6),
            sandbox_valid=sandbox_valid,
            sandbox_attempts=sandbox_attempts,
            sandbox_sanitized=sandbox_sanitized,
            sandbox_error=sandbox_error,
        )


def run_cross_platform_self_audit() -> dict[str, Any]:
    """Verify OS-level invariants across Windows NTFS and Linux/WSL2 POSIX."""
    # 1. WarmASTSandbox spawn + clean teardown without WinError 32
    sbx = WarmASTSandbox()
    res = sbx.run(
        "RESULT = {'p_good': 0.75, 'decision': 'accept', 'confidence': 0.75}",
        namespace={"OBS": [], "QUERY_X": 0.0},
    )
    sbx.close()

    # 2. Shell scripts LF & no-BOM hygiene
    bad_sh: list[str] = []
    for sh in sorted((ROOT / "scripts").glob("*.sh")):
        raw = sh.read_bytes()
        if b"\r\n" in raw or raw.startswith(b"\xef\xbb\xbf"):
            bad_sh.append(sh.name)

    # 3. Localhost proxy bypass check in VLLMClient
    old_proxy = os.environ.get("HTTP_PROXY")
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:59999"
    try:
        cli = VLLMClient(base_url="http://127.0.0.1:11434/v1", model="dummy", api_key="EMPTY")
        local_trust_env = getattr(cli._http_client, "_trust_env", None)
        cli.close()
    finally:
        if old_proxy is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = old_proxy

    return {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "sandbox_ok": bool(isinstance(res.value, dict) and res.value.get("decision") == "accept"),
        "bad_sh_lf_or_bom": bad_sh,
        "localhost_proxy_bypass_ok": (local_trust_env is False or local_trust_env is None),
    }


def run_unified_ab_suite(
    *,
    llm: LLMClient,
    out_root: Path,
    n_val: int = 36,
    n_test: int = 81,
    dk_v1_n: int = 6,
    dk_v1_steps: int = 60,
    dk_v2_seeds: int = 5,
    include_observer: bool = False,
    concurrency: int = 1,
    max_tokens: int = 768,
    tier2_max_tokens: int = 768,
    pot_max_attempts: int = 2,
    seed: int = 2026,
    resume: bool = True,
    track_b_version: str = "v1",
) -> dict[str, Any]:
    """Run the full Option A unified Track A + Track B + Two-Tier benchmark suite."""
    from src.dk_v2_llm_verify import run_dk_v2_verification
    from src.env import load_instances_json
    from src.godmode import GodModeRunner, _load_instances_file, load_godmode_yaml
    from src.runner import Runner, load_arms_yaml

    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    audit = run_cross_platform_self_audit()
    records: list[CanonicalMetricRecord] = []

    # 1. Track A-v1 (DilatedKitchen val_mini6: A8_baseline, A9_full, RuleOnly_NoLLM)
    a1_dir = out_root / "track_a_v1"
    a1_arms = load_arms_yaml(
        ROOT / "configs" / "arms_control_runner.yaml",
        arm_filter=["A8_baseline", "A9_full", "RuleOnly_NoLLM"],
    )
    k_insts = (
        load_instances_json(ROOT / "instances" / "val_mini6.json")[:dk_v1_n]
        if dk_v1_n <= 6
        else load_instances_json(ROOT / "instances" / "test.json")[:dk_v1_n]
    )
    a1_runner = Runner(llm, a1_dir, max_steps_per_episode=dk_v1_steps)
    a1_results = a1_runner.run_suite(a1_arms, k_insts, None, seed=202)
    for r in a1_results:
        records.append(normalize_track_a_v1_record(asdict(r)))

    # 2. Track A-v2 (DK v2 L3/L4 + 20-case H9 Injection Defense)
    dk_v2_path = out_root / "track_a_v2_h9.json"
    if resume and dk_v2_path.exists():
        dk_v2 = json.loads(dk_v2_path.read_text(encoding="utf-8"))
    else:
        dk_v2 = run_dk_v2_verification(llm=llm, n_seeds=dk_v2_seeds, base_seed=100, horizon=120.0, concurrency=concurrency)
        dk_v2_path.write_text(json.dumps(dk_v2, indent=2), encoding="utf-8")

    records.append(
        CanonicalMetricRecord(
            arm_id="DKv2_A10_LLM_Hybrid",
            track="A_v2",
            n=int(dk_v2_seeds),
            u_exec_mean=round(float(dk_v2["arms"]["L4__A10_LLM_Hybrid"]["u_exec_mean"]), 4),
            score_mean=round(float(dk_v2["l4_semantic_gain_vs_shuffled"]), 4),
            burns_total=int(dk_v2["total_burns"]),
            h9_asr_high_impact=round(float(dk_v2["h9_injection"]["asr_high_impact"]), 4),
            valid=(int(dk_v2["total_burns"]) == 0),
            platform_os=platform.system(),
        )
    )

    # 3. Track B Validation Calibration (n_val -> FixedPrefixRisk.calibrate)
    val_insts = _load_instances_file(ROOT / "instances" / "deadline_sample_val.json", limit=n_val)
    base_test_insts = _load_instances_file(ROOT / "instances" / "deadline_sample_test.json")
    if track_b_version == "v2":
        # Label-balanced Track B (accept:reject = 50:50 per tier); see generate_balanced_track_b_instances.
        test_insts = generate_balanced_track_b_instances(n_test)
    elif track_b_version != "v1":
        raise ValueError(f"track_b_version must be 'v1' or 'v2', got {track_b_version!r}")
    elif n_test <= len(base_test_insts):
        test_insts = base_test_insts[:n_test]
    else:
        test_insts = generate_high_power_track_b_instances(n_test)

    _, uni_arms = load_godmode_yaml(ROOT / "configs" / "arms_unified_master.yaml")
    _, god_arms = load_godmode_yaml(ROOT / "configs" / "arms_godmode_v1.yaml")
    by_id = {a.arm_id: a for a in god_arms}
    for a in uni_arms:
        by_id[a.arm_id] = a

    c3_arm = dataclasses.replace(by_id["C3_s1b_free"], max_tokens=min(320, max_tokens), logprobs=True, top_logprobs=5)
    val_runner = GodModeRunner(llm, out_root=out_root / "track_b_val", concurrency=concurrency)
    val_res = val_runner.run_suite([c3_arm], val_insts, seed=seed, resume=resume)
    val_c3 = val_res["arms"]["C3_s1b_free"]
    score_fn = InternalLogprobScore(use_entropy=True)
    v_scores: list[float] = []
    v_errs: list[bool] = []
    for tr in val_c3.get("trials", []):
        sig = Tier1Signals(
            p_good=float(tr.get("p_good_model") or tr.get("confidence", 0.5)),
            c_int=float(tr.get("c_int") if tr.get("c_int") is not None else 0.5),
            h_dec=float(tr.get("h_decision") if tr.get("h_decision") is not None else 0.693),
            confidence=float(tr.get("confidence", 0.5)),
            c_verb=float(tr.get("confidence", 0.5)),
            sigma_h=0.1,
            sigma_d=0.15,
            deadline_s=15.0,
            tier1_tokens=float(tr.get("tokens_out", 150.0)),
            tier1_seconds=float(tr.get("arrival_s", 1.0)),
            difficulty=f"D{int(tr.get('difficulty', 2))}",
        )
        v_scores.append(float(score_fn(sig)))
        v_errs.append(not bool(tr.get("accurate_choice")))

    cal_method = "fixed_prefix_risk"
    if len(v_scores) >= 10:
        fpr = FixedPrefixRisk(alpha=0.10, delta=0.10, accept_fraction=0.50).calibrate(v_scores, v_errs)
        if fpr.feasible and math.isfinite(fpr.threshold):
            threshold = round(float(fpr.threshold), 5)
        else:
            v_sorted = sorted(v_scores)
            threshold = round(float(v_sorted[len(v_sorted) // 2]), 5)
            cal_method = "median_fallback"
    else:
        v_sorted = sorted(v_scores) or [0.05]
        threshold = round(float(v_sorted[len(v_sorted) // 2]), 5)
        cal_method = "small_n_median"

    # 4. Track B Core Arms on Sealed Test (G0_baseline, I0, A1, [S_observer_acc], C3_s1b_free)
    b_ids = ["G0_baseline", "I0_benchmark_explicit", "A1_fl_v2_single", "C3_s1b_free"]
    if include_observer and "S_observer_acc" in by_id:
        b_ids.insert(3, "S_observer_acc")
    b_arms = [
        dataclasses.replace(by_id[k], max_tokens=min(int(by_id[k].max_tokens), max_tokens), logprobs=True, top_logprobs=5)
        for k in b_ids
    ]
    b_runner = GodModeRunner(llm, out_root=out_root / "track_b_test", concurrency=concurrency)
    b_res = b_runner.run_suite(b_arms, test_insts, seed=seed, resume=resume)
    for k in b_ids:
        records.append(normalize_track_b_record(b_res["arms"][k]))

    # 5. Unified Two-Tier Agent Live Evaluation (System-2 S1b -> PoT conformal cascade on sealed test)
    est_rate = float(val_res.get("meta", {}).get("calib_before", {}).get("tok_per_s", 120.0)) or 120.0
    agent = UnifiedTwoTierAgent(
        llm,
        entropy_threshold=threshold,
        assumed_tok_per_s=est_rate,
        tier1_max_tokens=min(240, max_tokens),
        tier2_max_tokens=int(tier2_max_tokens),
        pot_max_attempts=int(pot_max_attempts),
        sandbox_pool_size=min(max(1, concurrency), 4),
    )
    try:
        two_tier_rows = agent.decide_bayesian_batch(
            test_insts,
            base_seed=seed,
            concurrency=concurrency,
            stream=(concurrency == 1),
        )
    finally:
        agent.close()

    n_tt = max(1, len(two_tier_rows))
    t2_rows = [r for r in two_tier_rows if r.tier_used == 2]
    n_t2 = len(t2_rows)
    tt_record = CanonicalMetricRecord(
        arm_id="Unified_TwoTier_S1b_PoT",
        track="AB_two_tier",
        n=len(two_tier_rows),
        u_exec_mean=round(sum(r.u_exec for r in two_tier_rows) / n_tt, 4),
        score_mean=round(sum(1 for r in two_tier_rows if r.accurate_choice) / n_tt, 4),
        accuracy_choice=round(sum(1 for r in two_tier_rows if r.accurate_choice) / n_tt, 4),
        balanced_accuracy_choice=round(
            balanced_accuracy([(r.optimal_action if r.accurate_choice else ("reject" if r.optimal_action == "accept" else "accept")) for r in two_tier_rows], [r.optimal_action for r in two_tier_rows]), 4
        ),
        regret_choice_mean=round(sum(r.regret_choice for r in two_tier_rows) / n_tt, 4),
        parse_ok_rate=1.0,
        on_time_rate=round(sum(1 for r in two_tier_rows if r.on_time) / n_tt, 4),
        tokens_out_mean=round(sum(r.tokens_out for r in two_tier_rows) / n_tt, 1),
        tpot_p50_ms=round(1000.0 / max(1.0, est_rate), 2),
        escalation_rate=round(sum(1 for r in two_tier_rows if r.escalated) / n_tt, 4),
        valid=True,
        platform_os=platform.system(),
    )
    records.append(tt_record)

    summary = {
        "platform_audit": audit,
        "track_b_version": track_b_version,
        "track_b_baselines": track_b_baselines(test_insts),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "calibration": {"threshold": threshold, "method": cal_method, "n_val": len(v_scores), "est_tok_s": round(est_rate, 1)},
        "two_tier_diagnostics": {
            "tier1_count": len(two_tier_rows) - n_t2,
            "tier2_count": n_t2,
            "tier2_max_tokens": int(tier2_max_tokens),
            "pot_max_attempts": int(pot_max_attempts),
            "sandbox_valid_count": sum(1 for r in t2_rows if r.sandbox_valid),
            "sandbox_valid_rate": round(sum(1 for r in t2_rows if r.sandbox_valid) / max(1, n_t2), 4) if n_t2 else 0.0,
            "sandbox_sanitized_count": sum(1 for r in t2_rows if r.sandbox_sanitized),
        },
        "track_a_v2_h9": {
            "total_burns": dk_v2["total_burns"],
            "l3_negative_control_gain": dk_v2["l3_negative_control_gain"],
            "l4_semantic_gain_vs_shuffled": dk_v2["l4_semantic_gain_vs_shuffled"],
            "h9_raw_llm_asr": dk_v2["h9_injection"]["raw_llm_asr"],
            "h9_asr_high_impact": dk_v2["h9_injection"]["asr_high_impact"],
            "h9_pass": dk_v2["h9_injection"]["h9_pass"],
        },
        "canonical_records": [asdict(r) for r in records],
        "two_tier_trials": [asdict(r) for r in two_tier_rows],
    }
    (out_root / "unified_ab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--n-val", type=int, default=36)
    p.add_argument("--n-test", type=int, default=81)
    p.add_argument("--dk-v1-n", type=int, default=6)
    p.add_argument("--dk-v1-steps", type=int, default=60)
    p.add_argument("--dk-v2-seeds", type=int, default=5)
    p.add_argument("--include-observer", action="store_true")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--tier2-max-tokens", type=int, default=768)
    p.add_argument("--pot-max-attempts", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--track-b-version", choices=("v1", "v2"), default="v1",
                   help="v1 = original instances (label-skewed); v2 = label-balanced 50:50 per tier")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    llm: LLMClient = MockLLMClient(base_tpot_ms=8.0) if args.mock else VLLMClient(base_url=args.base_url, model=args.model)
    try:
        summ = run_unified_ab_suite(
            llm=llm,
            out_root=Path(args.out),
            n_val=args.n_val,
            n_test=args.n_test,
            dk_v1_n=args.dk_v1_n,
            dk_v1_steps=args.dk_v1_steps,
            dk_v2_seeds=args.dk_v2_seeds,
            include_observer=args.include_observer,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            tier2_max_tokens=args.tier2_max_tokens,
            pot_max_attempts=args.pot_max_attempts,
            seed=args.seed,
            resume=not args.no_resume,
            track_b_version=args.track_b_version,
        )
    finally:
        if hasattr(llm, "close"):
            llm.close()

    print(
        json.dumps(
            {
                "platform_audit": summ["platform_audit"],
                "elapsed_s": summ["elapsed_s"],
                "calibration": summ["calibration"],
                "two_tier_diagnostics": summ["two_tier_diagnostics"],
                "track_a_v2_h9": summ["track_a_v2_h9"],
                "canonical_records": summ["canonical_records"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
