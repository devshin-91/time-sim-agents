"""Bridge connecting Axis 1 (`constrained_pot.py`) and Axis 2 (`conformal_router.py`) to `godmode.py`."""

from __future__ import annotations

import atexit
import math
import re
import threading
import time
from typing import Any

from .conformal_router import (
    ConformalScore,
    DeadlineModel,
    FixedPrefixRisk,
    InternalLogprobScore,
    PlattModel,
    Tier1Signals,
    UtilityConfig,
    UtilityRouter,
)
from .constrained_pot import (
    POT_PYTHON_GBNF,
    POT_PYTHON_LARK,
    S1B_COMPACT_SLOT_LARK,
    S1B_COMPACT_SLOT_REGEX_VLLM,
    S1B_LABELS_ONLY_REGEX_VLLM,
    ConstrainedDecodingSpec,
    ConstrainedPOTConfig,
    ConstrainedPOTRunner,
    build_extra_body,
    masked_decision_metrics,
    parse_compact_slot,
    validate_compact_slot,
)
from .entropy_probe import extract_decision_logprob_stats, parse_token_logprobs
from .neurosym_agents import (
    ASTSandbox,
    NsTrialOutput,
    R_GRID,
    SandboxLimits,
    TextResponse,
    WarmASTSandbox,
    Z_GRID,
    _evidence_dicts,
    build_compact_prompt,
    build_pot_prompt,
    quality_h,
)

_GRAMMAR_TABLE: dict[str, tuple[str, str]] = {
    "none": ("none", ""),
    "pot_python_lark": ("grammar", POT_PYTHON_LARK),
    "pot_python_gbnf": ("grammar", POT_PYTHON_GBNF),
    "s1b_regex_vllm": ("regex", S1B_COMPACT_SLOT_REGEX_VLLM),
    "s1b_regex": ("regex", S1B_COMPACT_SLOT_REGEX_VLLM),
    "s1b_lark": ("grammar", S1B_COMPACT_SLOT_LARK),
    "s1b_labels_only": ("regex", S1B_LABELS_ONLY_REGEX_VLLM),
}

# Contradiction-free static prefix rules for grammar-constrained PoT (AC-3):
# Zero markdown-fence instructions, zero keyword arguments, placed at prompt prefix for vLLM APC hits.
_CONSTRAINED_POT_RULES = """\
CONSTRAINED PROGRAM-OF-THOUGHT MODE. Emit raw top-level Python statements directly with 4-space indentation.
Already defined in scope:
- OBS: list of dicts [{"x", "y_h", "y_dist", "s_h", "s_d"}, ...]
- QUERY_X: float (use ONLY for p_good, NEVER as an observation)
- Z_GRID: 21 floats [-1.0..1.0], R_GRID: [1.5, 3.0]
- h(x, z, r), exp(v), log(v), sqrt(v), pi
Strict rules: NO import, NO def, NO lambda, NO print, NO keyword arguments, NO math.exp (call exp/log/sqrt directly).
Compute log-weights over (z in Z_GRID, r in R_GRID), normalize with max-subtraction so sum(posterior)==1,
compute p_good = sum(p(z,r)*h(QUERY_X,z,r)), and end with:
RESULT = {
    "posterior": posterior,
    "p_good": float(p_good),
    "decision": "accept" if p_good >= 0.5 else "reject",
    "confidence": float(max(p_good, 1.0 - p_good)),
}
"""


def build_constrained_pot_prompt(base_user_prompt: str, *, grammar_constrained: bool) -> str:
    """Build prefix-cache-friendly PoT prompt without markdown-fence contradictions (AC-3)."""
    if grammar_constrained:
        return _CONSTRAINED_POT_RULES + "\n\n" + base_user_prompt
    return build_pot_prompt(base_user_prompt)


def _build_pot_namespace(instance: Any) -> dict[str, Any]:
    return {
        "OBS": _evidence_dicts(instance),
        "QUERY_X": float(instance.query_x),
        "Z_GRID": list(Z_GRID),
        "R_GRID": list(R_GRID),
        "h": quality_h,
        "exp": math.exp,
        "log": math.log,
        "sqrt": math.sqrt,
        "pi": math.pi,
    }


_SHARED_WARM_SANDBOX: WarmASTSandbox | None = None
_SHARED_WARM_LOCK = threading.Lock()


def _make_sandbox(timeout_s: float) -> Any:
    global _SHARED_WARM_SANDBOX
    with _SHARED_WARM_LOCK:
        if _SHARED_WARM_SANDBOX is None:
            _SHARED_WARM_SANDBOX = WarmASTSandbox()
            atexit.register(_SHARED_WARM_SANDBOX.close)
        sbx = _SHARED_WARM_SANDBOX

    class _BoundSandbox:
        def __init__(self, t_s: float) -> None:
            self._sbx = sbx
            self._lim = SandboxLimits(timeout_s=t_s)

        def run(self, source: str, *, namespace: dict[str, Any]) -> Any:
            return self._sbx.run(source, namespace=namespace, limits=self._lim)

    return _BoundSandbox(timeout_s)


def maybe_run_constrained(
    arm: Any,
    instance: Any,
    llm: Any,
    system_prompt: str,
    base_user_prompt: str,
    *,
    seed: int,
) -> NsTrialOutput | None:
    """Run Axis 1 constrained decoding if `arm.constrained` is configured; else None."""
    cfg_raw = getattr(arm, "constrained", None)
    if not isinstance(cfg_raw, dict):
        return None

    grammar_key = str(cfg_raw.get("grammar", "none")).strip()
    if grammar_key not in _GRAMMAR_TABLE:
        raise ValueError(f"Unsupported constrained grammar key: {grammar_key!r}")
    g_kind, g_text = _GRAMMAR_TABLE[grammar_key]
    is_s1b = ("s1b" in grammar_key) or ("compact_slot" in str(getattr(arm, "raw_directive", "")))

    t0 = time.monotonic()

    # Path A: S1b compact slot (free, regex, or labels-only placebo)
    if is_s1b:
        prompt = build_compact_prompt(base_user_prompt)
        extra_body = (
            build_extra_body(ConstrainedDecodingSpec(g_kind, g_text))
            if g_kind != "none"
            else None
        )
        resp = llm.generate(
            system_prompt=system_prompt,
            user_prompt=prompt,
            max_tokens=int(getattr(arm, "max_tokens", 320)),
            temperature=float(getattr(arm, "temperature", 0.7)),
            top_p=float(getattr(arm, "top_p", 0.8)),
            seed=seed,
            enable_thinking=bool(getattr(arm, "enable_thinking", False)),
            reasoning_effort=getattr(arm, "reasoning_effort", None),
            logprobs=bool(getattr(arm, "logprobs", True)),
            top_logprobs=int(getattr(arm, "top_logprobs", 20)) if getattr(arm, "logprobs", True) else None,
            extra_body=extra_body,
        )
        wall_s = max(0.0, time.monotonic() - t0)
        slot_valid = False
        slot_violations: list[str] = []
        p_good_model = None
        try:
            slot = parse_compact_slot(resp.text)
            slot_violations = validate_compact_slot(slot)
            slot_valid = len(slot_violations) == 0
            p_good_model = float(slot.p_good)
        except Exception as exc:  # noqa: BLE001
            slot_violations = [f"PARSE:{exc}"]

        mask_meta: dict[str, Any] = {}
        raw_lps = getattr(resp, "token_logprobs", ())
        if raw_lps:
            m = masked_decision_metrics(raw_lps)
            if m.get("decision_tok_idx") is not None:
                mask_meta = {
                    "cd_masked_mass_ub": round(float(m.get("masked_mass_ub") or 0.0), 6),
                    "cd_masked_mass_lb": round(float(m.get("masked_mass_lb") or 0.0), 6),
                    "cd_h_dec_masked": round(float(m.get("h_dec") or 0.0), 6),
                    "cd_c_int_masked": round(float(m.get("c_int") or 0.0), 6),
                }

        meta = {
            "cd_mode": "s1b_slot",
            "cd_grammar": grammar_key,
            "cd_valid": slot_valid,
            "cd_violations": slot_violations,
            "p_good_model": p_good_model,
            "exec_ms": 0.0,
            **mask_meta,
        }
        return NsTrialOutput(resp=resp, wall_total_s=wall_s, meta=meta)

    # Path B: PoT constrained runner (C0/C1/C2/C5/C6/C7)
    stage = str(cfg_raw.get("stage", "constrained_only"))
    backend = str(cfg_raw.get("backend", "llguidance"))
    repair_budget = int(cfg_raw.get("repair_budget", 0))
    free_max = int(cfg_raw.get("free_max_tokens", 384))
    emit_max = int(cfg_raw.get("emit_max_tokens", min(int(getattr(arm, "max_tokens", 900)), 900)))
    dccd_drafts = int(cfg_raw.get("dccd_drafts", 2))
    authoritative = bool(cfg_raw.get("authoritative", True))

    pot_cfg = ConstrainedPOTConfig(
        mode=stage,
        backend=backend,
        grammar_kind=g_kind,
        grammar=g_text if g_kind != "none" else None,
        free_max_tokens=free_max,
        emit_max_tokens=emit_max,
        repair_max_tokens=min(emit_max, 420),
        max_repairs=repair_budget,
        temperature=float(getattr(arm, "temperature", 0.7)),
        top_p=float(getattr(arm, "top_p", 0.8)),
        dccd_drafts=dccd_drafts,
        enable_thinking=bool(getattr(arm, "enable_thinking", False)),
        logprobs=bool(getattr(arm, "logprobs", True)),
        top_logprobs=int(getattr(arm, "top_logprobs", 20)),
    )
    sandbox = _make_sandbox(timeout_s=float(cfg_raw.get("sandbox_timeout_s", 2.0)))
    runner = ConstrainedPOTRunner(client=llm, sandbox=sandbox, config=pot_cfg)
    task_prompt = build_constrained_pot_prompt(base_user_prompt, grammar_constrained=(g_kind == "grammar"))
    res = runner.run(
        instance_id=str(instance.instance_id),
        system_prompt=system_prompt,
        task_prompt=task_prompt,
        namespace=_build_pot_namespace(instance),
        seed=seed,
        deadline_s=float(instance.deadline_s) * float(getattr(arm, "deadline_multiplier", 1.0)),
    )
    wall_s = max(0.0, time.monotonic() - t0)
    raw_text = res.code
    if authoritative and res.valid:
        raw_text = (
            raw_text.rstrip()
            + f"\nP_GOOD: {res.p_good:.4f}\nCONFIDENCE: {res.confidence:.2f}\nDECISION: {res.decision}"
        )
    elif not raw_text:
        raw_text = f"CONFIDENCE: {res.confidence:.2f}\nDECISION: {res.decision}"
    else:
        raw_text = raw_text.rstrip() + f"\nCONFIDENCE: {res.confidence:.2f}\nDECISION: {res.decision}"

    resp_out = TextResponse(
        text=raw_text,
        tokens_in=res.tokens_in,
        tokens_out=res.tokens_out,
        ttft_ms=0.0,
        tpot_ms=(res.wall_ms / max(1, res.tokens_out)),
        wall_s=wall_s,
        finish_reason="stop",
        token_logprobs=(),
    )
    meta = {
        "cd_mode": stage,
        "cd_grammar": grammar_key,
        "cd_valid": res.valid,
        "cd_attempts": res.attempts,
        "cd_failure_kinds": list(res.failure_kinds),
        "p_good_model": round(res.p_good, 6),
        "exec_ms": res.exec_ms,
        "nsym_valid": res.valid,
    }
    return NsTrialOutput(resp=resp_out, wall_total_s=wall_s, meta=meta)


class _ThresholdGate:
    """Frozen threshold RiskGate for online cascade deployment (threshold calibrated offline on val)."""

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)

    def accept(self, score: float) -> bool:
        return float(score) <= self.threshold


def maybe_run_cascade(
    arm: Any,
    instance: Any,
    llm: Any,
    system_prompt: str,
    base_user_prompt: str,
    *,
    seed: int,
) -> NsTrialOutput | None:
    """Online 2-tier conformal cascade (AC-4): S1b_compact_slot -> UtilityRouter -> CFG-S2."""
    cfg_raw = getattr(arm, "cascade", None)
    if not isinstance(cfg_raw, dict):
        return None

    t0 = time.monotonic()
    # Tier 1: S1b compact slot
    t1_prompt = build_compact_prompt(base_user_prompt)
    t1_grammar = str(cfg_raw.get("tier1_grammar", "none"))
    if t1_grammar not in _GRAMMAR_TABLE:
        raise ValueError(f"Unsupported tier1_grammar key: {t1_grammar!r}")
    t1_extra = None
    if t1_grammar != "none":
        gk, gt = _GRAMMAR_TABLE[t1_grammar]
        t1_extra = build_extra_body(ConstrainedDecodingSpec(gk, gt))

    r1 = llm.generate(
        system_prompt=system_prompt,
        user_prompt=t1_prompt,
        max_tokens=int(cfg_raw.get("tier1_max_tokens", 320)),
        temperature=float(getattr(arm, "temperature", 0.7)),
        top_p=float(getattr(arm, "top_p", 0.8)),
        seed=seed,
        enable_thinking=False,
        logprobs=True,
        top_logprobs=int(getattr(arm, "top_logprobs", 20)),
        extra_body=t1_extra,
    )
    t1_s = max(0.0, time.monotonic() - t0)

    # Extract Tier 1 signals (NEVER touch ground truth!)
    dec_m = re.findall(r"DECISION\s*:\s*(accept|reject)", r1.text, re.I)
    t1_dec = dec_m[-1].lower() if dec_m else "reject"
    conf_m = re.findall(r"CONFIDENCE\s*:\s*([01](?:\.\d+)?|\.\d+)", r1.text, re.I)
    c_verb = float(conf_m[-1]) if conf_m else 0.5
    pg_m = re.findall(r"P_GOOD\s*:\s*([01](?:\.\d+)?|\.\d+)", r1.text, re.I)
    p_good_mod = float(pg_m[-1]) if pg_m else 0.5

    c_int = 0.5
    h_dec = 0.693
    if getattr(r1, "token_logprobs", ()):
        lp_recs = parse_token_logprobs(r1.token_logprobs)
        dstats = extract_decision_logprob_stats(lp_recs, t1_dec)
        if dstats.get("c_int") is not None:
            c_int = float(dstats["c_int"])
        if dstats.get("h_decision") is not None:
            h_dec = float(dstats["h_decision"])

    obs = list(instance.observations)
    sigma_h = sum(float(o["sigma_h"]) for o in obs) / max(1, len(obs))
    sigma_d = sum(float(o["sigma_d"]) for o in obs) / max(1, len(obs))
    sig = Tier1Signals(
        p_good=p_good_mod,
        c_int=c_int,
        h_dec=h_dec,
        confidence=c_verb,
        c_verb=c_verb,
        sigma_h=sigma_h,
        sigma_d=sigma_d,
        deadline_s=float(instance.deadline_s) * float(getattr(arm, "deadline_multiplier", 1.0)),
        tier1_tokens=float(r1.tokens_out),
        tier1_seconds=t1_s,
        difficulty=f"D{int(instance.difficulty)}",
        pred_tier2_tokens=float(cfg_raw.get("pred_tier2_tokens", 480.0)),
    )

    score_kind = str(cfg_raw.get("score_kind", "internal_logprob"))
    score_fn: ConformalScore = (
        InternalLogprobScore(use_entropy=True) if score_kind == "internal_logprob" else ConformalScore()
    )
    threshold = float(cfg_raw.get("threshold", 0.05 if score_kind == "internal_logprob" else -0.55))
    gate = _ThresholdGate(threshold)
    cal_t2_samples = cfg_raw.get("cal_t2_samples")
    if isinstance(cal_t2_samples, list) and cal_t2_samples:
        t2_secs = [float(v) for v in cal_t2_samples]
    else:
        base_t2 = float(cfg_raw.get("cal_t2_seconds", 2.8))
        # Non-degenerate empirical residual spread (0.78x..1.28x) when offline val residuals not provided
        t2_secs = [base_t2 * m for m in (0.78, 0.85, 0.90, 0.94, 0.98, 1.02, 1.07, 1.12, 1.19, 1.28)]
    dm = DeadlineModel(
        throughput_tok_s=float(cfg_raw.get("throughput_tok_s", 180.0)),
        overhead_s=0.4,
        delta=float(cfg_raw.get("delta_deadline", 0.10)),
    ).calibrate([(sig, s_val) for s_val in t2_secs])
    platt = PlattModel(
        a=float(cfg_raw.get("platt_a", 1.8)),
        b=float(cfg_raw.get("platt_b", 2.5)),
    )
    router = UtilityRouter(
        score=score_fn,
        conformal=gate,
        deadline_model=dm,
        utility=UtilityConfig(
            p_exec=float(cfg_raw.get("p_exec", 0.95)),
            lambda_token=float(cfg_raw.get("lambda_token", 1e-4)),
        ),
        platt=platt,
        p1_source="platt",
        risk_gate_only=bool(cfg_raw.get("risk_gate_only", True)),
    )
    decision = router.decide(sig, tier1_seconds=t1_s)

    if decision.action != "escalate":
        wall_s = max(0.0, time.monotonic() - t0)
        return NsTrialOutput(
            resp=r1,
            wall_total_s=wall_s,
            meta={
                "cascade_action": decision.action,
                "cascade_reason": decision.reason,
                "cascade_score": round(decision.score, 6),
                "tier_used": 1,
                "p_good_model": round(p_good_mod, 6),
                "exec_ms": 0.0,
            },
        )

    # Tier 2: CFG-constrained PoT with strict Tier-1 fallback on failure, timeout, or exception (AC-4)
    t2_grammar = str(cfg_raw.get("tier2_grammar", "pot_python_lark"))
    if t2_grammar not in _GRAMMAR_TABLE:
        raise ValueError(f"Unsupported tier2_grammar key: {t2_grammar!r}")
    g_kind, g_text = _GRAMMAR_TABLE[t2_grammar]
    pot_cfg = ConstrainedPOTConfig(
        mode="constrained_only",
        backend=str(cfg_raw.get("backend", "llguidance")),
        grammar_kind=g_kind,
        grammar=g_text if g_kind != "none" else None,
        emit_max_tokens=int(cfg_raw.get("tier2_max_tokens", 700)),
        max_repairs=int(cfg_raw.get("tier2_repairs", cfg_raw.get("tier2_repair_budget", 1))),
        temperature=float(getattr(arm, "temperature", 0.7)),
        top_p=float(getattr(arm, "top_p", 0.8)),
        enable_thinking=bool(getattr(arm, "enable_thinking", False)),
        logprobs=True,
    )
    sbx = _make_sandbox(timeout_s=min(2.0, max(0.25, decision.remaining_s)))
    pot_runner = ConstrainedPOTRunner(client=llm, sandbox=sbx, config=pot_cfg)
    t2_prompt = build_constrained_pot_prompt(base_user_prompt, grammar_constrained=(g_kind == "grammar"))
    tier2_error: str | None = None
    res2: Any = None
    try:
        res2 = pot_runner.run(
            instance_id=str(instance.instance_id),
            system_prompt=system_prompt,
            task_prompt=t2_prompt,
            namespace=_build_pot_namespace(instance),
            seed=seed + 50,
            deadline_s=decision.remaining_s,
        )
    except Exception as exc:  # noqa: BLE001
        tier2_error = f"{type(exc).__name__}: {exc}"

    wall_s = max(0.0, time.monotonic() - t0)
    on_time_t2 = wall_s <= sig.deadline_s

    if res2 is not None and res2.valid and on_time_t2:
        final_text = (
            res2.code.rstrip()
            + f"\nP_GOOD: {res2.p_good:.4f}\nCONFIDENCE: {res2.confidence:.2f}\nDECISION: {res2.decision}"
        )
        tier_used = 2
        pg_final = res2.p_good
        out_lps: tuple[dict[str, Any], ...] = ()  # Never attribute Tier-1 logprobs to Tier-2 decision
    else:
        # Clean fallback to Tier-1 answer (never worse than S1b!)
        final_text = r1.text
        tier_used = 1
        pg_final = p_good_mod
        out_lps = tuple(getattr(r1, "token_logprobs", ()))

    resp_comb = TextResponse(
        text=final_text,
        tokens_in=r1.tokens_in + (res2.tokens_in if res2 is not None else 0),
        tokens_out=r1.tokens_out + (res2.tokens_out if res2 is not None else 0),
        ttft_ms=r1.ttft_ms,
        tpot_ms=r1.tpot_ms,
        wall_s=wall_s,
        finish_reason="stop",
        token_logprobs=out_lps,
    )
    meta_out: dict[str, Any] = {
        "cascade_action": decision.action,
        "cascade_reason": decision.reason,
        "cascade_score": round(decision.score, 6),
        "tier_used": tier_used,
        "tier2_valid": bool(res2 is not None and res2.valid),
        "p_good_model": round(pg_final, 6),
        "exec_ms": res2.exec_ms if res2 is not None else 0.0,
    }
    if tier2_error is not None:
        meta_out["tier2_error"] = tier2_error
    return NsTrialOutput(resp=resp_comb, wall_total_s=wall_s, meta=meta_out)
