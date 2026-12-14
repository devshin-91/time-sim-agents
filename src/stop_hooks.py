"""Axis B: Optimal-stopping & Forced-Budget (`s1`-style) control hooks.

Provides:
- `StopHook` protocol (`on_token`, `on_finish`, `summary`).
- `ForcedBudget`: enforces a matched output token budget `B` (injects wait cue
  if model attempts to stop early; forces final CONFIDENCE/DECISION prompt at `B`).
- `EntropyStop`: stops when EMA token entropy stays below `tau` for `patience` steps.
- `MarginStop`: stops when decision log-odds margin stays above `threshold`.
- `BayesOracle`: consults an exact 42-state posterior value function.
- `generate_with_forced_budget`: practical OpenAI-compatible vLLM runner that
  separates token-quantity mediation (`NIE`) from direct framing effects (`NDE`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from src.vllm_client import LLMClient, LLMResponse


class Kind(str, Enum):
    CONTINUE = "continue"
    STOP = "stop"
    INJECT = "inject"


@dataclass(frozen=True)
class Action:
    kind: Kind
    text: str = ""


CONTINUE = Action(Kind.CONTINUE)
STOP = Action(Kind.STOP)


@dataclass
class TokenContext:
    step: int
    token: str
    logprob: float
    entropy: float
    tail_mass: float
    h_ema: float
    clock: float
    margin: float | None = None
    state: dict[str, Any] = field(default_factory=dict)


class StopHook(Protocol):
    name: str

    def on_token(self, ctx: TokenContext) -> Action: ...

    def on_finish(self, ctx: TokenContext) -> Action: ...

    def summary(self) -> dict[str, Any]: ...


class ForcedBudget:
    """s1-style wait/stop budget forcing to hold token quantity constant across arms."""

    name = "forced_budget"

    def __init__(
        self,
        budget: int,
        *,
        wait_text: str = "\nWait, let me verify the numbers once more before deciding.\n",
        force_text: str = "\n\nNow output ONLY the final two lines:\nCONFIDENCE: <0.00-1.00>\nDECISION: accept|reject\n",
        mode: str = "wait_then_answer",
    ) -> None:
        self.budget = int(budget)
        self.wait_text = wait_text
        self.force_text = force_text
        self.mode = mode
        self.n_wait = 0

    def on_token(self, ctx: TokenContext) -> Action:
        if ctx.step >= self.budget:
            return Action(Kind.STOP, self.force_text)
        return CONTINUE

    def on_finish(self, ctx: TokenContext) -> Action:
        if self.mode == "wait_then_answer" and ctx.step < self.budget and ctx.state.get("attempted_finish"):
            self.n_wait += 1
            return Action(Kind.INJECT, self.wait_text)
        return CONTINUE

    def summary(self) -> dict[str, Any]:
        return {"hook": self.name, "budget": self.budget, "n_wait": self.n_wait}


class EntropyStop:
    """Stop once EMA token entropy stays below `tau` for `patience` consecutive tokens."""

    name = "entropy_stop"

    def __init__(
        self,
        tau: float = 0.8,
        *,
        patience: int = 8,
        min_tokens: int = 64,
        max_tokens: int = 1024,
    ) -> None:
        self.tau = float(tau)
        self.patience = int(patience)
        self.min_tokens = int(min_tokens)
        self.max_tokens = int(max_tokens)
        self.below = 0
        self.stopped_at: int | None = None

    def on_token(self, ctx: TokenContext) -> Action:
        if ctx.step >= self.min_tokens and ctx.h_ema < self.tau:
            self.below += 1
        else:
            self.below = 0
        if ctx.step >= self.min_tokens and self.below >= self.patience:
            self.stopped_at = ctx.step
            return STOP
        if ctx.step >= self.max_tokens:
            self.stopped_at = ctx.step
            return STOP
        return CONTINUE

    def on_finish(self, ctx: TokenContext) -> Action:
        return CONTINUE

    def summary(self) -> dict[str, Any]:
        return {"hook": self.name, "tau": self.tau, "stopped_at": self.stopped_at}


class MarginStop:
    """Stop once |log P(accept) - log P(reject)| exceeds `threshold` for `patience` checks."""

    name = "margin_stop"

    def __init__(self, threshold: float = 4.0, *, patience: int = 4, min_tokens: int = 32) -> None:
        self.threshold = float(threshold)
        self.patience = int(patience)
        self.min_tokens = int(min_tokens)
        self.ok = 0
        self.stopped_at: int | None = None

    def on_token(self, ctx: TokenContext) -> Action:
        if ctx.step < self.min_tokens:
            return CONTINUE
        if ctx.margin is not None and abs(ctx.margin) >= self.threshold:
            self.ok += 1
        else:
            self.ok = 0
        if self.ok >= self.patience:
            self.stopped_at = ctx.step
            return STOP
        return CONTINUE

    def on_finish(self, ctx: TokenContext) -> Action:
        return CONTINUE

    def summary(self) -> dict[str, Any]:
        return {"hook": self.name, "threshold": self.threshold, "stopped_at": self.stopped_at}


class BayesOracle:
    """Exact optimal-stopping oracle consulting a 42-state posterior value function."""

    name = "bayes_oracle"

    def __init__(self, value_fn: Any, cost_per_token: float = 0.0005) -> None:
        self.value_fn = value_fn
        self.c = float(cost_per_token)
        self.stopped_at: int | None = None

    def on_token(self, ctx: TokenContext) -> Action:
        belief = ctx.state.get("belief")
        if belief is None:
            return CONTINUE
        stop_v = float(self.value_fn.stop_value(belief))
        cont_v = -self.c + float(self.value_fn.expect_next(belief))
        if stop_v >= cont_v:
            self.stopped_at = ctx.step
            return STOP
        return CONTINUE

    def on_finish(self, ctx: TokenContext) -> Action:
        return CONTINUE

    def summary(self) -> dict[str, Any]:
        return {"hook": self.name, "cost": self.c, "stopped_at": self.stopped_at}


def generate_with_forced_budget(
    llm: LLMClient,
    *,
    system_prompt: str,
    user_prompt: str,
    budget_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    enable_thinking: bool | None = False,
    reasoning_effort: str | None = None,
    logprobs: bool = True,
    top_logprobs: int = 20,
    max_waits: int = 2,
) -> tuple[LLMResponse, dict[str, Any]]:
    """Practical 2-stage forced-budget generation over an OpenAI-compatible vLLM server.

    Stage 1 (Deliberation up to `budget_tokens`):
      - Generates reasoning capped at `budget_tokens`. If the model stops early (< 80% of budget)
        before reaching the budget, injects a wait/re-check cue up to `max_waits` times so the
        deliberation stays close to the target budget `B`.
    Stage 2 (Clean Finalization, <= 48 tokens):
      - If Stage 1 ended by length cap (no `DECISION:` yet), issues a short finalization call
        asking strictly for `CONFIDENCE:` and `DECISION:` so `parse_ok` stays 100% clean.
    """
    budget = max(64, int(budget_tokens))
    delib_prompt = (
        user_prompt
        + f"\n[BUDGET CONSTRAINT] Spend approximately {budget} tokens reasoning before finalizing."
    )
    accum_text = ""
    accum_tok_in = 0
    accum_tok_out = 0
    accum_wall = 0.0
    accum_logprobs: list[dict[str, Any]] = []
    ttft_first = 0.0
    tpot_weighted = 0.0
    n_waits = 0
    finish_reason = "stop"

    remaining = budget
    for attempt in range(max_waits + 1):
        prompt_now = (
            delib_prompt
            if not accum_text
            else f"{delib_prompt}\n\nPrevious draft reasoning:\n{accum_text}\nWait — re-check your posterior arithmetic and continue carefully."
        )
        r = llm.generate(
            system_prompt=system_prompt,
            user_prompt=prompt_now,
            max_tokens=max(32, remaining),
            temperature=temperature,
            top_p=top_p,
            seed=seed + attempt * 997,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
        )
        if attempt == 0:
            ttft_first = r.ttft_ms
        accum_text = (accum_text + "\n" + r.text).strip() if accum_text else r.text
        accum_tok_in += r.tokens_in
        accum_tok_out += r.tokens_out
        accum_wall += r.wall_s
        tpot_weighted += r.tpot_ms * max(1, r.tokens_out)
        accum_logprobs.extend(r.token_logprobs)
        finish_reason = r.finish_reason
        remaining = budget - accum_tok_out
        if remaining <= int(0.15 * budget) or attempt == max_waits:
            break
        n_waits += 1

    # Stage 2: ensure clean CONFIDENCE + DECISION emission if truncated at budget cap
    forced_final = False
    if "DECISION:" not in accum_text.upper():
        forced_final = True
        fin_prompt = (
            f"{user_prompt}\n\nReasoning so far (budget reached):\n{accum_text}\n\n"
            "Budget reached. Output ONLY the final two lines:\n"
            "CONFIDENCE: <float 0.00-1.00>\nDECISION: accept  (or DECISION: reject)"
        )
        rf = llm.generate(
            system_prompt=system_prompt,
            user_prompt=fin_prompt,
            max_tokens=48,
            temperature=0.0,
            top_p=1.0,
            seed=seed + 7919,
            enable_thinking=False,
            reasoning_effort=None,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
        )
        accum_text = accum_text + "\n" + rf.text
        accum_tok_in += rf.tokens_in
        accum_tok_out += rf.tokens_out
        accum_wall += rf.wall_s
        tpot_weighted += rf.tpot_ms * max(1, rf.tokens_out)
        accum_logprobs.extend(rf.token_logprobs)
        finish_reason = rf.finish_reason

    mean_tpot = tpot_weighted / max(1, accum_tok_out)
    combined = LLMResponse(
        text=accum_text,
        tokens_in=accum_tok_in,
        tokens_out=accum_tok_out,
        ttft_ms=round(ttft_first, 3),
        tpot_ms=round(mean_tpot, 3),
        wall_s=accum_wall,
        seed=seed,
        finish_reason=finish_reason,
        token_logprobs=tuple(accum_logprobs),
    )
    meta = {
        "forced_budget_target": budget,
        "forced_budget_waits": n_waits,
        "forced_budget_finalized": forced_final,
        "overshoot_ratio": round(accum_tok_out / max(1, budget), 4),
    }
    return combined, meta
