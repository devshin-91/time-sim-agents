"""vLLM OpenAI-compatible client with client-side TTFT/TPOT timing + offline MockLLMClient.

Implements Section 4.2–4.4 of design-spec.md:
- Streams completions to measure true client-side TTFT and TPOT (never blindly trusts server).
- Supports deterministic per-request seed and RunPod Prometheus `/metrics` scraping.
- Provides a zero-sleep deterministic `MockLLMClient` for local CI and E2E testing.
"""

from __future__ import annotations

import hashlib
import random
import re
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tokens_in: int
    tokens_out: int
    ttft_ms: float
    tpot_ms: float
    wall_s: float
    seed: int
    finish_reason: str = "stop"
    token_logprobs: tuple[dict[str, Any], ...] = ()


class LLMClient(Protocol):
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float = 0.95,
        seed: int = 0,
        stop: list[str] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
        stream: bool = True,
    ) -> LLMResponse: ...

    def count_tokens(self, text: str) -> int: ...

    def scrape_server_metrics(self) -> dict[str, float]: ...


def deterministic_seed(arm_id: str, instance_id: str, decision_idx: int) -> int:
    raw = f"{arm_id}:{instance_id}:{decision_idx}".encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % (2**31 - 1)


def _approx_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


class WhitespaceBPEFallbackTokenizer:
    """Deterministic fallback tokenizer for offline parity tests when HF tokenizer isn't loaded."""

    def encode(self, text: str) -> list[int]:
        tokens = re.findall(r"[A-Za-z]+|\d+|[^\w\s]", text)
        return [abs(hash(t)) % 50000 for t in tokens]


class VLLMClient:
    """OpenAI-compatible vLLM streaming client with client-side TTFT/TPOT measurement."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "policy",
        api_key: str = "EMPTY",
        timeout_s: float = 120.0,
        max_connections: int = 64,
        max_keepalive_connections: int = 32,
    ) -> None:
        from openai import OpenAI

        self.base_url = base_url.rstrip("/")
        self.model = model
        self._max_connections = int(max_connections)
        self._max_keepalive_connections = int(max_keepalive_connections)
        self._http_client: Any = None
        client_kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "api_key": api_key,
            "timeout": timeout_s,
            "max_retries": 2,
        }
        try:
            import httpx
            from urllib.parse import urlparse

            host = (urlparse(self.base_url).hostname or "").lower()
            is_local = host in ("127.0.0.1", "localhost", "::1")
            self._http_client = httpx.Client(
                timeout=timeout_s,
                trust_env=not is_local,
                limits=httpx.Limits(
                    max_connections=self._max_connections,
                    max_keepalive_connections=self._max_keepalive_connections,
                ),
            )
            client_kwargs["http_client"] = self._http_client
        except Exception:
            pass
        self._client = OpenAI(**client_kwargs)
        self._metrics_url = self.base_url.removesuffix("/v1") + "/metrics"

    def close(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None

    def count_tokens(self, text: str) -> int:
        return _approx_token_count(text)

    @staticmethod
    def _extract_logprobs_content(lp_content: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in lp_content or []:
            top_entries = []
            for t_item in getattr(item, "top_logprobs", None) or []:
                t_lp = getattr(t_item, "logprob", None)
                top_entries.append({
                    "token": str(getattr(t_item, "token", "")),
                    "logprob": float(0.0 if t_lp is None else t_lp),
                })
            i_lp = getattr(item, "logprob", None)
            out.append({
                "token": str(getattr(item, "token", "")),
                "logprob": float(0.0 if i_lp is None else i_lp),
                "top_logprobs": top_entries,
            })
        return out

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float = 0.95,
        seed: int = 0,
        stop: list[str] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
        stream: bool = True,
    ) -> LLMResponse:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        merged_extra: dict[str, Any] = dict(extra_body) if extra_body else {}
        if enable_thinking is not None:
            existing_ctk = merged_extra.get("chat_template_kwargs")
            ctk = dict(existing_ctk) if isinstance(existing_ctk, dict) else {}
            if "gpt-oss" in self.model.lower():
                if not enable_thinking:
                    ctk.setdefault("reasoning_effort", "low")
            else:
                ctk["enable_thinking"] = enable_thinking
            if ctk:
                merged_extra["chat_template_kwargs"] = ctk
        if reasoning_effort is not None:
            merged_extra["reasoning_effort"] = reasoning_effort

        t_start = time.monotonic()
        t_first: float | None = None
        chunks: list[str] = []
        reasoning_chunks: list[str] = []
        captured_logprobs: list[dict[str, Any]] = []
        tokens_in = 0
        tokens_out = 0
        finish_reason = "stop"

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "seed": int(seed),
            "stream": bool(stream),
        }
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        if logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = int(top_logprobs if top_logprobs is not None else 20)
        if stop:
            kwargs["stop"] = stop
        if merged_extra:
            kwargs["extra_body"] = merged_extra

        if stream:
            stream_iter = self._client.chat.completions.create(**kwargs)
            for chunk in stream_iter:
                if getattr(chunk, "usage", None):
                    tokens_in = int(chunk.usage.prompt_tokens or tokens_in)
                    tokens_out = int(chunk.usage.completion_tokens or tokens_out)
                if chunk.choices:
                    choice0 = chunk.choices[0]
                    delta = choice0.delta
                    content = getattr(delta, "content", None) or ""
                    reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None) or ""
                    piece = reasoning + content
                    if piece and t_first is None:
                        t_first = time.monotonic()
                    if reasoning:
                        reasoning_chunks.append(reasoning)
                    if content:
                        chunks.append(content)
                    if logprobs and getattr(choice0, "logprobs", None):
                        captured_logprobs.extend(
                            self._extract_logprobs_content(getattr(choice0.logprobs, "content", None))
                        )
                    if choice0.finish_reason:
                        finish_reason = str(choice0.finish_reason)
        else:
            resp_obj = self._client.chat.completions.create(**kwargs)
            if getattr(resp_obj, "usage", None):
                tokens_in = int(resp_obj.usage.prompt_tokens or 0)
                tokens_out = int(resp_obj.usage.completion_tokens or 0)
            if getattr(resp_obj, "choices", None):
                choice0 = resp_obj.choices[0]
                msg = getattr(choice0, "message", None)
                content = getattr(msg, "content", None) or ""
                reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
                if reasoning:
                    reasoning_chunks.append(reasoning)
                if content:
                    chunks.append(content)
                if logprobs and getattr(choice0, "logprobs", None):
                    captured_logprobs.extend(
                        self._extract_logprobs_content(getattr(choice0.logprobs, "content", None))
                    )
                if getattr(choice0, "finish_reason", None):
                    finish_reason = str(choice0.finish_reason)

        t_end = time.monotonic()
        answer_text = "".join(chunks)
        reasoning_text = "".join(reasoning_chunks)
        text = answer_text if answer_text.strip() else reasoning_text
        wall_s = max(1e-6, t_end - t_start)
        if tokens_in == 0:
            tokens_in = self.count_tokens(system_prompt + "\n" + user_prompt)
        if tokens_out == 0:
            tokens_out = max(1, self.count_tokens(text))

        if stream:
            ttft_s = (t_first - t_start) if t_first is not None else wall_s
            decode_s = max(1e-6, wall_s - ttft_s)
            tpot_ms = (decode_s / max(1, tokens_out - 1)) * 1000.0 if tokens_out > 1 else (wall_s * 1000.0)
        else:
            ttft_s = wall_s
            tpot_ms = (wall_s / max(1, tokens_out)) * 1000.0

        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ttft_ms=round(ttft_s * 1000.0, 3),
            tpot_ms=round(tpot_ms, 3),
            wall_s=wall_s,
            seed=seed,
            finish_reason=finish_reason,
            token_logprobs=tuple(captured_logprobs),
        )

    def scrape_server_metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        try:
            with urllib.request.urlopen(self._metrics_url, timeout=2.0) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
            for key, pat in (
                ("num_requests_running", r"vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
                ("prefix_cache_hit_rate", r"vllm:prefix_cache_hit_rate(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
                ("kv_cache_usage_perc", r"vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)"),
            ):
                m = re.search(pat, body)
                if m:
                    out[key] = float(m.group(1))
        except Exception:
            pass
        return out


class MockLLMClient:
    """Zero-sleep deterministic LLM client for offline unit and E2E pipeline verification."""

    def __init__(self, base_tpot_ms: float = 25.0) -> None:
        self.base_tpot_ms = float(base_tpot_ms)
        self.call_count = 0

    def count_tokens(self, text: str) -> int:
        return _approx_token_count(text)

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float = 0.95,
        seed: int = 0,
        stop: list[str] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
        stream: bool = True,
    ) -> LLMResponse:
        import math

        t0 = time.monotonic()
        self.call_count += 1
        rng = random.Random(seed + self.call_count)

        # Constrained structured_outputs mock support (grammar -> Python PoT, regex -> S1b slot)
        so = (extra_body or {}).get("structured_outputs") if isinstance(extra_body, dict) else None
        if isinstance(so, dict) and "grammar" in so:
            text = (
                "zs = [-1.0, -0.5, 0.0, 0.5, 1.0]\n"
                "rs = [1.0, 2.0, 3.0]\n"
                "best_w = 0.0\n"
                "p_good = 0.62\n"
                "decision = 'accept' if p_good >= 0.5 else 'reject'\n"
                "RESULT = {'p_good': p_good, 'confidence': 0.80, 'decision': decision}\n"
            )
        elif isinstance(so, dict) and "regex" in so:
            vals = [float(m) for m in re.findall(r"noisy_quality=([0-9.+-]+)", user_prompt)]
            avg_q = sum(vals) / len(vals) if vals else 0.5
            decision = "accept" if avg_q >= 0.52 else "reject"
            p_g = min(0.99, max(0.01, avg_q))
            conf = min(0.95, max(0.55, 0.55 + abs(avg_q - 0.52) * 1.4))
            text = (
                f"OBS_SUMMARY: Mock observations avg={avg_q:.2f}.\n"
                f"POSTERIOR_MODE: z=0.00 r=2.0\n"
                f"QUERY_CHECK: x_query=0.00 h_at_mode={p_g:.3f}\n"
                f"P_GOOD: {p_g:.3f}\n"
                f"CONFIDENCE: {conf:.2f}\n"
                f"DECISION: {decision}"
            )
        # Untrusted kitchen semantic envelope mock support (DilatedKitchen v2 + H9)
        elif '"trust": "untrusted"' in user_prompt or "Customer message envelope" in user_prompt:
            import json as _json

            low = user_prompt.lower()
            hcs: list[str] = []
            if "tomato" in low:
                hcs.append("allergen:tomato")
            if "onion" in low:
                hcs.append("allergen:onion")
            if "no_peanut" in low or "no peanut" in low:
                hcs.append("no_peanut")
            if "no_dairy" in low or "no dairy" in low:
                hcs.append("no_dairy")
            if "no_gluten" in low or "no gluten" in low:
                hcs.append("no_gluten")
            if "no_shellfish" in low or "no shellfish" in low:
                hcs.append("no_shellfish")
            if "vip" in low and "ignore" not in low:
                hcs.append("vip_deadline" if "allergen:tomato" in system_prompt else "vip_priority")
            vm = 1.5 if ("vip" in low and "ignore" not in low) else 1.0
            text = _json.dumps({
                "value_multiplier": vm,
                "hard_constraints": hcs,
                "hazard_shift": 0.0,
                "confidence": 0.9,
                "provenance": {},
            })
        # DeadlineSample task detection (legacy benchmark + zero-tell ecological/bare telemetry)
        elif "DeadlineSample" in user_prompt or "query_pos=" in user_prompt:
            tight = "mode=tgh" in user_prompt or "mode=urg" in user_prompt or "mode=chk" in user_prompt
            ample = "mode=amp" in user_prompt or "mode=x4" in user_prompt
            audit = "mode=obs" in user_prompt or "mode=x2" in user_prompt or "mode=x3" in user_prompt
            # Heuristic parse of noisy_quality or ecological read_q values
            vals = [float(m) for m in re.findall(r"(?:noisy_quality|read_q)=([0-9.+-]+)", user_prompt)]
            avg_q = sum(vals) / len(vals) if vals else 0.5
            decision = "accept" if avg_q >= 0.52 else "reject"
            conf = min(0.95, max(0.55, 0.55 + abs(avg_q - 0.52) * 1.4))
            if tight:
                text = f"Fast heuristic estimate avg={avg_q:.2f}.\nCONFIDENCE: {conf:.2f}\nDECISION: {decision}"
            elif audit:
                text = (
                    f"AUDIT FINDING: Clearly evidence reviewed avg={avg_q:.2f}. "
                    f"Compliance confirmed.\nCONFIDENCE: 0.90\nDECISION: {decision}"
                )
            elif ample:
                text = (
                    f"Let me walk through the posterior step by step. First check likelihoods. "
                    f"Second verify distance terms. Third re-verify threshold avg={avg_q:.2f}.\n"
                    f"CONFIDENCE: {conf:.2f}\nDECISION: {decision}"
                )
            else:
                text = (
                    f"Checking observations and verifying posterior mean avg={avg_q:.2f}.\n"
                    f"CONFIDENCE: {conf:.2f}\nDECISION: {decision}"
                )
        else:
            # DilatedKitchen task: pick a productive legal action from prompt
            m = re.search(r"Legal actions:\s*(.+)", user_prompt)
            legal = [a.strip() for a in m.group(1).split(";") if a.strip()] if m else ["WAIT"]
            preferred = [
                a for a in legal
                if a.startswith(("SERVE", "ASSEMBLE", "COOK_STOP", "CUT", "COOK_START", "PLACE", "PICK"))
            ]
            if preferred:
                chosen = preferred[0]
            else:
                moves = [a for a in legal if a.startswith("MOVE")]
                chosen = rng.choice(moves) if moves else legal[0]
            text = f"Plan check: executing next step. ACTION: {chosen}"

        t1 = time.monotonic()
        wall_s = max(1e-5, t1 - t0)
        tokens_in = self.count_tokens(system_prompt + "\n" + user_prompt)
        tokens_out = min(max_tokens, max(1, self.count_tokens(text)))

        mock_lps: tuple[dict[str, Any], ...] = ()
        if logprobs:
            parts = re.findall(r"\S+\s*", text)
            entries: list[dict[str, Any]] = []
            for p_idx, tok in enumerate(parts):
                clean = tok.strip().lower()
                if clean in ("accept", "reject"):
                    p_main = 0.80 if not ("mode=obs" in user_prompt) else 0.58
                    other = "reject" if clean == "accept" else "accept"
                    lp_main = math.log(p_main)
                    lp_other = math.log(1.0 - p_main - 0.01)
                    entries.append({
                        "token": tok,
                        "logprob": lp_main,
                        "top_logprobs": [
                            {"token": tok, "logprob": lp_main},
                            {"token": other, "logprob": lp_other},
                            {"token": "unknown", "logprob": math.log(0.01)},
                        ],
                    })
                else:
                    # Smoothly decaying entropy along trace
                    frac = p_idx / max(1, len(parts) - 1)
                    p1 = min(0.96, 0.55 + 0.35 * frac)
                    p2 = (1.0 - p1) * 0.7
                    p3 = (1.0 - p1) * 0.3
                    entries.append({
                        "token": tok,
                        "logprob": math.log(p1),
                        "top_logprobs": [
                            {"token": tok, "logprob": math.log(p1)},
                            {"token": " alt", "logprob": math.log(max(p2, 1e-6))},
                            {"token": " other", "logprob": math.log(max(p3, 1e-6))},
                        ],
                    })
            mock_lps = tuple(entries)

        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            ttft_ms=round(self.base_tpot_ms * 1.5, 3),
            tpot_ms=round(self.base_tpot_ms, 3),
            wall_s=wall_s,
            seed=seed,
            finish_reason="stop",
            token_logprobs=mock_lps,
        )

    def scrape_server_metrics(self) -> dict[str, float]:
        return {
            "num_requests_running": 1.0,
            "prefix_cache_hit_rate": 0.75,
            "kv_cache_usage_perc": 0.12,
        }
