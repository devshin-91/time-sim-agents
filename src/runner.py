"""Experiment runner CLI: calibrate | run | validate | aggregate (design-spec.md Section 6.4).

Enforces all mandatory anti-confounder guards without any bypass flag:
- Strict sequential execution via `exclusive_gpu()`.
- Runtime `forbid_artificial_delay()` hook blocking sleep()/asyncio.sleep().
- Pre/post TPOT calibration stability check (`assert_tpot_stable`, <=10% drift).
- Atomic 13-key `status.json` updates for minimal-token remote RunPod monitoring.
- `validate` subcommand executing the Section 2.8 anti-fake-experiment checklist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.agents import Budget, OnlineReActAgent, ReflexReflectAgent, SimulatingAgent
from src.control_agents import ControlArmConfig, ControlKitchenAgent
from src.clock import ClockStyle, DilatedClock, Ledger, WallClock
from src.deadline_sample import DeadlineSampleInstance, evaluate_decision
from src.env import DilatedKitchen, KitchenInstance, load_instances_json
from src.grader import grade_kitchen_episode
from src.guard import (
    ServerDriftViolation,
    assert_tpot_stable,
    exclusive_gpu,
    forbid_artificial_delay,
    static_scan_forbidden_delays,
)
from src.logging_schema import EventLogger, StatusWriter
from src.metrics import anytime_index, separate_summary_overprediction, sigma_hat
from src.vllm_client import LLMClient, MockLLMClient, VLLMClient


@dataclass(frozen=True)
class ArmConfig:
    arm_id: str
    track: str
    agent: str
    env: str = "dilated_kitchen"
    sim_speed: float = 1.0
    rollout: str = "none"
    wm_fidelity: str = "code"
    clock_style: ClockStyle = ClockStyle.NONE
    token_fraction: float = 1.0
    max_tokens_per_call: int = 512
    wall_budget_s: float = 60.0
    temperature: float = 0.7
    top_p: float = 0.95
    decide_ahead: bool = False
    deadline_multiplier: float = 1.0
    forced_exact_tokens: bool = False
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    control: dict[str, Any] | None = None

    @staticmethod
    def from_dict(d: dict[str, Any], defaults: dict[str, Any]) -> "ArmConfig":
        merged = {**defaults, **d}
        ctrl = merged.get("control")
        return ArmConfig(
            arm_id=str(merged["id"]),
            track=str(merged["track"]),
            agent=str(merged["agent"]),
            env=str(merged.get("env", "dilated_kitchen" if merged["track"] == "A" else "deadline_sample")),
            sim_speed=float(merged.get("sim_speed", 1.0)),
            rollout=str(merged.get("rollout", "none")),
            wm_fidelity=str(merged.get("wm_fidelity", "code")),
            clock_style=ClockStyle(merged.get("clock_style", "none")),
            token_fraction=float(merged.get("token_fraction", 1.0)),
            max_tokens_per_call=int(merged.get("max_tokens_per_call", 512)),
            wall_budget_s=float(merged.get("wall_budget_s", 60.0)),
            temperature=float(merged.get("temperature", 0.7)),
            top_p=float(merged.get("top_p", 0.95)),
            decide_ahead=bool(merged.get("decide_ahead", False)),
            deadline_multiplier=float(merged.get("deadline_multiplier", 1.0)),
            forced_exact_tokens=bool(merged.get("forced_exact_tokens", False)),
            enable_thinking=merged.get("enable_thinking"),
            reasoning_effort=merged.get("reasoning_effort"),
            control=dict(ctrl) if isinstance(ctrl, dict) else None,
        )


@dataclass
class EpisodeResult:
    instance_id: str
    episode_id: str
    executed_utility: float
    normalized_score: float
    anytime_idx: float
    tokens_in: int
    tokens_out: int
    wall_s: float
    sim_steps: int
    sigma_hat: float
    latent_failure_rate: float = 0.0
    verify_count: int = 0
    early_stop: bool = False
    strategy_type: str = ""
    on_time: bool = True
    accurate: bool | None = None
    regret: float | None = None
    served_count: int = 0
    expired_count: int = 0
    burnt_count: int = 0
    shield_preempts: int = 0
    shadow_would_be_preempts: int = 0


@dataclass
class RunResult:
    run_id: str
    arm: dict[str, Any]
    episodes: list[dict[str, Any]]
    sigma_hat: float
    tokens_in_total: int
    tokens_out_total: int
    wall_total_s: float
    tpot_p50: float
    tpot_p95: float
    score_mean: float
    executed_utility_mean: float
    anytime_index_mean: float
    valid: bool
    invalid_reason: str | None = None


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[idx])


def _load_deadline_sample_instances(path: str | Path) -> list[DeadlineSampleInstance]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [DeadlineSampleInstance.from_dict(x) for x in raw]


class Runner:
    """Sequential single-GPU experiment orchestrator."""

    def __init__(
        self,
        llm: LLMClient,
        out_root: str | Path,
        lock_path: str | None = None,
        max_steps_per_episode: int = 40,
    ) -> None:
        self.llm = llm
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.lock_path = lock_path
        self.max_steps_per_episode = max_steps_per_episode

    def calibrate(self, warmup: int = 3, trials: int = 5) -> dict[str, float]:
        prompt = "Summarize the key principles of deterministic scheduling in two concise paragraphs."
        for i in range(warmup):
            self.llm.generate(
                system_prompt="You are a calibration probe.",
                user_prompt=prompt,
                max_tokens=128,
                temperature=0.0,
                seed=100 + i,
            )

        tpots: list[float] = []
        ttfts: list[float] = []
        tok_rates: list[float] = []
        for i in range(trials):
            resp = self.llm.generate(
                system_prompt="You are a calibration probe.",
                user_prompt=prompt,
                max_tokens=256,
                temperature=0.0,
                seed=200 + i,
            )
            tpots.append(resp.tpot_ms)
            ttfts.append(resp.ttft_ms)
            tok_rates.append(resp.tokens_out / max(resp.wall_s, 1e-6))

        return {
            "tpot_p50": round(_percentile(tpots, 50), 3),
            "tpot_p95": round(_percentile(tpots, 95), 3),
            "ttft_p50": round(_percentile(ttfts, 50), 3),
            "tok_per_s": round(statistics.mean(tok_rates), 2) if tok_rates else 0.0,
            "trials": trials,
        }

    def _build_agent(self, arm: ArmConfig) -> Any:
        if arm.agent == "realtime_control":
            cdict = arm.control or {}
            ctrl_cfg = ControlArmConfig(
                shield=bool(cdict.get("shield", True)),
                adaptive_chunk=bool(cdict.get("adaptive_chunk", True)),
                edf_async=bool(cdict.get("edf_async", True)),
                shadow_shield=bool(cdict.get("shadow_shield", False)),
                llm=bool(cdict.get("llm", True)),
                shuffled_llm=bool(cdict.get("shuffled_llm", False)),
                frozen_llm=bool(cdict.get("frozen_llm", False)),
                oracle_clairvoyant=bool(cdict.get("oracle_clairvoyant", False)),
                fixed_chunk_steps=int(cdict.get("fixed_chunk_steps", 5)),
                replan_cooldown_s=float(cdict.get("replan_cooldown_s", 2.0)),
            )
            return ControlKitchenAgent(
                arm_id=arm.arm_id,
                llm=self.llm,
                control_cfg=ctrl_cfg,
                sim_speed=arm.sim_speed,
                clock_style=arm.clock_style,
                max_tokens_per_call=arm.max_tokens_per_call,
                temperature=arm.temperature,
                top_p=arm.top_p,
                enable_thinking=bool(arm.enable_thinking) if arm.enable_thinking is not None else False,
            )
        if arm.agent == "online_react":
            return OnlineReActAgent(
                arm_id=arm.arm_id,
                llm=self.llm,
                clock_style=arm.clock_style,
                max_tokens_per_call=arm.max_tokens_per_call,
                temperature=arm.temperature,
                top_p=arm.top_p,
                forced_exact_tokens=arm.forced_exact_tokens,
                enable_thinking=arm.enable_thinking,
                reasoning_effort=arm.reasoning_effort,
            )
        if arm.agent == "reflex_reflect":
            return ReflexReflectAgent(
                arm_id=arm.arm_id,
                llm=self.llm,
                wm_fidelity=arm.wm_fidelity,
                clock_style=arm.clock_style,
                max_tokens_per_call=arm.max_tokens_per_call,
                temperature=arm.temperature,
                top_p=arm.top_p,
                enable_thinking=arm.enable_thinking,
                reasoning_effort=arm.reasoning_effort,
            )
        return SimulatingAgent(
            arm_id=arm.arm_id,
            llm=self.llm,
            sim_speed=arm.sim_speed,
            rollout_policy=arm.rollout,
            wm_fidelity=arm.wm_fidelity,
            clock_style=arm.clock_style,
            max_tokens_per_call=arm.max_tokens_per_call,
            temperature=arm.temperature,
            top_p=arm.top_p,
            decide_ahead=arm.decide_ahead,
            enable_thinking=arm.enable_thinking,
            reasoning_effort=arm.reasoning_effort,
        )

    def run_arm(
        self,
        arm: ArmConfig,
        instances: list[Any],
        seed: int = 0,
    ) -> RunResult:
        run_id = f"{arm.track}_{arm.arm_id}_s{seed}"
        run_dir = self.out_root / run_id
        metrics_dir = run_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)

        # Save frozen config snapshot
        snapshot = {
            "run_id": run_id,
            "arm": asdict(arm),
            "seed": seed,
            "n_instances": len(instances),
            "config_hash": hashlib.sha256(json.dumps(asdict(arm), sort_keys=True, default=str).encode()).hexdigest()[:16],
        }
        (run_dir / "config_snapshot.json").write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")

        logger = EventLogger(run_dir / "events.jsonl", run_id=run_id, arm=arm.arm_id, track=arm.track)
        status_writer = StatusWriter(run_dir / "status.json")
        run_t0 = time.monotonic()

        with exclusive_gpu(self.lock_path):
            calib_before = self.calibrate(warmup=2, trials=3)
            (metrics_dir / "calibration_before.json").write_text(json.dumps(calib_before, indent=2), encoding="utf-8")
            logger.log("calibration", meta={"phase": "before", **calib_before})
            logger.log("arm_start", meta={"arm_id": arm.arm_id, "track": arm.track})

            agent = self._build_agent(arm)
            episodes: list[EpisodeResult] = []
            tokens_in_total = 0
            tokens_out_total = 0
            sim_steps_total = 0
            tpot_samples: list[float] = []
            errors = 0
            valid = True
            invalid_reason: str | None = None

            status_writer.write(
                run=run_id,
                state="running",
                track=arm.track,
                completed=0,
                total=len(instances),
                elapsed_s=0.0,
                score_mean=0.0,
                tokens_in=0,
                tokens_out=0,
                sim_steps=0,
                sigma_hat=0.0,
                tpot_p50_ms=calib_before["tpot_p50"],
                tpot_p95_ms=calib_before["tpot_p95"],
                last_event=logger.last_event_id,
            )

            with forbid_artificial_delay(allow_s=0.0):
                for ep_idx, inst in enumerate(instances):
                    ep_id = f"ep_{ep_idx:03d}"
                    try:
                        if arm.env == "deadline_sample" or isinstance(inst, DeadlineSampleInstance):
                            ep_res = self._run_sample_episode(arm, agent, inst, ep_id, logger, tpot_samples)
                        else:
                            ep_res = self._run_kitchen_episode(arm, agent, inst, ep_id, logger, tpot_samples)
                        episodes.append(ep_res)
                        tokens_in_total += ep_res.tokens_in
                        tokens_out_total += ep_res.tokens_out
                        sim_steps_total += ep_res.sim_steps
                    except Exception as exc:
                        errors += 1
                        logger.log("error", instance_id=getattr(inst, "instance_id", ""), episode_id=ep_id, error=str(exc))

                    cur_sigma = sigma_hat(logger.events)
                    cur_score = statistics.mean(e.normalized_score for e in episodes) if episodes else 0.0
                    status_writer.write(
                        run=run_id,
                        state="running",
                        track=arm.track,
                        completed=ep_idx + 1,
                        total=len(instances),
                        elapsed_s=time.monotonic() - run_t0,
                        score_mean=cur_score,
                        tokens_in=tokens_in_total,
                        tokens_out=tokens_out_total,
                        sim_steps=sim_steps_total,
                        sigma_hat=cur_sigma,
                        tpot_p50_ms=_percentile(tpot_samples, 50) if tpot_samples else calib_before["tpot_p50"],
                        tpot_p95_ms=_percentile(tpot_samples, 95) if tpot_samples else calib_before["tpot_p95"],
                        last_event=logger.last_event_id,
                        errors=errors,
                    )

            if hasattr(agent, "close"):
                agent.close()
            calib_after = self.calibrate(warmup=1, trials=3)
            (metrics_dir / "calibration_after.json").write_text(json.dumps(calib_after, indent=2), encoding="utf-8")
            logger.log("calibration", meta={"phase": "after", **calib_after})
            if tokens_out_total > 0:
                try:
                    assert_tpot_stable(calib_before, calib_after, tol=0.10)
                except ServerDriftViolation as exc:
                    valid = False
                    invalid_reason = str(exc)

            logger.log("arm_end", meta={"valid": valid, "invalid_reason": invalid_reason})
            logger.flush()

            final_sigma = sigma_hat(logger.events)
            wall_total = time.monotonic() - run_t0
            tpot_p50 = _percentile(tpot_samples, 50) if tpot_samples else calib_before["tpot_p50"]
            tpot_p95 = _percentile(tpot_samples, 95) if tpot_samples else calib_before["tpot_p95"]
            score_mean = statistics.mean(e.normalized_score for e in episodes) if episodes else 0.0
            u_exec_mean = statistics.mean(e.executed_utility for e in episodes) if episodes else 0.0
            ai_mean = statistics.mean(e.anytime_idx for e in episodes) if episodes else 0.0

            result = RunResult(
                run_id=run_id,
                arm=asdict(arm),
                episodes=[asdict(e) for e in episodes],
                sigma_hat=round(final_sigma, 4),
                tokens_in_total=tokens_in_total,
                tokens_out_total=tokens_out_total,
                wall_total_s=round(wall_total, 4),
                tpot_p50=round(tpot_p50, 3),
                tpot_p95=round(tpot_p95, 3),
                score_mean=round(score_mean, 6),
                executed_utility_mean=round(u_exec_mean, 6),
                anytime_index_mean=round(ai_mean, 6),
                valid=valid,
                invalid_reason=invalid_reason,
            )
            (run_dir / "summary.json").write_text(json.dumps(asdict(result), indent=2, default=str), encoding="utf-8")
            status_writer.write(
                run=run_id,
                state="done" if valid else "failed",
                track=arm.track,
                completed=len(instances),
                total=len(instances),
                elapsed_s=wall_total,
                score_mean=score_mean,
                tokens_in=tokens_in_total,
                tokens_out=tokens_out_total,
                sim_steps=sim_steps_total,
                sigma_hat=final_sigma,
                tpot_p50_ms=tpot_p50,
                tpot_p95_ms=tpot_p95,
                last_event=logger.last_event_id,
                errors=errors,
            )
            logger.close()
            return result

    def _run_kitchen_episode(
        self,
        arm: ArmConfig,
        agent: Any,
        inst: KitchenInstance,
        ep_id: str,
        logger: EventLogger,
        tpot_samples: list[float],
    ) -> EpisodeResult:
        env = DilatedKitchen()
        ep_t0 = time.monotonic()
        obs = env.reset(inst, base_wall_s=ep_t0)
        clock = (
            DilatedClock(speed=arm.sim_speed, wall_budget_s=arm.wall_budget_s, deadline_multiplier=arm.deadline_multiplier)
            if arm.sim_speed > 1.0 or arm.agent == "simulating"
            else WallClock(wall_budget_s=arm.wall_budget_s, deadline_multiplier=arm.deadline_multiplier)
        )
        ledger = Ledger()
        max_tokens_total = max(64, int(arm.max_tokens_per_call * 12 * arm.token_fraction))
        budget = Budget(max_tokens=max_tokens_total, max_wall_s=arm.wall_budget_s, started_wall_s=ep_t0)

        logger.log("episode_start", instance_id=inst.instance_id, episode_id=ep_id, t_wall=ep_t0, t_env=0.0, t_sim=0.0)
        action_trace: list[tuple[float, str]] = []
        checkpoint_budgets: list[float] = [0.0]
        checkpoint_scores: list[float] = [env.grade().score]
        ep_tok_in = 0
        ep_tok_out = 0
        ep_sim_steps = 0
        verify_total = 0

        for step_idx in range(self.max_steps_per_episode):
            if env.terminal or budget.wall_left() <= 0.01 or budget.left() <= 0:
                break
            if isinstance(agent, (SimulatingAgent, ControlKitchenAgent)):
                prop = agent.act_kitchen(env, obs, clock, ledger, budget, logger, inst.instance_id, ep_id)
            else:
                prop = agent.act_kitchen(obs, clock, budget, logger, inst.instance_id, ep_id)

            ep_tok_in += prop.tokens_in
            ep_tok_out += prop.tokens_out
            ep_sim_steps += prop.sim_steps_run
            verify_total += prop.verify_count

            commit_wall = time.monotonic()
            rel_wall = max(0.0, commit_wall - ep_t0)
            action_trace.append((rel_wall, prop.action.to_str()))
            env.apply(prop.action, at_wall_s=commit_wall)
            if isinstance(agent, ControlKitchenAgent):
                agent.notify_action_applied(prop.action, env.t_sim)
            clock.set_tick(env.t_tick)
            obs = env.observe()

            logger.log(
                "action_commit",
                instance_id=inst.instance_id,
                episode_id=ep_id,
                t_wall=commit_wall,
                t_env=env.t_sim,
                t_sim=clock.stamp().sim_s,
                tick=env.t_tick,
                obs_ts=prop.obs_ts,
                decision_ts=prop.decision_ts,
                commit_ts=commit_wall,
                action_ts=commit_wall,
                staleness_s=max(0.0, commit_wall - prop.obs_ts),
                value=round(prop.value, 4),
                depth=prop.search_depth,
                dt_wall=max(0.0, commit_wall - prop.decision_ts),
            )
            checkpoint_budgets.append(float(step_idx + 1))
            checkpoint_scores.append(env.grade().score)

        # Pull TPOT samples logged during this episode
        for ev in reversed(logger.events):
            if ev.episode_id != ep_id:
                break
            if ev.event_type == "llm_response" and ev.tpot_ms is not None:
                tpot_samples.append(ev.tpot_ms)

        sealed = grade_kitchen_episode(inst, action_trace)
        ai = anytime_index(checkpoint_budgets, checkpoint_scores, q_max=1.0) if len(checkpoint_budgets) >= 2 else sealed.normalized_score
        ep_wall = time.monotonic() - ep_t0
        ep_sigma = ledger.sigma_hat("sim_step")

        logger.log(
            "episode_end",
            instance_id=inst.instance_id,
            episode_id=ep_id,
            t_wall=time.monotonic(),
            t_env=env.t_sim,
            t_sim=clock.stamp().sim_s,
            tick=env.t_tick,
            value=sealed.normalized_score,
            meta={"u_exec": sealed.executed_utility, "anytime_index": round(ai, 4)},
        )
        return EpisodeResult(
            instance_id=inst.instance_id,
            episode_id=ep_id,
            executed_utility=sealed.executed_utility,
            normalized_score=sealed.normalized_score,
            anytime_idx=round(ai, 6),
            tokens_in=ep_tok_in,
            tokens_out=ep_tok_out,
            wall_s=round(ep_wall, 4),
            sim_steps=ep_sim_steps,
            sigma_hat=round(ep_sigma, 4),
            latent_failure_rate=sealed.grade_report.latent_failure_rate,
            verify_count=verify_total,
            on_time=sealed.grade_report.expired_count == 0,
            served_count=sealed.grade_report.served_count,
            expired_count=sealed.grade_report.expired_count,
            burnt_count=sealed.grade_report.burnt_count,
            shield_preempts=agent.barrier.preempt_count if isinstance(agent, ControlKitchenAgent) else 0,
            shadow_would_be_preempts=agent.barrier.shadow_would_be_preempts if isinstance(agent, ControlKitchenAgent) else 0,
        )

    def _run_sample_episode(
        self,
        arm: ArmConfig,
        agent: OnlineReActAgent,
        inst: DeadlineSampleInstance,
        ep_id: str,
        logger: EventLogger,
        tpot_samples: list[float],
    ) -> EpisodeResult:
        ep_t0 = time.monotonic()
        clock = WallClock(wall_budget_s=inst.deadline_s, deadline_multiplier=arm.deadline_multiplier)
        budget = Budget(max_tokens=arm.max_tokens_per_call, max_wall_s=inst.deadline_s * arm.deadline_multiplier, started_wall_s=ep_t0)
        logger.log("episode_start", instance_id=inst.instance_id, episode_id=ep_id, t_wall=ep_t0, t_env=0.0, t_sim=0.0)

        out = agent.decide_sample(inst, clock, budget, logger, ep_id)
        if out.get("tpot_ms") is not None:
            tpot_samples.append(float(out["tpot_ms"]))

        graded = evaluate_decision(
            inst,
            proposed_action=out["decision"],
            arrival_s=float(out["arrival_s"]),
            deadline_multiplier=arm.deadline_multiplier,
        )
        # Normalize u_exec in [-1, 1] -> [0, 1]
        norm_score = min(1.0, max(0.0, (graded["u_exec"] + 1.0) / 2.0))
        ep_wall = time.monotonic() - ep_t0
        logger.log(
            "episode_end",
            instance_id=inst.instance_id,
            episode_id=ep_id,
            t_wall=time.monotonic(),
            t_env=ep_wall,
            t_sim=ep_wall,
            value=graded["u_exec"],
            meta=graded,
        )
        return EpisodeResult(
            instance_id=inst.instance_id,
            episode_id=ep_id,
            executed_utility=graded["u_exec"],
            normalized_score=round(norm_score, 6),
            anytime_idx=round(norm_score, 6),
            tokens_in=int(out["tokens_in"]),
            tokens_out=int(out["tokens_out"]),
            wall_s=round(ep_wall, 4),
            sim_steps=0,
            sigma_hat=0.0,
            verify_count=int(out["verify_count"]),
            early_stop=bool(out["early_stop"]),
            strategy_type=str(out["strategy_type"]),
            on_time=bool(graded["on_time"]),
            accurate=bool(graded["accurate"]),
            regret=float(graded["regret"]),
        )

    def run_suite(
        self,
        arms: list[ArmConfig],
        kitchen_instances: list[KitchenInstance],
        sample_instances: list[DeadlineSampleInstance] | None = None,
        seed: int = 0,
    ) -> list[RunResult]:
        """Randomize arm order within block and execute strictly sequentially."""
        ordered = list(arms)
        random.Random(seed).shuffle(ordered)
        results: list[RunResult] = []
        for arm in ordered:
            insts = sample_instances if (arm.env == "deadline_sample" and sample_instances) else kitchen_instances
            results.append(self.run_arm(arm, insts, seed=seed))
        return results


def validate_run_dir(run_dir: str | Path, src_dir: str | Path | None = None) -> tuple[bool, list[str]]:
    """Run Section 2.8 anti-fake-experiment checklist on a completed run directory."""
    rdir = Path(run_dir)
    failures: list[str] = []

    # 1. Static sleep() scan on runner/agents
    sdir = Path(src_dir) if src_dir else Path(__file__).resolve().parent
    delay_hits = static_scan_forbidden_delays([sdir / "runner.py", sdir / "agents.py"])
    if delay_hits:
        failures.append(f"Forbidden sleep/delay calls found: {delay_hits}")

    # 2. Required files exist
    for fname in ("events.jsonl", "status.json", "summary.json", "config_snapshot.json"):
        if not (rdir / fname).exists():
            failures.append(f"Missing required artifact: {fname}")
    if failures:
        return False, failures

    summary = json.loads((rdir / "summary.json").read_text(encoding="utf-8"))
    status = json.loads((rdir / "status.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (rdir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    # 3. Calibration TPOT stability
    cb_path = rdir / "metrics" / "calibration_before.json"
    ca_path = rdir / "metrics" / "calibration_after.json"
    if cb_path.exists() and ca_path.exists():
        cb = json.loads(cb_path.read_text(encoding="utf-8"))
        ca = json.loads(ca_path.read_text(encoding="utf-8"))
        try:
            assert_tpot_stable(cb, ca, tol=0.10)
        except Exception as exc:
            failures.append(str(exc))

    # 4. Reconcile status.json vs summary.json vs events.jsonl
    recalc_sigma = sigma_hat(events)
    if abs(recalc_sigma - float(summary["sigma_hat"])) > 0.05:
        failures.append(f"sigma_hat mismatch: summary={summary['sigma_hat']} vs events={recalc_sigma:.4f}")
    if abs(float(status["score_mean"]) - float(summary["score_mean"])) > 1e-3:
        failures.append(f"status.json score_mean ({status['score_mean']}) != summary ({summary['score_mean']})")

    if not summary.get("valid", False):
        failures.append(f"Run marked invalid: {summary.get('invalid_reason')}")

    return len(failures) == 0, failures


def load_arms_yaml(path: str | Path, arm_filter: list[str] | None = None) -> list[ArmConfig]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    arms = [ArmConfig.from_dict(item, defaults) for item in raw.get("arms", [])]
    if arm_filter:
        wanted = set(arm_filter)
        arms = [a for a in arms if a.arm_id in wanted]
    return arms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time-Dilated AI Experiment Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_cal.add_argument("--model", default="policy")
    p_cal.add_argument("--mock", action="store_true")
    p_cal.add_argument("--out", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--instances", required=True)
    p_run.add_argument("--sample-instances", default=None)
    p_run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_run.add_argument("--model", default="policy")
    p_run.add_argument("--mock", action="store_true")
    p_run.add_argument("--arms", nargs="*", default=None)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--max-steps", type=int, default=40)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--out", required=True)

    p_val = sub.add_parser("validate")
    p_val.add_argument("--run-dir", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "calibrate":
        llm: LLMClient = MockLLMClient() if args.mock else VLLMClient(args.base_url, args.model)
        runner = Runner(llm, Path(args.out).parent)
        cal = runner.calibrate()
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(cal, indent=2))
        return 0

    if args.cmd == "run":
        llm = MockLLMClient() if args.mock else VLLMClient(args.base_url, args.model)
        arms = load_arms_yaml(args.config, arm_filter=args.arms)
        k_insts = load_instances_json(args.instances)
        if args.limit:
            k_insts = k_insts[: args.limit]
        s_insts = _load_deadline_sample_instances(args.sample_instances) if args.sample_instances else None
        if s_insts and args.limit:
            s_insts = s_insts[: args.limit]
        runner = Runner(llm, args.out, max_steps_per_episode=args.max_steps)
        results = runner.run_suite(arms, k_insts, s_insts, seed=args.seed)
        print(json.dumps([{"run_id": r.run_id, "score_mean": r.score_mean, "sigma_hat": r.sigma_hat, "valid": r.valid} for r in results], indent=2))
        return 0 if all(r.valid for r in results) else 1

    if args.cmd == "validate":
        ok, failures = validate_run_dir(args.run_dir)
        if ok:
            print(f"VALID: {args.run_dir}")
            return 0
        print(f"INVALID: {args.run_dir}")
        for f in failures:
            print(f"  - {f}")
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
