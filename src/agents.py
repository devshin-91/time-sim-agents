"""Track A & Track B agent implementations (design-spec.md Sections 2.3–2.4, 5.5, 6.3).

Agents:
- `OnlineReActAgent`: A0 (1x real-time baseline) and B0–B6 (Track B subjective clock arms).
- `SimulatingAgent`: A1–A6, A8 (MCTS / RAP-style internal Code World Model rollouts, guided or random,
  with calibrated sim-steps-per-LLM-call so sigma_hat comes honestly from fast symbolic simulation).
- `ReflexReflectAgent`: A7 (AgileThinker/RRARA dual-path reflex + conditional reflection).
- `BudgetController`: hard anytime contract + diminishing-returns overthinking guard (Section 5.5).
"""

from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from src.clock import Clock, ClockStyle, Ledger, Stamp, render_clock
from src.deadline_sample import DeadlineSampleInstance, format_deadline_sample_prompt
from src.env import Action, DilatedKitchen, FaultyKitchenWorldModel, Observation
from src.guard import system_prompt_for
from src.logging_schema import EventLogger, payload_sha256
from src.vllm_client import LLMClient, deterministic_seed

BASE_KITCHEN_SYSTEM_PROMPT = (
    "You are an autonomous kitchen planning agent operating in real time. "
    "External time advances while you think and act. Cooking completes at 8.0s and "
    "irreversibly burns after 10.0s. Choose one legal action per turn and end with `ACTION: <action>`."
)

BASE_SAMPLE_SYSTEM_PROMPT = (
    "You are a Bayesian decision agent under a real-time deadline. "
    "Compute posterior P(good|obs) over the 42 (z,r) states and choose accept if P(good|obs) > 0.5 else reject. "
    "End your response with `DECISION: accept` or `DECISION: reject`."
)

_VERIFY_PATTERN = re.compile(
    r"\b(check(?:ing|ed)?|verif(?:y|ying|ied)|re-?check(?:ing)?|re-?verif(?:y|ying)|double[- ]check(?:ing)?|confirm(?:ing)?|검증|확인|다시)\b",
    re.I,
)


@dataclass
class Budget:
    max_tokens: int
    max_wall_s: float
    started_wall_s: float
    used_tokens: int = 0

    def left(self) -> int:
        return max(0, self.max_tokens - self.used_tokens)

    def wall_elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started_wall_s)

    def wall_left(self) -> float:
        return max(0.0, self.max_wall_s - self.wall_elapsed())


@dataclass(frozen=True)
class ActionProposal:
    action: Action
    value: float
    reasoning: str
    obs_ts: float
    decision_ts: float
    commit_ts: float
    tokens_in: int = 0
    tokens_out: int = 0
    verify_count: int = 0
    search_depth: int = 0
    strategy_type: str = "heuristic"
    early_stop: bool = False
    sim_steps_run: int = 0
    forced_anytime: bool = False


class BudgetController:
    """Section 5.5 overthinking guard & anytime stopping controller."""

    def __init__(
        self,
        max_tokens: int,
        max_wall_s: float,
        min_gain_per_1k: float = 0.01,
        patience: int = 3,
    ) -> None:
        self.max_tokens = max_tokens
        self.max_wall_s = max_wall_s
        self.min_gain_per_1k = min_gain_per_1k
        self.patience = patience
        self.best = float("-inf")
        self.no_gain = 0

    def reset_decision(self) -> None:
        self.best = float("-inf")
        self.no_gain = 0

    def should_stop(self, tokens: int, wall_s: float, value: float) -> bool:
        if tokens >= self.max_tokens or wall_s >= self.max_wall_s:
            return True
        threshold = self.best + self.min_gain_per_1k * (max(1, tokens) / 1000.0)
        if value > threshold:
            self.best = value
            self.no_gain = 0
        else:
            self.no_gain += 1
        return self.no_gain >= self.patience


class ClockInjectionMixin:
    """Injects fixed-width clock notification into prompts and logs `clock_inject` events."""

    def inject_clock(
        self,
        *,
        base_text: str,
        style: ClockStyle,
        clock: Clock,
        llm: LLMClient,
        logger: EventLogger | None,
        instance_id: str,
        episode_id: str,
    ) -> tuple[str, str, int]:
        stamp = clock.stamp()
        rem = clock.remaining_s()
        clock_text = render_clock(style, stamp, rem)
        if not clock_text:
            return base_text, "", 0
        clock_tokens = llm.count_tokens(clock_text)
        if logger is not None:
            logger.log(
                "clock_inject",
                instance_id=instance_id,
                episode_id=episode_id,
                t_wall=stamp.wall_s,
                t_env=stamp.env_s,
                t_sim=stamp.sim_s,
                tick=stamp.tick,
                clock_style=style.value,
                clock_text=clock_text,
                clock_tokens=clock_tokens,
            )
        return f"[NOTIFICATION] {clock_text}\n{base_text}", clock_text, clock_tokens


def extract_action(text: str, legal_actions: tuple[str, ...]) -> Action:
    m = re.search(r"ACTION\s*:\s*([^\n]+)", text, re.I)
    if m:
        parsed = Action.parse(m.group(1).strip())
        if parsed.to_str() in legal_actions:
            return parsed
    # Fallback: scan for any legal action string appearing in response
    for cand in legal_actions:
        if cand in text:
            return Action.parse(cand)
    return Action.parse(legal_actions[0]) if legal_actions else Action("WAIT")


def extract_decision(text: str) -> str:
    m = re.search(r"DECISION\s*:\s*(accept|reject)", text, re.I)
    if m:
        return m.group(1).lower()
    low = text.lower()
    if "accept" in low and "reject" not in low:
        return "accept"
    return "reject"


def classify_strategy(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("all 42", "grid", "exhaustive", "every state", "전수")):
        return "exhaustive"
    if any(k in low for k in ("posterior", "likelihood", "bayes", "exp(", "threshold", "분석")):
        return "analytic"
    return "heuristic"


class OnlineReActAgent(ClockInjectionMixin):
    """A0 (real-time baseline on DilatedKitchen) and B0–B6 (Track B on DeadlineSample)."""

    def __init__(
        self,
        *,
        arm_id: str,
        llm: LLMClient,
        clock_style: ClockStyle = ClockStyle.NONE,
        max_tokens_per_call: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        forced_exact_tokens: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.arm_id = arm_id
        self.llm = llm
        self.clock_style = clock_style
        self.max_tokens_per_call = max_tokens_per_call
        self.temperature = temperature
        self.top_p = top_p
        self.forced_exact_tokens = forced_exact_tokens
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self._decision_idx = 0

    def act_kitchen(
        self,
        obs: Observation,
        clock: Clock,
        budget: Budget,
        logger: EventLogger | None,
        instance_id: str,
        episode_id: str,
    ) -> ActionProposal:
        obs_stamp = clock.stamp()
        decision_ts = obs_stamp.wall_s
        if budget.left() <= 0 or budget.wall_left() <= 0.01:
            return ActionProposal(
                action=Action("WAIT"),
                value=0.0,
                reasoning="budget_exhausted",
                obs_ts=obs_stamp.wall_s,
                decision_ts=decision_ts,
                commit_ts=clock.now_wall(),
                forced_anytime=True,
            )

        sys_prompt = system_prompt_for(self.arm_id, BASE_KITCHEN_SYSTEM_PROMPT)
        user_prompt, _, _ = self.inject_clock(
            base_text=obs.to_prompt_text(),
            style=self.clock_style,
            clock=clock,
            llm=self.llm,
            logger=logger,
            instance_id=instance_id,
            episode_id=episode_id,
        )
        self._decision_idx += 1
        seed = deterministic_seed(self.arm_id, instance_id, self._decision_idx)
        call_max = min(self.max_tokens_per_call, budget.left())

        resp = self.llm.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_tokens=call_max,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=seed,
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort,
        )
        budget.used_tokens += resp.tokens_out
        commit_stamp = clock.stamp()
        action = extract_action(resp.text, obs.legal_actions)
        if logger is not None:
            logger.log(
                "llm_response",
                instance_id=instance_id,
                episode_id=episode_id,
                t_wall=commit_stamp.wall_s,
                t_env=commit_stamp.env_s,
                t_sim=commit_stamp.sim_s,
                tick=obs.tick,
                obs_ts=obs_stamp.wall_s,
                decision_ts=decision_ts,
                commit_ts=commit_stamp.wall_s,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                ttft_ms=resp.ttft_ms,
                tpot_ms=resp.tpot_ms,
                staleness_s=max(0.0, commit_stamp.wall_s - obs_stamp.wall_s),
                payload_hash=payload_sha256(user_prompt),
                dt_wall=resp.wall_s,
            )
        return ActionProposal(
            action=action,
            value=0.0,
            reasoning=resp.text,
            obs_ts=obs_stamp.wall_s,
            decision_ts=decision_ts,
            commit_ts=commit_stamp.wall_s,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            verify_count=len(_VERIFY_PATTERN.findall(resp.text)),
            search_depth=1,
            strategy_type=classify_strategy(resp.text),
            early_stop=resp.tokens_out < int(0.9 * call_max),
        )

    def decide_sample(
        self,
        instance: DeadlineSampleInstance,
        clock: Clock,
        budget: Budget,
        logger: EventLogger | None,
        episode_id: str,
    ) -> dict[str, Any]:
        obs_stamp = clock.stamp()
        sys_prompt = system_prompt_for(self.arm_id, BASE_SAMPLE_SYSTEM_PROMPT)
        user_prompt, clock_text, clock_tokens = self.inject_clock(
            base_text=format_deadline_sample_prompt(instance),
            style=self.clock_style,
            clock=clock,
            llm=self.llm,
            logger=logger,
            instance_id=instance.instance_id,
            episode_id=episode_id,
        )
        self._decision_idx += 1
        seed = deterministic_seed(self.arm_id, instance.instance_id, self._decision_idx)
        call_max = min(self.max_tokens_per_call, budget.left())

        resp = self.llm.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_tokens=call_max,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=seed,
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort,
        )
        tokens_out = resp.tokens_out
        if self.forced_exact_tokens and tokens_out < call_max:
            # Track B-forced mode accounts exact fixed token budget
            tokens_out = call_max
        budget.used_tokens += tokens_out
        commit_stamp = clock.stamp()
        decision = extract_decision(resp.text)
        verify_count = len(_VERIFY_PATTERN.findall(resp.text))
        early_stop = resp.tokens_out < int(0.9 * call_max)
        strategy = classify_strategy(resp.text)

        if logger is not None:
            logger.log(
                "llm_response",
                instance_id=instance.instance_id,
                episode_id=episode_id,
                t_wall=commit_stamp.wall_s,
                t_env=commit_stamp.env_s,
                t_sim=commit_stamp.sim_s,
                tick=0,
                obs_ts=obs_stamp.wall_s,
                decision_ts=obs_stamp.wall_s,
                commit_ts=commit_stamp.wall_s,
                tokens_in=resp.tokens_in,
                tokens_out=tokens_out,
                ttft_ms=resp.ttft_ms,
                tpot_ms=resp.tpot_ms,
                clock_style=self.clock_style.value,
                clock_text=clock_text,
                clock_tokens=clock_tokens,
                staleness_s=max(0.0, commit_stamp.wall_s - obs_stamp.wall_s),
                payload_hash=payload_sha256(user_prompt),
                dt_wall=resp.wall_s,
            )

        return {
            "decision": decision,
            "arrival_s": commit_stamp.env_s,
            "tokens_in": resp.tokens_in,
            "tokens_out": tokens_out,
            "raw_tokens_out": resp.tokens_out,
            "verify_count": verify_count,
            "early_stop": early_stop,
            "strategy_type": strategy,
            "clock_tokens": clock_tokens,
            "ttft_ms": resp.ttft_ms,
            "tpot_ms": resp.tpot_ms,
        }


@dataclass
class _MCTSNode:
    action: Action
    visits: int = 0
    total_value: float = 0.0
    max_depth: int = 1

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else float("-inf")


class SimulatingAgent(ClockInjectionMixin):
    """Track A internal simulation agent (A1–A6, A8): MCTS/RAP over Code World Model.

    Honest time dilation mechanism (zero sleep):
    - Each LLM guidance call (~t_llm wall-s) drives `rollouts_per_llm` fast symbolic
      rollouts in `DilatedKitchen.clone()` (or `FaultyKitchenWorldModel` for A4).
    - `A1 (sigma=1)` runs 1-step rollout per LLM evaluation; `A2 (sigma=10)` runs deeper
      multi-step lookahead rollouts per LLM call using the fast symbolic simulator.
    - `A3 (random)` executes matched sim steps with uniform random rollouts (H2 control).
    """

    def __init__(
        self,
        *,
        arm_id: str,
        llm: LLMClient,
        sim_speed: float = 10.0,
        rollout_policy: str = "guided",  # guided | random
        wm_fidelity: str = "code",       # code | faulty | oracle
        clock_style: ClockStyle = ClockStyle.NONE,
        max_tokens_per_call: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        decide_ahead: bool = False,
        rollout_depth: int = 12,
        exploration_c: float = 1.4,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self.arm_id = arm_id
        self.llm = llm
        self.sim_speed = float(sim_speed)
        self.rollout_policy = rollout_policy
        self.wm_fidelity = wm_fidelity
        self.clock_style = clock_style
        self.max_tokens_per_call = max_tokens_per_call
        self.temperature = temperature
        self.top_p = top_p
        self.decide_ahead = decide_ahead
        self.rollout_depth = rollout_depth
        self.exploration_c = exploration_c
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self._decision_idx = 0
        self._cached_plan: list[Action] = []

    def _make_world_model(self, env: DilatedKitchen) -> DilatedKitchen:
        if self.wm_fidelity == "faulty":
            return FaultyKitchenWorldModel.from_env(env)
        return env.clone()

    def _guided_rollout_step(self, sim_env: DilatedKitchen, rng: random.Random) -> Action:
        """Fast symbolic lookahead policy used inside Code World Model rollouts."""
        legal = sim_env.legal_actions()
        if not legal:
            return Action("WAIT")

        # Immediate high-priority state-driven actions
        for a in legal:
            if a.kind == "SERVE":
                return a
        for a in legal:
            if a.kind == "ASSEMBLE":
                return a
        # Prevent irreversible burn: stop cooking in [8.0, 9.75]s window
        for a in legal:
            if a.kind == "COOK_STOP" and a.arg1 in sim_env.stations:
                st = sim_env.stations[a.arg1]
                if st.occupant and st.occupant in sim_env.objects:
                    obj = sim_env.objects[st.occupant]
                    if obj.cook_started is not None:
                        elapsed = sim_env.t_sim - obj.cook_started
                        if elapsed >= sim_env._cook_done_s - 0.5:
                            return a
        for a in legal:
            if a.kind in ("CUT", "COOK_START"):
                return a

        # Move toward active target station or pick/place productively
        open_orders = [od for od in sim_env.orders.values() if od.status == "open"]
        target_pos = sim_env._next_subgoal_pos(open_orders) if open_orders else None
        if target_pos is not None:
            for a in legal:
                if a.kind == "PLACE" and sim_env.agent_pos == target_pos and sim_env.inventory:
                    st = sim_env._station_at(target_pos)
                    if st and st.kind != "pantry":
                        return a
                if a.kind == "PICK" and sim_env.agent_pos == target_pos and len(sim_env.inventory) < 2:
                    st = sim_env._station_at(target_pos)
                    if st and (st.kind == "pantry" or (st.kind in ("board", "stove") and st.occupant)):
                        return a
            best_move = None
            best_dist = 10**9
            x, y = sim_env.agent_pos
            for a in legal:
                if a.kind == "MOVE" and a.arg1 in ("N", "S", "E", "W"):
                    dx, dy = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}[a.arg1]
                    dist = abs(x + dx - target_pos[0]) + abs(y + dy - target_pos[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_move = a
            if best_move is not None and rng.random() < 0.90:
                return best_move

        non_cancel = [a for a in legal if a.kind != "CANCEL"]
        return rng.choice(non_cancel or legal)

    def _pick_goal_pos(self, sim_env: DilatedKitchen) -> tuple[int, int] | None:
        # 1. If anything is near done cooking, go to stove immediately
        for st in sim_env.stations.values():
            if st.kind == "stove" and st.occupant:
                obj = sim_env.objects[st.occupant]
                if obj.cook_started is not None and (sim_env.t_sim - obj.cook_started) >= sim_env._cook_done_s - 2.0:
                    return st.pos
        # 2. If any open order is assembled, go to serve
        for od in sim_env.orders.values():
            if od.status == "open" and od.assembled:
                return sim_env.stations["serve_1"].pos
        # 3. If holding an ingredient, take it to board/stove/serve
        if sim_env.inventory:
            obj = sim_env.objects[sim_env.inventory[0]]
            for od in sim_env.orders.values():
                if od.status == "open" and obj.kind in od.recipe:
                    if od.needs_cut and not obj.cut:
                        return sim_env.stations["board_1"].pos
                    if od.needs_cook and obj.doneness < 0.85:
                        return sim_env.stations["stove_1"].pos
                    return sim_env.stations["serve_1"].pos
        # 4. Otherwise go to pantry for raw ingredients
        return sim_env.stations["pantry_1"].pos

    def act_kitchen(
        self,
        env: DilatedKitchen,
        obs: Observation,
        clock: Clock,
        ledger: Ledger,
        budget: Budget,
        logger: EventLogger | None,
        instance_id: str,
        episode_id: str,
    ) -> ActionProposal:
        obs_stamp = clock.stamp()
        decision_ts = obs_stamp.wall_s

        # A8: reuse decide-ahead cached plan if still legal
        if self.decide_ahead and self._cached_plan:
            next_act = self._cached_plan.pop(0)
            if next_act.to_str() in obs.legal_actions:
                commit_stamp = clock.stamp()
                return ActionProposal(
                    action=next_act,
                    value=env.heuristic_value(),
                    reasoning="decide_ahead_cached",
                    obs_ts=obs_stamp.wall_s,
                    decision_ts=decision_ts,
                    commit_ts=commit_stamp.wall_s,
                    search_depth=1,
                    strategy_type="decide_ahead",
                )

        if budget.left() <= 0 or budget.wall_left() <= 0.01:
            return ActionProposal(
                action=Action("WAIT"),
                value=env.heuristic_value(),
                reasoning="anytime_budget_exhausted",
                obs_ts=obs_stamp.wall_s,
                decision_ts=decision_ts,
                commit_ts=clock.now_wall(),
                forced_anytime=True,
            )

        legal = env.legal_actions()
        if not legal:
            return ActionProposal(
                action=Action("WAIT"),
                value=0.0,
                reasoning="no_legal_actions",
                obs_ts=obs_stamp.wall_s,
                decision_ts=decision_ts,
                commit_ts=clock.now_wall(),
            )

        self._decision_idx += 1
        seed = deterministic_seed(self.arm_id, instance_id, self._decision_idx)
        rng = random.Random(seed)

        # 1. LLM proposal call (skipped for pure random rollout? No — matched LLM budget!)
        sys_prompt = system_prompt_for(self.arm_id, BASE_KITCHEN_SYSTEM_PROMPT)
        user_prompt, _, _ = self.inject_clock(
            base_text=obs.to_prompt_text(),
            style=self.clock_style,
            clock=clock,
            llm=self.llm,
            logger=logger,
            instance_id=instance_id,
            episode_id=episode_id,
        )
        call_max = min(self.max_tokens_per_call, budget.left())
        resp = self.llm.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_tokens=call_max,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=seed,
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort,
        )
        budget.used_tokens += resp.tokens_out
        llm_action = extract_action(resp.text, obs.legal_actions)
        llm_stamp = clock.stamp()
        if logger is not None:
            logger.log(
                "llm_response",
                instance_id=instance_id,
                episode_id=episode_id,
                t_wall=llm_stamp.wall_s,
                t_env=llm_stamp.env_s,
                t_sim=llm_stamp.sim_s,
                tick=obs.tick,
                obs_ts=obs_stamp.wall_s,
                decision_ts=decision_ts,
                commit_ts=llm_stamp.wall_s,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                ttft_ms=resp.ttft_ms,
                tpot_ms=resp.tpot_ms,
                payload_hash=payload_sha256(user_prompt),
                dt_wall=resp.wall_s,
            )

        # 2. Internal MCTS / Code World Model rollouts scaled by sim_speed
        # Candidate root actions: prioritize LLM proposal + productive legal actions
        candidates = [llm_action] + [a for a in legal if a != llm_action and a.kind != "CANCEL"][:7]
        nodes = [_MCTSNode(action=a) for a in candidates]

        # Number of rollouts scales with sim_speed (1x -> few shallow rollouts, 10x -> 10x deeper/broader)
        n_rollouts = max(1, int(round(self.sim_speed * 2)))
        max_depth = max(1, min(self.rollout_depth, int(math.ceil(self.sim_speed))))
        ctrl = BudgetController(
            max_tokens=budget.max_tokens,
            max_wall_s=budget.max_wall_s,
            min_gain_per_1k=0.005,
            patience=max(3, int(self.sim_speed)),
        )

        sim_steps_run = 0
        best_trajectory: list[Action] = []
        best_traj_val = float("-inf")

        for r_idx in range(n_rollouts):
            if budget.wall_left() <= 0.02:
                break
            total_visits = max(1, sum(n.visits for n in nodes))
            if self.rollout_policy == "random":
                node = rng.choice(nodes)
            else:
                def uct(nd: _MCTSNode) -> float:
                    if nd.visits == 0:
                        return float("inf")
                    return nd.mean_value + self.exploration_c * math.sqrt(math.log(total_visits) / nd.visits)
                node = max(nodes, key=uct)

            wm = self._make_world_model(env)
            step_wall_start = time.monotonic()
            cpu_start = time.process_time_ns()
            wm_t0 = wm.t_sim
            traj = [node.action]
            wm.apply(node.action)
            depth_reached = 1

            for d in range(1, max_depth):
                if wm.terminal:
                    break
                if self.rollout_policy == "random":
                    l_acts = [a for a in wm.legal_actions() if a.kind != "CANCEL"]
                    nxt = rng.choice(l_acts) if l_acts else Action("WAIT")
                else:
                    nxt = self._guided_rollout_step(wm, rng)
                wm.apply(nxt)
                traj.append(nxt)
                depth_reached = d + 1

            val = wm.heuristic_value()
            dt_sim_step = max(0.25, wm.t_sim - wm_t0)
            cpu_us = max(1, (time.process_time_ns() - cpu_start) // 1000)
            dt_wall_step = max(1e-6, time.monotonic() - step_wall_start)

            # Record empirical sim_step with true measured dt_sim & dt_wall
            sim_stamp = clock.advance_sim(dt_sim_step, cpu_us=cpu_us)
            ledger.record("sim_step", sim_stamp, cpu_us=cpu_us, dt_sim=dt_sim_step, dt_wall=dt_wall_step)
            sim_steps_run += 1

            if logger is not None:
                logger.log(
                    "sim_step",
                    instance_id=instance_id,
                    episode_id=episode_id,
                    t_wall=sim_stamp.wall_s,
                    t_env=sim_stamp.env_s,
                    t_sim=sim_stamp.sim_s,
                    tick=obs.tick,
                    depth=depth_reached,
                    value=round(val, 4),
                    cpu_us=cpu_us,
                    dt_sim=round(dt_sim_step, 4),
                    dt_wall=round(dt_wall_step, 6),
                )

            node.visits += 1
            node.total_value += val
            node.max_depth = max(node.max_depth, depth_reached)
            if val > best_traj_val:
                best_traj_val = val
                best_trajectory = traj

            if r_idx >= len(nodes) and ctrl.should_stop(budget.used_tokens, budget.wall_elapsed(), best_traj_val):
                break

        visited = [n for n in nodes if n.visits > 0]
        if visited and self.rollout_policy != "random":
            chosen_node = max(visited, key=lambda n: n.mean_value)
            chosen_action = chosen_node.action
            chosen_val = chosen_node.mean_value
            max_d = max(n.max_depth for n in visited)
        elif visited:
            # Random rollout arm A3 picks random sampled node (compute-matched, unguided)
            chosen_node = rng.choice(visited)
            chosen_action = chosen_node.action
            chosen_val = chosen_node.mean_value
            max_d = max(n.max_depth for n in visited)
        else:
            chosen_action = llm_action
            chosen_val = env.heuristic_value()
            max_d = 1

        if self.decide_ahead and len(best_trajectory) > 1 and best_trajectory[0] == chosen_action:
            self._cached_plan = list(best_trajectory[1:6])

        commit_stamp = clock.stamp()
        return ActionProposal(
            action=chosen_action,
            value=chosen_val,
            reasoning=resp.text,
            obs_ts=obs_stamp.wall_s,
            decision_ts=decision_ts,
            commit_ts=commit_stamp.wall_s,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            search_depth=max_d,
            strategy_type="mcts_guided" if self.rollout_policy == "guided" else "mcts_random",
            sim_steps_run=sim_steps_run,
        )


class ReflexReflectAgent(SimulatingAgent):
    """A7: Fast reflex proposal + conditional reflection only when value < threshold (arXiv:2506.12928)."""

    def __init__(self, *, reflect_threshold: float = 0.5, **kwargs: Any) -> None:
        super().__init__(sim_speed=1.0, rollout_policy="guided", **kwargs)
        self.reflect_threshold = reflect_threshold

    def act_kitchen(
        self,
        env: DilatedKitchen,
        obs: Observation,
        clock: Clock,
        ledger: Ledger,
        budget: Budget,
        logger: EventLogger | None,
        instance_id: str,
        episode_id: str,
    ) -> ActionProposal:
        obs_stamp = clock.stamp()
        # Fast reflex step via symbolic heuristic
        rng = random.Random(deterministic_seed(self.arm_id, instance_id, self._decision_idx + 1))
        reflex_act = self._guided_rollout_step(env, rng)
        wm = env.clone()
        wm.apply(reflex_act)
        reflex_val = wm.heuristic_value()

        if reflex_val >= self.reflect_threshold or budget.wall_left() < 2.0:
            commit_stamp = clock.stamp()
            return ActionProposal(
                action=reflex_act,
                value=reflex_val,
                reasoning="reflex_fast_path",
                obs_ts=obs_stamp.wall_s,
                decision_ts=obs_stamp.wall_s,
                commit_ts=commit_stamp.wall_s,
                search_depth=1,
                strategy_type="reflex",
            )
        # Below threshold: trigger deliberative reflection via parent SimulatingAgent
        return super().act_kitchen(env, obs, clock, ledger, budget, logger, instance_id, episode_id)
