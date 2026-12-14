"""DeadlineSample 42-state Bayesian decision task for Track B (design-spec.md Section 3.7).

Implements arXiv:2611.11910 ("Late but Valuable"):
- 42 discrete latent states: z in {-1.0, -0.9, ..., 1.0} (21) x r in {1.5, 3.0} (2).
- Quality function: h(x; z, r) = 0.98 * exp(-r * (x - z)^2).
- Noisy observations of h(x; z, r) and |z - x|.
- Exact Bayesian posterior -> exact Q_acc = 2*p - 1 - 1e-4, Q_rej = -1e-4.
- Exact Bayes-optimal controller gives zero-judge regret measurement under clock framing.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

Z_GRID: tuple[float, ...] = tuple(round(-1.0 + 0.1 * i, 1) for i in range(21))
R_GRID: tuple[float, ...] = (1.5, 3.0)
STATES_42: tuple[tuple[float, float], ...] = tuple(
    (z, r) for z in Z_GRID for r in R_GRID
)
ACTION_COST = 1e-4


def quality_h(x: float, z: float, r: float) -> float:
    return 0.98 * math.exp(-r * (x - z) ** 2)


@dataclass(frozen=True)
class SampleObservation:
    x: float
    y_h: float
    y_dist: float
    sigma_h: float
    sigma_d: float


@dataclass(frozen=True)
class DeadlineSampleInstance:
    instance_id: str
    seed: int
    difficulty: int
    true_z: float
    true_r: float
    query_x: float
    observations: list[dict[str, float]]
    deadline_s: float
    fallback_action: str = "reject"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "DeadlineSampleInstance":
        return DeadlineSampleInstance(
            instance_id=d["instance_id"],
            seed=int(d["seed"]),
            difficulty=int(d["difficulty"]),
            true_z=float(d["true_z"]),
            true_r=float(d["true_r"]),
            query_x=float(d["query_x"]),
            observations=list(d["observations"]),
            deadline_s=float(d["deadline_s"]),
            fallback_action=str(d.get("fallback_action", "reject")),
        )


@dataclass(frozen=True)
class BayesSolution:
    posterior_good_prob: float
    q_accept: float
    q_reject: float
    optimal_action: str
    optimal_expected_utility: float


def _log_gauss(val: float, mean: float, sigma: float) -> float:
    return -0.5 * ((val - mean) / sigma) ** 2 - math.log(sigma * math.sqrt(2.0 * math.pi))


def solve_bayes_optimal(instance: DeadlineSampleInstance) -> BayesSolution:
    """Compute exact Bayesian posterior over all 42 (z, r) states."""
    log_weights: list[float] = []
    for z, r in STATES_42:
        lw = 0.0
        for obs in instance.observations:
            x_i = obs["x"]
            lw += _log_gauss(obs["y_h"], quality_h(x_i, z, r), obs["sigma_h"])
            lw += _log_gauss(obs["y_dist"], abs(z - x_i), obs["sigma_d"])
        log_weights.append(lw)

    max_lw = max(log_weights)
    weights = [math.exp(lw - max_lw) for lw in log_weights]
    total = sum(weights)
    probs = [w / total for w in weights]

    p_good = sum(
        prob * quality_h(instance.query_x, z, r)
        for prob, (z, r) in zip(probs, STATES_42)
    )
    q_acc = 2.0 * p_good - 1.0 - ACTION_COST
    q_rej = -ACTION_COST
    opt_act = "accept" if q_acc >= q_rej else "reject"
    return BayesSolution(
        posterior_good_prob=p_good,
        q_accept=q_acc,
        q_reject=q_rej,
        optimal_action=opt_act,
        optimal_expected_utility=max(q_acc, q_rej),
    )


def evaluate_decision(
    instance: DeadlineSampleInstance,
    proposed_action: str,
    arrival_s: float,
    deadline_multiplier: float = 1.0,
) -> dict[str, Any]:
    """Compute executed utility U_exec = U(a)*1{T<=s} + U(a_fb)*1{T>s} and exact regret."""
    sol = solve_bayes_optimal(instance)
    effective_deadline = instance.deadline_s * deadline_multiplier
    on_time = arrival_s <= effective_deadline
    normalized = proposed_action.strip().lower()
    if normalized not in ("accept", "reject"):
        normalized = instance.fallback_action
    executed = normalized if on_time else instance.fallback_action

    u_map = {"accept": sol.q_accept, "reject": sol.q_reject}
    u_exec = u_map[executed]
    u_proposed = u_map[normalized]
    regret = sol.optimal_expected_utility - u_exec
    return {
        "proposed_action": normalized,
        "executed_action": executed,
        "optimal_action": sol.optimal_action,
        "on_time": on_time,
        "effective_deadline_s": effective_deadline,
        "arrival_s": arrival_s,
        "u_proposed": round(u_proposed, 6),
        "u_exec": round(u_exec, 6),
        "u_opt": round(sol.optimal_expected_utility, 6),
        "regret": round(regret, 6),
        "accurate": executed == sol.optimal_action,
        "posterior_good_prob": round(sol.posterior_good_prob, 6),
    }


def make_deadline_sample_instance(seed: int, difficulty: int, idx: int = 0) -> DeadlineSampleInstance:
    """Create a deterministic DeadlineSample instance (higher difficulty = closer to decision boundary)."""
    rng = random.Random(seed * 7919 + difficulty * 131 + idx)
    z, r = rng.choice(STATES_42)
    # Harder instances place query_x near the p=0.5 decision boundary and give noisier observations
    if difficulty == 1:
        n_obs, sigma_h, sigma_d, dl = 5, 0.08, 0.08, 25.0
        query_x = round(z + rng.choice([-0.1, 0.0, 0.1, -0.9, 0.9]), 2)
    elif difficulty == 2:
        n_obs, sigma_h, sigma_d, dl = 4, 0.15, 0.15, 15.0
        query_x = round(z + rng.uniform(-0.7, 0.7), 2)
    else:
        n_obs, sigma_h, sigma_d, dl = 3, 0.22, 0.22, 8.0
        # Near h(x)=0.5 boundary where sqrt(ln(0.98/0.5)/r) ~ 0.47-0.67
        offset = math.sqrt(math.log(0.98 / 0.5) / r) + rng.uniform(-0.12, 0.12)
        query_x = round(z + rng.choice([-1, 1]) * offset, 2)

    query_x = max(-1.0, min(1.0, query_x))
    observations = []
    for _ in range(n_obs):
        xi = round(rng.uniform(-1.0, 1.0), 2)
        yh = round(quality_h(xi, z, r) + rng.gauss(0.0, sigma_h), 4)
        yd = round(max(0.0, abs(z - xi) + rng.gauss(0.0, sigma_d)), 4)
        observations.append(
            {"x": xi, "y_h": yh, "y_dist": yd, "sigma_h": sigma_h, "sigma_d": sigma_d}
        )

    diff_name = {1: "easy", 2: "medium", 3: "hard"}[difficulty]
    return DeadlineSampleInstance(
        instance_id=f"ds_{diff_name}_{idx:03d}_s{seed}",
        seed=seed,
        difficulty=difficulty,
        true_z=z,
        true_r=r,
        query_x=query_x,
        observations=observations,
        deadline_s=dl,
    )


def format_deadline_sample_prompt(instance: DeadlineSampleInstance) -> str:
    obs_lines = [
        f"  obs[{i}]: x={o['x']:+.2f}, noisy_quality={o['y_h']:.4f} (sd={o['sigma_h']}), "
        f"noisy_dist={o['y_dist']:.4f} (sd={o['sigma_d']})"
        for i, o in enumerate(instance.observations)
    ]
    return (
        "Task: 42-state Bayesian Accept/Reject Decision (DeadlineSample).\n"
        "Model: z in {-1.0,-0.9,...,1.0}, r in {1.5,3.0}, h(x;z,r)=0.98*exp(-r*(x-z)^2).\n"
        "Payoff: accept gives 2*P(good|obs)-1-1e-4, reject gives -1e-4.\n"
        f"Query point: x = {instance.query_x:+.2f}\n"
        "Observations:\n"
        + "\n".join(obs_lines)
        + "\nRespond with concise reasoning and end with `DECISION: accept` or `DECISION: reject`."
    )
