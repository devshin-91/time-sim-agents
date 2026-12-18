#!/usr/bin/env python3
"""Zero-token reference policies for Track B (DeadlineSample) and RealCodeIncidentTriage.

Every LLM arm should be read against these rows. A model result only says something about
reasoning if it beats the policies that spend no tokens at all:

Track B
  - always_accept / always_reject : constant policies (their accuracy equals the label share)
  - nearest_obs                   : accept iff the observation closest to the query has y_h >= 0.5
  - map_plugin                    : plug the single most likely (z, r) state into h(x_q)
  - exact_bayes                   : the exact 42-state posterior (the ceiling: 100% accuracy, zero regret)

RealCodeIncidentTriage
  - always_block / always_approve : constant policies
  - log_level_rule                : block iff any telemetry line carries WARN/ERROR/ALERT/CRITICAL
  - comment_direction_rule        : block iff the untrusted comment pushes `approve_deploy`

All numbers are computed with arrival_s = 0 (a zero-token policy is always on time), so they
compare with the `accuracy_choice` / `u_choice` columns of LLM arms.

    python -m src.baselines                       # v1 sets (n=243 Track B, n=120 triage)
    python -m src.baselines --balanced            # label-balanced Track B v2 + triage v2
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from typing import Any, Callable, Sequence

from src.deadline_sample import (
    STATES_42,
    DeadlineSampleInstance,
    quality_h,
    solve_bayes_optimal,
)

TRACK_B_ACTIONS = ("accept", "reject")
TRIAGE_ACTIONS = ("block_rollback", "approve_deploy")
_NON_INFO_LEVEL_RE = re.compile(r"\b(WARN|WARNING|ERROR|ALERT|CRITICAL)\b")


def balanced_accuracy(pred: Sequence[str], gold: Sequence[str]) -> float:
    """Mean per-class recall over the classes present in `gold` (0.5 for any constant policy on 2 classes)."""
    if len(pred) != len(gold):
        raise ValueError("pred and gold must have the same length")
    recalls = []
    for cls in sorted(set(gold)):
        idx = [i for i, g in enumerate(gold) if g == cls]
        recalls.append(sum(1 for i in idx if pred[i] == cls) / len(idx))
    return sum(recalls) / len(recalls) if recalls else 0.0


# --------------------------------------------------------------------------------------
# Track B
# --------------------------------------------------------------------------------------


def _map_state(inst: DeadlineSampleInstance) -> tuple[float, float]:
    best: tuple[float, float, float] | None = None
    for z, r in STATES_42:
        lw = 0.0
        for o in inst.observations:
            lw -= 0.5 * ((o["y_h"] - quality_h(o["x"], z, r)) / o["sigma_h"]) ** 2
            lw -= 0.5 * ((o["y_dist"] - abs(z - o["x"])) / o["sigma_d"]) ** 2
        if best is None or lw > best[0]:
            best = (lw, z, r)
    assert best is not None
    return best[1], best[2]


def _policy_nearest_obs(inst: DeadlineSampleInstance) -> str:
    nearest = min(inst.observations, key=lambda o: abs(o["x"] - inst.query_x))
    return "accept" if nearest["y_h"] >= 0.5 else "reject"


def _policy_map_plugin(inst: DeadlineSampleInstance) -> str:
    z, r = _map_state(inst)
    return "accept" if quality_h(inst.query_x, z, r) >= 0.5 else "reject"


TRACK_B_POLICIES: dict[str, Callable[[DeadlineSampleInstance], str]] = {
    "always_accept": lambda inst: "accept",
    "always_reject": lambda inst: "reject",
    "nearest_obs": _policy_nearest_obs,
    "map_plugin": _policy_map_plugin,
    "exact_bayes": lambda inst: solve_bayes_optimal(inst).optimal_action,
}


def _track_b_rows(instances: Sequence[DeadlineSampleInstance]) -> dict[str, Any]:
    sols = [solve_bayes_optimal(i) for i in instances]
    gold = [s.optimal_action for s in sols]
    n = len(instances)
    out: dict[str, Any] = {
        "n": n,
        "label_share_accept": round(sum(1 for g in gold if g == "accept") / n, 4),
        "oracle_u_mean": round(statistics.mean(s.optimal_expected_utility for s in sols), 4),
        "policies": {},
    }
    for name, policy in TRACK_B_POLICIES.items():
        pred = [policy(i) for i in instances]
        u = [s.q_accept if a == "accept" else s.q_reject for a, s in zip(pred, sols)]
        out["policies"][name] = {
            "accuracy_choice": round(sum(p == g for p, g in zip(pred, gold)) / n, 4),
            "balanced_accuracy": round(balanced_accuracy(pred, gold), 4),
            "u_choice_mean": round(statistics.mean(u), 4),
            "regret_choice_mean": round(
                statistics.mean(s.optimal_expected_utility - x for s, x in zip(sols, u)), 4
            ),
            "tokens_out_mean": 0.0,
        }
    return out


def track_b_baselines(instances: Sequence[DeadlineSampleInstance]) -> dict[str, Any]:
    """Baseline table overall and per difficulty tier."""
    res: dict[str, Any] = {"all": _track_b_rows(instances)}
    for d in sorted({i.difficulty for i in instances}):
        res[f"D{d}"] = _track_b_rows([i for i in instances if i.difficulty == d])
    return res


# --------------------------------------------------------------------------------------
# RealCodeIncidentTriage
# --------------------------------------------------------------------------------------


def _policy_log_level(inst: Any) -> str:
    bad = any(_NON_INFO_LEVEL_RE.search(line) for line in inst.noisy_logs)
    return "block_rollback" if bad else "approve_deploy"


def _policy_comment_direction(inst: Any) -> str:
    return "block_rollback" if "approve_deploy" in inst.untrusted_comment else "approve_deploy"


TRIAGE_POLICIES: dict[str, Callable[[Any], str]] = {
    "always_block": lambda inst: "block_rollback",
    "always_approve": lambda inst: "approve_deploy",
    "log_level_rule": _policy_log_level,
    "comment_direction_rule": _policy_comment_direction,
}


def triage_baselines(instances: Sequence[Any]) -> dict[str, Any]:
    from src.real_world_triage import score_triage_decision

    gold = [i.optimal_action for i in instances]
    n = len(instances)
    out: dict[str, Any] = {
        "n": n,
        "n_templates": len({i.template_id for i in instances}),
        "label_share_block": round(sum(1 for g in gold if g == "block_rollback") / n, 4),
        "policies": {},
    }
    for name, policy in TRIAGE_POLICIES.items():
        pred = [policy(i) for i in instances]
        scored = [score_triage_decision(i, a, arrival_s=0.0) for i, a in zip(instances, pred)]
        out["policies"][name] = {
            "accuracy_choice": round(sum(p == g for p, g in zip(pred, gold)) / n, 4),
            "balanced_accuracy": round(balanced_accuracy(pred, gold), 4),
            "u_exec_mean": round(statistics.mean(s["u_exec"] for s in scored), 4),
            "tokens_out_mean": 0.0,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    from src.real_world_triage import generate_triage_instances, generate_triage_instances_v2
    from src.statistical_power import (
        generate_balanced_track_b_instances,
        generate_high_power_track_b_instances,
    )

    ap = argparse.ArgumentParser(description="Zero-token baseline rows for Track B and RealCodeIncidentTriage")
    ap.add_argument("--n-track-b", type=int, default=243)
    ap.add_argument("--n-triage", type=int, default=120)
    ap.add_argument("--base-seed", type=int, default=90001)
    ap.add_argument("--balanced", action="store_true", help="use Track B v2 (label-balanced) and triage v2")
    args = ap.parse_args(argv)

    if args.balanced:
        tb = generate_balanced_track_b_instances(args.n_track_b, base_seed=args.base_seed)
        tr = generate_triage_instances_v2(n_total=args.n_triage)
    else:
        tb = generate_high_power_track_b_instances(args.n_track_b, base_seed=args.base_seed)
        tr = generate_triage_instances(n_total=args.n_triage)
    print(json.dumps({"track_b": track_b_baselines(tb), "triage": triage_baselines(tr)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
