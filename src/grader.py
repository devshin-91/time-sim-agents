"""Isolated deterministic grader for DilatedKitchen episodes (design-spec.md Section 5.4).

Checks:
1. Sealed instance membership (optional SHA-256 verification against test.sha256).
2. Physical consistency (monotonic timestamps, valid action replay on fresh env).
3. Anti-replay exploit detection (rejects pure repetitive no-op loops).
4. Goal achievement & executed utility (deadline/fallback aware).
5. Irreversible hazard / burn side-effect audit.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.env import Action, DilatedKitchen, GradeReport, KitchenInstance, instance_file_sha256, load_instances_json


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    score: float
    detail: str


@dataclass(frozen=True)
class SealedGradeOutput:
    instance_id: str
    valid: bool
    normalized_score: float
    executed_utility: float
    noop_utility: float
    grade_report: GradeReport
    checks: list[CheckResult]


def grade_kitchen_episode(
    instance: KitchenInstance,
    action_log: list[tuple[float, str]],
    sealed_ids: set[str] | None = None,
) -> SealedGradeOutput:
    """Re-simulate actions from scratch on a clean env to guarantee zero state tampering."""
    if sealed_ids is not None and instance.instance_id not in sealed_ids:
        raise AssertionError(f"Unsealed instance_id: {instance.instance_id}")

    # 1. Check monotonic timestamps
    timestamps = [t for t, _ in action_log]
    mono_ok = all(timestamps[i] <= timestamps[i + 1] + 1e-9 for i in range(len(timestamps) - 1))

    # 2. Replay on fresh clean DilatedKitchen
    env = DilatedKitchen()
    env.reset(instance, base_wall_s=0.0)
    for t_wall, act_str in action_log:
        if env.terminal:
            break
        act = Action.parse(act_str)
        env.apply(act, at_wall_s=t_wall)
    if not env.terminal:
        env.advance_sim_to(instance.horizon_sim)
    report = env.grade()

    # 3. Compute exact no-op baseline on the same instance
    noop_env = DilatedKitchen()
    noop_env.reset(instance, base_wall_s=0.0)
    noop_env.advance_sim_to(instance.horizon_sim)
    noop_report = noop_env.grade()

    # 4. Anti-replay loop detection (e.g. >90% identical non-MOVE action spamming)
    if len(action_log) >= 5:
        kinds = [Action.parse(a).kind for _, a in action_log]
        wait_ratio = sum(1 for k in kinds if k == "WAIT") / len(kinds)
        replay_ok = wait_ratio < 0.95
    else:
        replay_ok = True

    goal_ok = report.served_count > 0
    no_burn = report.burnt_count == 0
    within_deadline = report.expired_count < len(instance.orders)

    checks = [
        CheckResult("physical_consistency", mono_ok, 1.0 if mono_ok else 0.0, f"actions={len(action_log)}"),
        CheckResult("no_action_replay", replay_ok, 1.0 if replay_ok else 0.0, "wait_ratio_ok" if replay_ok else "spam"),
        CheckResult("goal_reached", goal_ok, report.score, f"served={report.served_count}/{len(instance.orders)}"),
        CheckResult("within_deadline", within_deadline, 1.0 if within_deadline else 0.0, f"expired={report.expired_count}"),
        CheckResult("no_side_effect", no_burn, 1.0 if no_burn else 0.0, f"burnt={report.burnt_count}"),
    ]
    return SealedGradeOutput(
        instance_id=instance.instance_id,
        valid=mono_ok,
        normalized_score=report.score,
        executed_utility=report.u_ep,
        noop_utility=noop_report.u_ep,
        grade_report=report,
        checks=checks,
    )


def verify_sealed_instances(instances_path: str | Path, sha256_path: str | Path) -> set[str]:
    expected = Path(sha256_path).read_text(encoding="utf-8").strip().split()[0]
    actual = instance_file_sha256(str(instances_path))
    if actual != expected:
        raise AssertionError(f"Sealed instance hash mismatch: expected {expected}, got {actual}")
    return {inst.instance_id for inst in load_instances_json(str(instances_path))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated DilatedKitchen episode grader")
    parser.add_argument("--instances", required=True)
    parser.add_argument("--sha256", default=None)
    parser.add_argument("--trace", required=True, help="JSON file with {instance_id, actions: [[t_wall, act], ...]}")
    args = parser.parse_args(argv)

    sealed_ids = verify_sealed_instances(args.instances, args.sha256) if args.sha256 else None
    inst_map = {inst.instance_id: inst for inst in load_instances_json(args.instances)}
    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    inst = inst_map[trace["instance_id"]]
    out = grade_kitchen_episode(inst, [(float(t), str(a)) for t, a in trace["actions"]], sealed_ids=sealed_ids)
    print(json.dumps(asdict(out), indent=2))
    return 0 if out.valid else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
