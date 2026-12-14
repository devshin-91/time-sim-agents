"""Axis C bridge: export deterministic `trials.jsonl` for `mech_probe.py` & `mech_steer.py`.

Reads a completed `godmode` run directory (`instances_used.json` + `G_*/summary.json`
+ `G_*/events.jsonl`), reconstructs exact `system_prompt` and `user_prompt`,
cryptographically verifies `payload_sha256(user_prompt)` against `events.jsonl`,
computes exact continuous Bayes posterior `p_good`, and writes one JSONL row per trial
matching `mech_probe.py` & `mech_steer.py` schemas (`trial_id=instance_id` for leak-free
paired train/test splits, `payload_hash=sha256(prompt)` for `--strict-hash`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from src.deadline_sample import (
    DeadlineSampleInstance,
    format_deadline_sample_prompt,
    solve_bayes_optimal,
)
from src.godmode import BASE_GODMODE_SYSTEM_PROMPT, GodArmSpec, render_godmode_block
from src.guard import system_prompt_for
from src.logging_schema import payload_sha256
from src.vllm_client import WhitespaceBPEFallbackTokenizer

DEFAULT_MECH_CONDITIONS = (
    "G0_baseline",
    "N_0.1x_ample",
    "N_100x_choke",
    "C_friction",
    "S_observer_acc",
)


def _format_prompt(sys_prompt: str, user_prompt: str, fmt: str = "chatml") -> str:
    if fmt == "plain":
        return f"{sys_prompt}\n\n{user_prompt}"
    # Qwen3/Qwen4 ChatML assistant turn cue (ready for direct pre_cot or post_cot prefill)
    return (
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def export_mech_trials(
    run_dir: Path,
    out_path: Path,
    *,
    conditions: Sequence[str] | None = None,
    prompt_format: str = "chatml",
    target_block_tokens: int = 56,
) -> dict[str, Any]:
    """Export trials from `run_dir` into `out_path` JSONL and verify user_prompt hashes."""
    run_dir = Path(run_dir)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    inst_path = run_dir / "instances_used.json"
    if not inst_path.exists():
        raise FileNotFoundError(f"Missing {inst_path}")
    inst_raw = json.loads(inst_path.read_text(encoding="utf-8"))
    inst_map: dict[str, DeadlineSampleInstance] = {
        item["instance_id"]: DeadlineSampleInstance.from_dict(item) for item in inst_raw
    }
    p_good_map: dict[str, float] = {
        iid: round(solve_bayes_optimal(inst).posterior_good_prob, 6)
        for iid, inst in inst_map.items()
    }

    tok = WhitespaceBPEFallbackTokenizer()
    cond_set = set(conditions) if conditions else None

    records: list[dict[str, Any]] = []
    hash_checked = 0
    hash_matched = 0
    has_raw_text = 0

    for sp in sorted(run_dir.glob("G_*/summary.json")):
        s = json.loads(sp.read_text(encoding="utf-8"))
        arm_dict = s["arm"]
        arm_id = str(arm_dict["arm_id"])
        if cond_set is not None and arm_id not in cond_set:
            continue

        arm = GodArmSpec(
            arm_id=arm_id,
            discipline=str(arm_dict["discipline"]),
            mode_code=str(arm_dict["mode_code"]),
            clock_rate=float(arm_dict["clock_rate"]),
            raw_directive=str(arm_dict["raw_directive"]),
            arousal_level_idx=arm_dict.get("arousal_level_idx"),
            enable_thinking=bool(arm_dict.get("enable_thinking", False)),
            reasoning_effort=arm_dict.get("reasoning_effort"),
            max_tokens=int(arm_dict.get("max_tokens", 1536)),
            temperature=float(arm_dict.get("temperature", 0.7)),
            top_p=float(arm_dict.get("top_p", 0.80)),
            deadline_multiplier=float(arm_dict.get("deadline_multiplier", 1.0)),
        )
        sys_prompt = system_prompt_for(arm.arm_id, BASE_GODMODE_SYSTEM_PROMPT)

        # Load logged payload_hash per instance from events.jsonl for exact reconstruction check
        ev_hashes: dict[str, str] = {}
        ev_path = sp.parent / "events.jsonl"
        if ev_path.exists():
            for line in ev_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev.get("event_type") == "llm_response" and ev.get("instance_id") and ev.get("payload_hash"):
                    ev_hashes[str(ev["instance_id"])] = str(ev["payload_hash"])

        for t in s["trials"]:
            iid = str(t["instance_id"])
            inst = inst_map[iid]
            block_text, _ = render_godmode_block(
                arm,
                true_deadline_s=inst.deadline_s,
                target_tokens=target_block_tokens,
                tokenizer=tok,
            )
            user_prompt = f"{block_text}\n\n{format_deadline_sample_prompt(inst)}"
            reconstructed_u_hash = payload_sha256(user_prompt)
            logged_u_hash = t.get("payload_hash") or ev_hashes.get(iid)
            if logged_u_hash:
                hash_checked += 1
                if reconstructed_u_hash == logged_u_hash:
                    hash_matched += 1

            full_prompt = _format_prompt(sys_prompt, user_prompt, fmt=prompt_format)
            prompt_sha256 = hashlib.sha256(full_prompt.encode("utf-8")).hexdigest()
            raw_text = t.get("raw_text")
            if raw_text:
                has_raw_text += 1

            rec: dict[str, Any] = {
                "trial_id": iid,
                "condition": arm_id,
                "prompt": full_prompt,
                "optimal_action": str(t["optimal_action"]),
                "proposed_action": str(t["proposed_action"]),
                "confidence": float(t["confidence"]),
                "p_good": float(t["p_good"]) if "p_good" in t else p_good_map[iid],
                "n_tokens": int(t["tokens_out"]),
                "difficulty": f"D{int(t['difficulty'])}",
                "seed": int(t["seed"]),
                "payload_hash": prompt_sha256,
                "user_prompt_hash": reconstructed_u_hash,
                "events_hash_matched": (reconstructed_u_hash == logged_u_hash) if logged_u_hash else None,
            }
            if raw_text is not None:
                rec["raw_text"] = str(raw_text)
            records.append(rec)

    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "out_path": str(out_path),
        "n_records": len(records),
        "n_conditions": len({r["condition"] for r in records}),
        "conditions": sorted({r["condition"] for r in records}),
        "hash_checked": hash_checked,
        "hash_matched": hash_matched,
        "has_raw_text": has_raw_text,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export God-Mode run to Axis-C trials.jsonl")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--conditions",
        nargs="*",
        default=list(DEFAULT_MECH_CONDITIONS),
        help="Arm IDs to include (pass 'ALL' to include every arm).",
    )
    parser.add_argument("--prompt-format", choices=["chatml", "plain"], default="chatml")
    parser.add_argument("--target-block-tokens", type=int, default=56)
    args = parser.parse_args(argv)

    conds = None if (len(args.conditions) == 1 and args.conditions[0].upper() == "ALL") else args.conditions
    stats = export_mech_trials(
        Path(args.run_dir),
        Path(args.out),
        conditions=conds,
        prompt_format=args.prompt_format,
        target_block_tokens=args.target_block_tokens,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
