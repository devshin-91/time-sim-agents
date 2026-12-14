"""Confirmatory hypothesis analyzer (paired bootstrap + Holm-Bonferroni, Section 2.6–2.7)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.metrics import bootstrap_ci, holm_adjust, required_n_per_cell


def load_run_summaries(runs_dir: Path) -> dict[str, dict[str, Any]]:
    by_arm: dict[str, dict[str, Any]] = {}
    for summary_path in sorted(runs_dir.glob("*/summary.json")):
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        if data.get("valid", False):
            arm_id = data["arm"]["arm_id"]
            by_arm[arm_id] = data
    return by_arm


def _paired_values(arm_a: dict[str, Any], arm_b: dict[str, Any], metric: str) -> tuple[list[float], list[float]]:
    map_a = {ep["instance_id"]: float(ep.get(metric, 0.0)) for ep in arm_a.get("episodes", [])}
    map_b = {ep["instance_id"]: float(ep.get(metric, 0.0)) for ep in arm_b.get("episodes", [])}
    common = sorted(set(map_a) & set(map_b))
    return [map_a[k] for k in common], [map_b[k] for k in common]


def analyze(runs_dir: Path, prereg_path: Path, n_boot: int = 10_000, pilot_mode: bool = False) -> str:
    by_arm = load_run_summaries(runs_dir)
    prereg = yaml.safe_load(prereg_path.read_text(encoding="utf-8"))

    lines = [
        "# Time-Dilated AI Experiment Confirmatory Report",
        "",
        "## 1. Arm Summary",
        "",
        "| Arm | Track | Valid | Score Mean | Executed Utility | Anytime Index | Measured σ̂ | Tokens Out | TPOT p50 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm_id, data in sorted(by_arm.items()):
        lines.append(
            f"| `{arm_id}` | {data['arm']['track']} | {data['valid']} | "
            f"{data['score_mean']:.4f} | {data['executed_utility_mean']:.4f} | "
            f"{data['anytime_index_mean']:.4f} | {data['sigma_hat']:.2f} | "
            f"{data['tokens_out_total']} | {data['tpot_p50']:.2f} |"
        )

    lines.extend(["", "## 2. Pre-Registered Confirmatory Contrasts (Holm–Bonferroni)", ""])
    rows = []
    raw_ps = []
    for hid, spec in prereg.get("hypotheses", {}).items():
        contrast = str(spec["contrast"])
        metric = str(spec["metric"])
        direction = str(spec["direction"])
        parts = [p.strip() for p in contrast.replace("!=", "|").replace(">", "|").replace("<", "|").split("|")]
        if len(parts) != 2 or parts[0] not in by_arm or parts[1] not in by_arm:
            rows.append((hid, contrast, metric, direction, None))
            continue
        va, vb = _paired_values(by_arm[parts[0]], by_arm[parts[1]], metric)
        if not va:
            rows.append((hid, contrast, metric, direction, None))
            continue
        res = bootstrap_ci(va, paired_with=vb, n=n_boot, alpha=0.05, seed=42)
        p_raw = (
            res["p_value_gt_zero"] if direction == ">"
            else res["p_value_lt_zero"] if direction == "<"
            else res["p_value_two_sided"]
        )
        raw_ps.append(p_raw)
        rows.append((hid, contrast, metric, direction, (res, p_raw, len(va))))

    adj_ps = holm_adjust(raw_ps)
    adj_iter = iter(adj_ps)

    lines.append("| Hypothesis | Contrast | Metric | n | Diff (A-B) | 95% CI | p (raw) | p (Holm) |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for hid, contrast, metric, direction, payload in rows:
        if payload is None:
            lines.append(f"| {hid} | `{contrast}` | `{metric}` | 0 | N/A | N/A | N/A | N/A |")
            continue
        res, p_raw, n_obs = payload
        p_adj = next(adj_iter)
        lines.append(
            f"| {hid} | `{contrast}` | `{metric}` | {n_obs} | "
            f"{res['estimate']:+.4f} | [{res['ci_low']:+.4f}, {res['ci_high']:+.4f}] | "
            f"{p_raw:.4f} | {p_adj:.4f} |"
        )

    if pilot_mode:
        lines.extend(["", "## 3. Pilot Go / No-Go Decision Gate", ""])
        signals = 0
        for hid, a_name, b_name, metric in (
            ("H1 (Track A: 10x vs 1x)", "A2_sim10_guided", "A0_online", "executed_utility"),
            ("H2 (Track A: guided vs random)", "A2_sim10_guided", "A3_sim10_random", "executed_utility"),
            ("H4 (Track B: tight vs 1x verify)", "B3_clock_10x_tight", "B1_clock_1x", "verify_count"),
        ):
            if a_name in by_arm and b_name in by_arm:
                va, vb = _paired_values(by_arm[a_name], by_arm[b_name], metric)
                if len(va) >= 2:
                    diffs = np.asarray(va) - np.asarray(vb)
                    mean_d = float(np.mean(diffs))
                    sd_d = float(np.std(diffs, ddof=1))
                    n_req = required_n_per_cell(max(sd_d, 1e-4), max(abs(mean_d), 0.05)) if abs(mean_d) >= 0.02 else 9999
                    clear = abs(mean_d) >= 0.05 and (sd_d == 0.0 or abs(mean_d) / sd_d >= 0.35)
                    if clear:
                        signals += 1
                    lines.append(
                        f"- **{hid}**: mean Δ = `{mean_d:+.4f}`, σ_d = `{sd_d:.4f}`, "
                        f"est. `n_per_cell` = `{n_req}` → **{'SIGNAL' if clear else 'WEAK/NULL'}**"
                    )
        verdict = "GO (proceed to sealed test.json core run)" if signals >= 1 else "NO-GO / STOP (no clear pilot effect; save GPU budget)"
        lines.append(f"\n**Pilot Verdict:** `{verdict}`")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze completed time-sim-agents runs")
    parser.add_argument("--runs-dir", required=True)
    parser.add_argument("--prereg", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    md = analyze(Path(args.runs_dir), Path(args.prereg), n_boot=args.n_boot, pilot_mode=args.pilot)
    Path(args.out).write_text(md, encoding="utf-8")
    print(f"Wrote report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
