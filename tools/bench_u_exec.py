"""Microbenchmark for the u_exec budget of sandboxed POT.

It measures three components on the local machine:

- compute: in-process execution of a 42-state Bayesian loop (the arithmetic floor)
- spawn:   a bare ``python -I -S -c pass`` subprocess (the process floor)
- sandbox: a subprocess that runs the same loop with the ASTSandbox-style prelude
           and prints RESULT as JSON (compute + spawn + JSON round-trip)

It does NOT measure vLLM grammar-mask latency (needs the GPU pod) or the network.
Use it to size the ``exec_ms`` term of ExecTiming before a RunPod run.

Usage:
    python deliverable/time-sim-agents/tools/bench_u_exec.py --repeat 30
    python deliverable/time-sim-agents/tools/bench_u_exec.py --repeat 30 --deadline-s 1.0
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from constrained_pot import ExecTiming, _percentile, evaluate_u_exec_gates  # noqa: E402

POT_PROGRAM = """
logw = []
for z in Z_GRID:
    for r in R_GRID:
        lw = 0.0
        for o in OBS:
            mh = h(o["x"], z, r)
            lw = lw - 0.5 * ((o["y_h"] - mh) / o["s_h"]) ** 2
            lw = lw - 0.5 * ((o["y_dist"] - abs(z - o["x"])) / o["s_d"]) ** 2
        logw.append(lw)
mx = max(logw)
w = [exp(v - mx) for v in logw]
tot = sum(w)
p = [v / tot for v in w]
pg = 0.0
k = 0
for z in Z_GRID:
    for r in R_GRID:
        pg = pg + p[k] * h(QUERY_X, z, r)
        k = k + 1
post = []
for k in range(21):
    post.append([p[2 * k], p[2 * k + 1]])
RESULT = {"posterior": post, "p_good": pg, "decision": "accept" if pg >= 0.5 else "reject", "confidence": max(pg, 1.0 - pg)}
"""

PRELUDE = """
import math as _b_math
import json as _b_json
Z_GRID = {z_grid!r}
R_GRID = [1.5, 3.0]
OBS = {obs!r}
QUERY_X = {query_x!r}
def h(x, z, r):
    return 0.98 * _b_math.exp(-r * (x - z) ** 2)
exp = _b_math.exp
log = _b_math.log
sqrt = _b_math.sqrt
pi = _b_math.pi
"""

OBS = [
    {"x": -0.4, "y_h": 0.83, "y_dist": 0.25, "s_h": 0.10, "s_d": 0.10},
    {"x": 0.2, "y_h": 0.90, "y_dist": 0.10, "s_h": 0.12, "s_d": 0.12},
    {"x": 0.6, "y_h": 0.70, "y_dist": 0.35, "s_h": 0.20, "s_d": 0.20},
    {"x": -0.1, "y_h": 0.88, "y_dist": 0.15, "s_h": 0.15, "s_d": 0.15},
    {"x": 0.9, "y_h": 0.60, "y_dist": 0.45, "s_h": 0.30, "s_d": 0.30},
]
Z_GRID = [round(-1.0 + 0.1 * i, 1) for i in range(21)]
QUERY_X = -1.0


def _namespace() -> dict:
    ns: dict = {}
    exec(PRELUDE.format(z_grid=Z_GRID, obs=OBS, query_x=QUERY_X), ns)  # noqa: S102 - fixed local program
    return ns


def _run_in_process() -> float:
    ns = _namespace()
    exec(POT_PROGRAM, ns)  # noqa: S102 - fixed local program
    return float(ns["RESULT"]["p_good"])


def _run_subprocess(program: str) -> float:
    with tempfile.TemporaryDirectory(prefix="bench_u_exec_") as tmp:
        path = Path(tmp) / "prog.py"
        path.write_text(program, encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(path)],
            capture_output=True, text=True, timeout=10,
        )
        elapsed = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr else "subprocess failed")
        return elapsed


def _time_many(fn, repeat: int) -> list[float]:
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=30)
    ap.add_argument("--deadline-s", type=float, default=None, help="optional task deadline for gate evaluation")
    args = ap.parse_args()

    # warm up imports and the OS file cache
    _run_in_process()
    _run_subprocess("pass\n")
    _run_subprocess(PRELUDE.format(z_grid=Z_GRID, obs=OBS, query_x=QUERY_X) + POT_PROGRAM + "\nprint(_b_json.dumps(RESULT))\n")

    compute = _time_many(_run_in_process, args.repeat)
    spawn = _time_many(lambda: _run_subprocess("pass\n"), args.repeat)
    sandbox = _time_many(
        lambda: _run_subprocess(PRELUDE.format(z_grid=Z_GRID, obs=OBS, query_x=QUERY_X) + POT_PROGRAM + "\nprint(_b_json.dumps(RESULT))\n"),
        args.repeat,
    )

    def row(name: str, vals: list[float]) -> dict:
        return {
            "name": name,
            "n": len(vals),
            "p50_ms": round(_percentile(vals, 50), 3),
            "p95_ms": round(_percentile(vals, 95), 3),
            "p99_ms": round(_percentile(vals, 99), 3),
            "mean_ms": round(sum(vals) / len(vals), 3),
        }

    rows = [row("compute", compute), row("spawn", spawn), row("sandbox", sandbox)]
    print(f"{'component':10s} {'n':>4s} {'p50':>9s} {'p95':>9s} {'p99':>9s} {'mean':>9s}")
    for r in rows:
        print(f"{r['name']:10s} {r['n']:4d} {r['p50_ms']:9.3f} {r['p95_ms']:9.3f} {r['p99_ms']:9.3f} {r['mean_ms']:9.3f}")

    out: dict = {"rows": rows, "note": "local host only; no vLLM mask latency, no network"}
    if args.deadline_s is not None:
        timings = [ExecTiming(wall_ms=0.0, exec_ms=v, deadline_s=args.deadline_s) for v in sandbox]
        out["gates"] = evaluate_u_exec_gates(timings)
        print("\ngates (exec only, deadline=%.2fs): %s" % (args.deadline_s, json.dumps(out["gates"], sort_keys=True)))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
