#!/usr/bin/env python3
"""Bounded-timeout SSH/SCP wrapper & active GPU Pod hang-monitor (pure stdlib).

Eliminates silent SSH hangs on Windows PowerShell 5.1 and Linux/macOS by:
  1. Injecting mandatory OpenSSH keepalive & non-interactive flags on EVERY call
     (BatchMode=yes, ConnectTimeout=10, ServerAliveInterval=5, ServerAliveCountMax=3).
  2. Wrapping every subprocess in a hard local wall-clock timeout (`--timeout`) that
     terminates the child process deterministically with exit code 124 (never hangs).
  3. Providing `launch` (detached nohup start returning in <5s, zero fragile long pipes)
     and `monitor` (single 15s-bounded JSON health check inspecting PID, GPU util/VRAM,
     vLLM health, log freshness, heartbeat.json, and deterministic hang/error flags).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _null_known_hosts() -> str:
    return "NUL" if os.name == "nt" else "/dev/null"


def build_ssh_base_args(
    *,
    host: str,
    port: int,
    key: str,
    user: str = "root",
    connect_timeout_s: int = 10,
    server_alive_interval_s: int = 5,
    server_alive_count_max: int = 3,
    for_scp: bool = False,
) -> list[str]:
    """Construct hardened OpenSSH/SCP CLI arguments with mandatory keepalives."""
    port_flag = "-P" if for_scp else "-p"
    args = [
        "scp" if for_scp else "ssh",
        "-i",
        str(key),
        port_flag,
        str(int(port)),
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(connect_timeout_s)}",
        "-o",
        f"ServerAliveInterval={int(server_alive_interval_s)}",
        "-o",
        f"ServerAliveCountMax={int(server_alive_count_max)}",
        "-o",
        "TCPKeepAlive=yes",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={_null_known_hosts()}",
    ]
    if not for_scp:
        args.append(f"{user}@{host}")
    return args


def normalize_lf_no_bom(raw: bytes) -> bytes:
    """Strip UTF-8 BOM and convert CRLF -> LF for clean Linux bash execution."""
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    return raw.replace(b"\r\n", b"\n")


def run_bounded_cmd(
    cmd: list[str],
    *,
    timeout_s: float = 45.0,
    input_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Run a subprocess under a hard local timeout, killing it cleanly on expiry."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            input=input_bytes,
            capture_output=True,
            timeout=float(timeout_s),
            check=False,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": int(proc.returncode),
            "timed_out": False,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "stdout": proc.stdout.decode("utf-8", errors="replace"),
            "stderr": proc.stderr.decode("utf-8", errors="replace"),
        }
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "ok": False,
            "returncode": 124,
            "timed_out": True,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "stdout": out,
            "stderr": (err + f"\n[ssh_watchdog] HARD TIMEOUT after {timeout_s:.1f}s (process killed)").strip(),
        }


def evaluate_hang_state(
    snapshot: dict[str, Any],
    *,
    idle_stall_s: float = 120.0,
    hard_log_stall_s: float = 360.0,
) -> dict[str, Any]:
    """Deterministic hang & error classification from a monitor snapshot."""
    out = dict(snapshot)
    alive = bool(out.get("alive", False))
    all_done = bool(out.get("all_done", False))
    log_age_s = out.get("log_age_s")
    gpu_util = out.get("gpu_util_pct")
    last_lines = out.get("last_lines") or []
    joined_tail = "\n".join(str(x) for x in last_lines)

    hang_detected = False
    hang_reason = ""
    error_detected = False
    error_reason = ""

    if not out.get("ssh_ok", True):
        hang_detected = True
        hang_reason = f"ssh_probe_failed_rc_{out.get('ssh_rc', -1)}"
    elif alive and not all_done:
        if isinstance(log_age_s, (int, float)):
            if log_age_s > hard_log_stall_s:
                hang_detected = True
                hang_reason = f"log_frozen_{int(log_age_s)}s_gt_{int(hard_log_stall_s)}s"
            elif log_age_s > idle_stall_s and isinstance(gpu_util, (int, float)) and gpu_util <= 2:
                hang_detected = True
                hang_reason = f"log_frozen_{int(log_age_s)}s_and_gpu_idle_{gpu_util}pct"

    if not alive and not all_done and out.get("ssh_ok", True):
        error_detected = True
        error_reason = "process_exited_before_ALL_DONE"
    elif any(
        tok in joined_tail
        for tok in (
            "SMOKE_FAILED",
            "ERROR: vLLM",
            "STALL_ABORT",
            "HARD_TIMEOUT",
            "Traceback (most recent call last)",
        )
    ):
        error_detected = True
        error_reason = "fatal_marker_in_log_tail"

    out["hang_detected"] = hang_detected
    out["hang_reason"] = hang_reason
    out["error_detected"] = error_detected
    out["error_reason"] = error_reason
    return out


_REMOTE_MONITOR_PY = r"""
import json, os, subprocess, time
from pathlib import Path

pid_file = Path(os.environ.get("WD_PID_FILE", "/workspace/master.pid"))
log_file = Path(os.environ.get("WD_LOG_FILE", "/workspace/master_exec.log"))
hb_file = Path(os.environ.get("WD_HB_FILE", "/workspace/heartbeat.json"))
vllm_log = Path(os.environ.get("WD_VLLM_LOG", "/workspace/vllm_server.log"))
tar_file = Path(os.environ.get("WD_TAR_FILE", "/workspace/unified_final_complete.tar.gz"))

now = time.time()
pid = None
alive = False
if pid_file.exists():
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        alive = True
    except Exception:
        alive = False

def _file_info(p: Path):
    if not p.exists():
        return None, None
    st = p.stat()
    return int(st.st_size), round(max(0.0, now - st.st_mtime), 1)

# Pick freshest active log among master_exec.log, vllm_server.log, and stage logs under runs/unified_final/
log_candidates = [log_file, vllm_log]
runs_dir = Path("/workspace/time-sim-agents/runs/unified_final")
if runs_dir.exists():
    for extra in runs_dir.glob("*.log"):
        log_candidates.append(extra)
    for extra in runs_dir.glob("*/status.json"):
        log_candidates.append(extra)
    for extra in runs_dir.glob("*/*/status.json"):
        log_candidates.append(extra)

freshest_age = None
freshest_path = None
for cand in log_candidates:
    _, age = _file_info(cand)
    if age is not None and (freshest_age is None or age < freshest_age):
        freshest_age = age
        freshest_path = str(cand)

master_bytes, master_age = _file_info(log_file)
last_lines = []
all_done = False
if log_file.exists():
    txt = log_file.read_text(encoding="utf-8", errors="replace")
    all_done = "ALL_DONE_READY_FOR_SCP" in txt
    last_lines = [ln for ln in txt.splitlines()[-12:]]

heartbeat = None
if hb_file.exists():
    try:
        heartbeat = json.loads(hb_file.read_text(encoding="utf-8"))
    except Exception:
        heartbeat = {"raw": hb_file.read_text(encoding="utf-8", errors="replace")[:300]}

gpu_util = None
vram_used = None
vram_total = None
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
        timeout=5,
        text=True,
    ).strip().splitlines()[0]
    parts = [p.strip() for p in out.split(",")]
    gpu_util = int(float(parts[0]))
    vram_used = int(float(parts[1]))
    vram_total = int(float(parts[2]))
except Exception:
    pass

vllm_healthy = False
try:
    r = subprocess.run(["curl", "-fsS", "--max-time", "2", "http://127.0.0.1:8000/health"], capture_output=True, timeout=4)
    vllm_healthy = r.returncode == 0
except Exception:
    pass

tar_bytes, _ = _file_info(tar_file)

print(json.dumps({
    "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
    "pid": pid,
    "alive": alive,
    "all_done": all_done,
    "vllm_healthy": vllm_healthy,
    "gpu_util_pct": gpu_util,
    "vram_used_mib": vram_used,
    "vram_total_mib": vram_total,
    "log_bytes": master_bytes,
    "master_log_age_s": master_age,
    "log_age_s": freshest_age,
    "freshest_file": freshest_path,
    "tar_bytes": tar_bytes,
    "heartbeat": heartbeat,
    "last_lines": last_lines,
}, ensure_ascii=False))
"""


def cmd_exec(args: argparse.Namespace) -> int:
    ssh_cmd = build_ssh_base_args(host=args.host, port=args.port, key=args.key, user=args.user)
    input_bytes: bytes | None = None
    if args.script_file:
        raw = Path(args.script_file).read_bytes()
        input_bytes = normalize_lf_no_bom(raw)
        ssh_cmd.append("bash -s")
    else:
        ssh_cmd.append(args.cmd)
    res = run_bounded_cmd(ssh_cmd, timeout_s=args.timeout, input_bytes=input_bytes)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        if res["stdout"]:
            sys.stdout.write(res["stdout"])
        if res["stderr"]:
            sys.stderr.write(res["stderr"] + ("\n" if not res["stderr"].endswith("\n") else ""))
    return int(res["returncode"])


def cmd_transfer(args: argparse.Namespace, *, direction: str) -> int:
    scp_cmd = build_ssh_base_args(host=args.host, port=args.port, key=args.key, user=args.user, for_scp=True)
    remote = f"{args.user}@{args.host}:{args.remote}"
    if direction == "upload":
        scp_cmd.extend([args.local, remote])
    else:
        Path(args.local).parent.mkdir(parents=True, exist_ok=True)
        scp_cmd.extend([remote, args.local])
    res = run_bounded_cmd(scp_cmd, timeout_s=args.timeout)
    if direction == "download" and res["ok"] and Path(args.local).exists():
        res["local_bytes"] = Path(args.local).stat().st_size
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return int(res["returncode"])


def cmd_launch(args: argparse.Namespace) -> int:
    # Step 1: Write LF-normalized script directly onto Pod without BOM/quoting bugs
    if args.local_script:
        raw = normalize_lf_no_bom(Path(args.local_script).read_bytes())
        ssh_put = build_ssh_base_args(host=args.host, port=args.port, key=args.key, user=args.user)
        ssh_put.append(f"cat > {args.remote_script} && chmod +x {args.remote_script}")
        r_put = run_bounded_cmd(ssh_put, timeout_s=30.0, input_bytes=raw)
        if not r_put["ok"]:
            print(json.dumps({"stage": "upload_script", **r_put}, indent=2, ensure_ascii=False))
            return int(r_put["returncode"])

    # Step 2: Launch detached with closed stdin/stdout/stderr so SSH returns in <3s
    launch_cmd = (
        f"rm -f {args.pid_file}; "
        f"nohup bash {args.remote_script} < /dev/null > {args.log_file} 2>&1 & "
        f"PID=$!; echo $PID > {args.pid_file}; sleep 1; "
        f"if kill -0 $PID 2>/dev/null; then echo LAUNCHED_PID=$PID; else echo LAUNCH_DIED_EARLY; tail -n 30 {args.log_file}; exit 1; fi"
    )
    ssh_run = build_ssh_base_args(host=args.host, port=args.port, key=args.key, user=args.user)
    ssh_run.append(launch_cmd)
    res = run_bounded_cmd(ssh_run, timeout_s=args.timeout)
    print(json.dumps({"stage": "launch", **res}, indent=2, ensure_ascii=False))
    return int(res["returncode"])


def cmd_monitor(args: argparse.Namespace) -> int:
    env_prefix = (
        f"WD_PID_FILE={args.pid_file} "
        f"WD_LOG_FILE={args.log_file} "
        f"WD_HB_FILE={args.hb_file} "
        f"WD_VLLM_LOG={args.vllm_log} "
        f"WD_TAR_FILE={args.tar_file}"
    )
    ssh_cmd = build_ssh_base_args(host=args.host, port=args.port, key=args.key, user=args.user)
    ssh_cmd.append(f"{env_prefix} python3 -")
    res = run_bounded_cmd(ssh_cmd, timeout_s=args.timeout, input_bytes=_REMOTE_MONITOR_PY.encode("utf-8"))
    if not res["ok"]:
        snap = evaluate_hang_state(
            {
                "ssh_ok": False,
                "ssh_rc": res["returncode"],
                "timed_out": res["timed_out"],
                "elapsed_s": res["elapsed_s"],
                "stderr": res["stderr"][-400:],
            },
            idle_stall_s=args.idle_stall_s,
            hard_log_stall_s=args.hard_log_stall_s,
        )
        print(json.dumps(snap, indent=2, ensure_ascii=False))
        return int(res["returncode"] or 1)

    try:
        raw_snap = json.loads(res["stdout"].strip().splitlines()[-1])
    except Exception as exc:
        snap = evaluate_hang_state(
            {"ssh_ok": False, "ssh_rc": 2, "parse_error": str(exc), "stdout": res["stdout"][-400:]},
            idle_stall_s=args.idle_stall_s,
            hard_log_stall_s=args.hard_log_stall_s,
        )
        print(json.dumps(snap, indent=2, ensure_ascii=False))
        return 2

    raw_snap["ssh_ok"] = True
    raw_snap["probe_elapsed_s"] = res["elapsed_s"]
    snap = evaluate_hang_state(
        raw_snap,
        idle_stall_s=args.idle_stall_s,
        hard_log_stall_s=args.hard_log_stall_s,
    )
    print(json.dumps(snap, indent=2, ensure_ascii=False))
    if snap["hang_detected"]:
        return 125
    if snap["error_detected"]:
        return 2
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="subcmd", required=True)

    def _add_conn(sp: argparse.ArgumentParser, default_timeout: float) -> None:
        sp.add_argument("--host", required=True)
        sp.add_argument("--port", type=int, required=True)
        sp.add_argument("--key", default=str(Path.home() / ".ssh" / "id_ed25519_runpod"))
        sp.add_argument("--user", default="root")
        sp.add_argument("--timeout", type=float, default=default_timeout)

    sp_exec = sub.add_parser("exec", help="Run a bounded one-shot SSH command or local bash script")
    _add_conn(sp_exec, 45.0)
    grp = sp_exec.add_mutually_exclusive_group(required=True)
    grp.add_argument("--cmd", help="Remote shell command")
    grp.add_argument("--script-file", help="Local bash script streamed LF-cleanly to remote bash -s")
    sp_exec.add_argument("--json", action="store_true")

    sp_up = sub.add_parser("upload", help="Bounded SCP upload")
    _add_conn(sp_up, 120.0)
    sp_up.add_argument("--local", required=True)
    sp_up.add_argument("--remote", required=True)

    sp_dn = sub.add_parser("download", help="Bounded SCP download")
    _add_conn(sp_dn, 180.0)
    sp_dn.add_argument("--remote", required=True)
    sp_dn.add_argument("--local", required=True)

    sp_launch = sub.add_parser("launch", help="Upload & launch remote bash script detached (returns <5s)")
    _add_conn(sp_launch, 30.0)
    sp_launch.add_argument("--local-script", default="")
    sp_launch.add_argument("--remote-script", default="/workspace/time-sim-agents/scripts/runpod_master_exec.sh")
    sp_launch.add_argument("--pid-file", default="/workspace/master.pid")
    sp_launch.add_argument("--log-file", default="/workspace/master_exec.log")

    sp_mon = sub.add_parser("monitor", help="15s-bounded Pod health & hang detection snapshot")
    _add_conn(sp_mon, 20.0)
    sp_mon.add_argument("--pid-file", default="/workspace/master.pid")
    sp_mon.add_argument("--log-file", default="/workspace/master_exec.log")
    sp_mon.add_argument("--hb-file", default="/workspace/heartbeat.json")
    sp_mon.add_argument("--vllm-log", default="/workspace/vllm_server.log")
    sp_mon.add_argument("--tar-file", default="/workspace/unified_final_complete.tar.gz")
    sp_mon.add_argument("--idle-stall-s", type=float, default=120.0)
    sp_mon.add_argument("--hard-log-stall-s", type=float, default=360.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.subcmd == "exec":
        return cmd_exec(args)
    if args.subcmd == "upload":
        return cmd_transfer(args, direction="upload")
    if args.subcmd == "download":
        return cmd_transfer(args, direction="download")
    if args.subcmd == "launch":
        return cmd_launch(args)
    if args.subcmd == "monitor":
        return cmd_monitor(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
