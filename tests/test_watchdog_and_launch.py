"""Anti-hang SSH watchdog & Qwen4 RunPod launch/master script verification suite."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import ssh_watchdog as wd


def test_ssh_and_scp_args_enforce_keepalive_and_batch_mode() -> None:
    ssh_args = wd.build_ssh_base_args(host="1.2.3.4", port=22222, key="/tmp/k", for_scp=False)
    assert ssh_args[0] == "ssh"
    assert "-p" in ssh_args and "22222" in ssh_args
    assert "BatchMode=yes" in ssh_args
    assert "ConnectTimeout=10" in ssh_args
    assert "ServerAliveInterval=5" in ssh_args
    assert "ServerAliveCountMax=3" in ssh_args
    assert "TCPKeepAlive=yes" in ssh_args
    assert ssh_args[-1] == "root@1.2.3.4"

    scp_args = wd.build_ssh_base_args(host="1.2.3.4", port=22222, key="/tmp/k", for_scp=True)
    assert scp_args[0] == "scp"
    assert "-P" in scp_args and "22222" in scp_args
    assert "BatchMode=yes" in scp_args
    assert "ConnectTimeout=10" in scp_args


def test_normalize_lf_strips_bom_and_crlf() -> None:
    raw = b"\xef\xbb\xbf#!/usr/bin/env bash\r\necho hi\r\n"
    cleaned = wd.normalize_lf_no_bom(raw)
    assert cleaned == b"#!/usr/bin/env bash\necho hi\n"
    assert not cleaned.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in cleaned


def test_run_bounded_cmd_kills_hanging_process_deterministically() -> None:
    # Spawn a genuinely hanging Python child and prove hard timeout kills it in <3s with rc=124.
    t0 = time.monotonic()
    res = wd.run_bounded_cmd([sys.executable, "-c", "import time; time.sleep(30)"], timeout_s=0.6)
    elapsed = time.monotonic() - t0
    assert res["ok"] is False
    assert res["timed_out"] is True
    assert res["returncode"] == 124
    assert elapsed < 3.0
    assert "HARD TIMEOUT" in res["stderr"]

    # Also prove normal fast command succeeds with rc=0
    ok_res = wd.run_bounded_cmd([sys.executable, "-c", "print('WATCHDOG_OK')"], timeout_s=5.0)
    assert ok_res["ok"] is True
    assert ok_res["returncode"] == 0
    assert ok_res["timed_out"] is False
    assert "WATCHDOG_OK" in ok_res["stdout"]


def test_evaluate_hang_state_matrix() -> None:
    # 1) Healthy running job
    s1 = wd.evaluate_hang_state({"ssh_ok": True, "alive": True, "all_done": False, "log_age_s": 12, "gpu_util_pct": 88, "last_lines": ["running"]})
    assert not s1["hang_detected"] and not s1["error_detected"]

    # 2) Frozen log + idle GPU -> hang detected
    s2 = wd.evaluate_hang_state({"ssh_ok": True, "alive": True, "all_done": False, "log_age_s": 145, "gpu_util_pct": 0, "last_lines": ["waiting"]})
    assert s2["hang_detected"] is True
    assert "gpu_idle" in s2["hang_reason"]

    # 3) Spin-lock: GPU busy but log completely frozen > 360s -> hang detected
    s3 = wd.evaluate_hang_state({"ssh_ok": True, "alive": True, "all_done": False, "log_age_s": 400, "gpu_util_pct": 99, "last_lines": ["spin"]})
    assert s3["hang_detected"] is True
    assert "log_frozen_400s" in s3["hang_reason"]

    # 4) SSH probe failure -> hang detected
    s4 = wd.evaluate_hang_state({"ssh_ok": False, "ssh_rc": 124})
    assert s4["hang_detected"] is True
    assert "ssh_probe_failed" in s4["hang_reason"]

    # 5) Premature exit before ALL_DONE -> error detected
    s5 = wd.evaluate_hang_state({"ssh_ok": True, "alive": False, "all_done": False, "last_lines": ["SMOKE_FAILED"]})
    assert s5["error_detected"] is True

    # 6) Clean completion -> neither hang nor error
    s6 = wd.evaluate_hang_state({"ssh_ok": True, "alive": False, "all_done": True, "log_age_s": 600, "gpu_util_pct": 0, "last_lines": ["ALL_DONE_READY_FOR_SCP"]})
    assert not s6["hang_detected"] and not s6["error_detected"]


def test_runpod_launch_and_master_scripts_lf_preflight_and_stall_guards() -> None:
    launch_p = ROOT / "scripts" / "runpod_vllm_launch.sh"
    master_p = ROOT / "scripts" / "runpod_master_exec.sh"

    for p in (launch_p, master_p):
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{p.name} must not have UTF-8 BOM"
        assert b"\r\n" not in raw, f"{p.name} must use strict LF line endings"

    launch_txt = launch_p.read_text(encoding="utf-8")
    for token in (
        "VLLM_USE_RUST_FRONTEND",
        "Qwen4MoeForConditionalGeneration",
        "qwen4_moe",
        "--max-logprobs",
        "--trust-remote-code",
        "--language-model-only",
        "STARTUP_STALL_S",
        "STALL_ABORT",
    ):
        assert token in launch_txt, f"Missing {token!r} in runpod_vllm_launch.sh"

    master_txt = master_p.read_text(encoding="utf-8")
    for token in (
        "VLLM_USE_RUST_FRONTEND=1",
        "Qwen4MoeForConditionalGeneration",
        "qwen4_moe",
        "llguidance",
        "--break-system-packages",
        "run_with_stall_guard",
        "write_heartbeat",
        "SMOKE_FAILED",
        "top_logprobs=20",
        "structured_outputs",
        "ALL_DONE_READY_FOR_SCP",
    ):
        assert token in master_txt, f"Missing {token!r} in runpod_master_exec.sh"
