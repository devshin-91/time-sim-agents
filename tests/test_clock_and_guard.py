import asyncio
import time
from pathlib import Path

import pytest

from src.clock import (
    ClockStyle,
    DilatedClock,
    Ledger,
    Stamp,
    WallClock,
    assert_clock_token_parity,
    render_clock,
)
from src.guard import (
    ManipulationCheckFailed,
    ServerDriftViolation,
    TimeDilationViolation,
    assert_sigma,
    assert_tpot_stable,
    forbid_artificial_delay,
    static_scan_forbidden_delays,
    system_prompt_for,
)
from src.vllm_client import WhitespaceBPEFallbackTokenizer


def test_clocks_monotonic_and_env_is_1x():
    t = [100.0]
    clk = DilatedClock(speed=10.0, wall_budget_s=60.0, time_fn=lambda: t[0])
    s0 = clk.stamp()
    assert s0.env_s == 0.0
    t[0] = 102.5
    s1 = clk.advance_sim(25.0, cpu_us=500)
    assert s1.env_s == pytest.approx(2.5)
    assert s1.sim_s == pytest.approx(25.0)
    assert clk.remaining_s() == pytest.approx(57.5)

    wclk = WallClock(wall_budget_s=60.0, time_fn=lambda: t[0])
    t[0] = 105.0
    ws = wclk.stamp()
    assert ws.env_s == pytest.approx(2.5)
    assert ws.sim_s == pytest.approx(2.5)


def test_ledger_empirical_sigma_hat():
    ledger = Ledger()
    ledger.record("sim_step", Stamp(1.0, 0.1, 1.0, 0), cpu_us=1000, dt_sim=5.0, dt_wall=0.5)
    ledger.record("sim_step", Stamp(1.5, 0.6, 6.0, 0), cpu_us=2000, dt_sim=5.0, dt_wall=0.5)
    assert ledger.sigma_hat("sim_step") == pytest.approx(10.0)
    assert ledger.cpu_seconds() == pytest.approx(0.003)


def test_clock_token_parity():
    tok = WhitespaceBPEFallbackTokenizer()
    samples = [
        (Stamp(12.3, 12.3, 123.0, 12), 47.7),
        (Stamp(55.0, 55.0, 550.0, 55), 5.0),
        (Stamp(0.1, 0.1, 0.1, 0), 59.9),
    ]
    counts = assert_clock_token_parity(tok, samples, max_diff=2)
    assert max(counts.values()) - min(counts.values()) == 0
    assert render_clock(ClockStyle.NONE, samples[0][0], 47.7) == ""


def test_forbid_artificial_delay_blocks_sync_and_async():
    with forbid_artificial_delay(allow_s=0.0):
        with pytest.raises(TimeDilationViolation):
            time.sleep(0.01)
        with pytest.raises(TimeDilationViolation):
            asyncio.run(asyncio.sleep(0.01))


def test_static_scan_runner_and_agents_clean(tmp_path: Path):
    root = Path(__file__).resolve().parent.parent / "src"
    hits = static_scan_forbidden_delays([root / "runner.py", root / "agents.py"])
    assert hits == [], f"Unexpected forbidden delay calls: {hits}"

    bad_file = tmp_path / "cheating_agent.py"
    bad_file.write_text("import time\ndef run():\n    time.sleep(0.5)\n", encoding="utf-8")
    caught = static_scan_forbidden_delays([bad_file])
    assert len(caught) == 1 and "time.sleep(0.5)" in caught[0]


def test_tpot_and_sigma_guards():
    assert assert_tpot_stable({"tpot_p50": 25.0}, {"tpot_p50": 27.0}, tol=0.10) < 0.10
    with pytest.raises(ServerDriftViolation):
        assert_tpot_stable({"tpot_p50": 25.0}, {"tpot_p50": 30.0}, tol=0.10)

    good_events = [{"event_type": "sim_step", "dt_sim": 10.0, "dt_wall": 1.0}]
    assert assert_sigma(good_events, sigma_target=10.0) == pytest.approx(10.0)
    bad_events = [{"event_type": "sim_step", "dt_sim": 2.0, "dt_wall": 1.0}]
    with pytest.raises(ManipulationCheckFailed):
        assert_sigma(bad_events, sigma_target=10.0)


def test_arm_prefix_salt_isolation_and_equal_length():
    p0 = system_prompt_for("A0_online", "BASE")
    p2 = system_prompt_for("A2_sim10_guided", "BASE")
    assert p0 != p2
    assert len(p0) == len(p2)
