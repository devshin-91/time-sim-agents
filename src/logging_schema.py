"""Append-only events.jsonl schema and atomic lightweight status.json writer.

Implements Section 4.5 & 4.6 of design-spec.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "run_start",
        "arm_start",
        "episode_start",
        "llm_request",
        "llm_response",
        "sim_step",
        "action_commit",
        "env_event",
        "deadline_warning",
        "fallback_applied",
        "clock_inject",
        "plan_invalidate",
        "episode_end",
        "arm_end",
        "calibration",
        "error",
    }
)


def payload_sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class EventRecord:
    event_id: int
    run_id: str
    arm: str
    track: str
    instance_id: str
    episode_id: str
    event_type: str
    t_wall: float
    t_env: float
    t_sim: float
    tick: int
    obs_ts: float | None = None
    decision_ts: float | None = None
    commit_ts: float | None = None
    action_ts: float | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    cpu_us: int = 0
    clock_style: str | None = None
    clock_text: str | None = None
    clock_tokens: int | None = None
    staleness_s: float | None = None
    value: float | None = None
    depth: int | None = None
    payload_hash: str = ""
    error: str | None = None
    dt_sim: float = 0.0
    dt_wall: float = 0.0
    meta: dict[str, Any] | None = None

    def to_json(self) -> str:
        d = asdict(self)
        if d["meta"] is None:
            del d["meta"]
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


class EventLogger:
    """Append-only JSONL event logger with monotonic event_id and batched fsync."""

    def __init__(
        self,
        path: str | Path,
        run_id: str,
        arm: str,
        track: str,
        fsync_every_n: int = 100,
        fsync_every_s: float = 1.0,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.arm = arm
        self.track = track
        self._event_id = 0
        self._since_sync = 0
        self._last_sync = time.monotonic()
        self._fsync_every_n = fsync_every_n
        self._fsync_every_s = fsync_every_s
        self._fh = self.path.open("a", encoding="utf-8")
        self.events: list[EventRecord] = []

    @property
    def last_event_id(self) -> int:
        return self._event_id

    def log(
        self,
        event_type: str,
        *,
        instance_id: str = "",
        episode_id: str = "",
        t_wall: float | None = None,
        t_env: float = 0.0,
        t_sim: float = 0.0,
        tick: int = 0,
        **kwargs: Any,
    ) -> EventRecord:
        if event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Unknown event_type: {event_type}")
        self._event_id += 1
        now_w = time.monotonic() if t_wall is None else float(t_wall)
        rec = EventRecord(
            event_id=self._event_id,
            run_id=self.run_id,
            arm=self.arm,
            track=self.track,
            instance_id=instance_id,
            episode_id=episode_id,
            event_type=event_type,
            t_wall=round(now_w, 6),
            t_env=round(float(t_env), 6),
            t_sim=round(float(t_sim), 6),
            tick=int(tick),
            **kwargs,
        )
        self._fh.write(rec.to_json() + "\n")
        self.events.append(rec)
        self._since_sync += 1
        if self._since_sync >= self._fsync_every_n or (time.monotonic() - self._last_sync) >= self._fsync_every_s:
            self.flush()
        return rec

    def flush(self) -> None:
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._since_sync = 0
        self._last_sync = time.monotonic()

    def close(self) -> None:
        if not self._fh.closed:
            self.flush()
            self._fh.close()


class StatusWriter:
    """Atomic 13-key status.json writer for minimal-token remote monitoring."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        *,
        run: str,
        state: str,
        track: str,
        completed: int,
        total: int,
        elapsed_s: float,
        score_mean: float,
        tokens_in: int,
        tokens_out: int,
        sim_steps: int,
        sigma_hat: float,
        tpot_p50_ms: float,
        tpot_p95_ms: float,
        gpu_util: float = 0.0,
        gpu_vram_gb: float = 0.0,
        last_event: int = 0,
        errors: int = 0,
    ) -> dict[str, Any]:
        payload = {
            "run": run,
            "state": state,
            "track": track,
            "progress": f"{completed}/{total}",
            "elapsed_s": int(round(elapsed_s)),
            "score_mean": round(float(score_mean), 4),
            "tokens": [int(tokens_in), int(tokens_out)],
            "sim": [int(sim_steps), round(float(sigma_hat), 2)],
            "tpot_ms": [round(float(tpot_p50_ms), 2), round(float(tpot_p95_ms), 2)],
            "gpu": [round(float(gpu_util), 2), round(float(gpu_vram_gb), 2)],
            "last_event": int(last_event),
            "errors": int(errors),
            "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        lines = ["{"]
        items = list(payload.items())
        for idx, (k, v) in enumerate(items):
            comma = "," if idx < len(items) - 1 else ""
            lines.append(f"  {json.dumps(k)}: {json.dumps(v)}{comma}")
        lines.append("}")
        text = "\n".join(lines) + "\n"
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8")
        try:
            os.replace(tmp, self.path)
        except PermissionError:
            self.path.write_text(text, encoding="utf-8")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return payload
