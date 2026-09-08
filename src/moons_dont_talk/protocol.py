"""The telemetry protocol between mdt and a training process.

mdt never guesses what a trainer is doing. The trainer is told, through
environment variables, how far to run and where to checkpoint, and it
reports back by appending JSON lines to a telemetry file. Any framework
that can honor five environment variables and append lines to a file can
be gated. The HF adapter and the toy trainer are two implementations.

Environment variables (mdt -> trainer):
    MDT_TELEMETRY          path of the JSONL file to append events to
    MDT_MAX_STEPS          stop after this many optimizer steps (absolute)
    MDT_CHECKPOINT_DIR     directory to write checkpoints into
    MDT_CHECKPOINT_EVERY   write a checkpoint every N steps
    MDT_RESUME_FROM        path of a checkpoint to restore before training

Events (trainer -> mdt), one JSON object per line:
    {"event": "start", "step": <int>, "resumed_from_step": <int|null>}
    {"event": "step", "step": <int>, "loss": <float>, "step_time_s": <float>,
     "loader_wait_s": <float|null>, "mem_peak_mb": <float|null>,
     "loss_resolution": <float, optional: smallest loss the trainer can report>}
    {"event": "checkpoint", "step": <int>, "path": <str>}
    {"event": "end", "status": "ok"|"error", "message": <str|null>}
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

ENV_TELEMETRY = "MDT_TELEMETRY"
ENV_MAX_STEPS = "MDT_MAX_STEPS"
ENV_CHECKPOINT_DIR = "MDT_CHECKPOINT_DIR"
ENV_CHECKPOINT_EVERY = "MDT_CHECKPOINT_EVERY"
ENV_RESUME_FROM = "MDT_RESUME_FROM"

EVENT_START = "start"
EVENT_STEP = "step"
EVENT_CHECKPOINT = "checkpoint"
EVENT_END = "end"
EVENT_MALFORMED = "malformed"


@dataclass
class TrainerDirectives:
    """What mdt asked the trainer to do, read from the environment."""

    telemetry_path: Optional[str]
    max_steps: Optional[int]
    checkpoint_dir: Optional[str]
    checkpoint_every: Optional[int]
    resume_from: Optional[str]

    @classmethod
    def from_env(cls) -> "TrainerDirectives":
        def _int(name: str) -> Optional[int]:
            raw = os.environ.get(name)
            if raw is None or raw == "":
                return None
            try:
                return int(raw)
            except ValueError:
                return None

        return cls(
            telemetry_path=os.environ.get(ENV_TELEMETRY) or None,
            max_steps=_int(ENV_MAX_STEPS),
            checkpoint_dir=os.environ.get(ENV_CHECKPOINT_DIR) or None,
            checkpoint_every=_int(ENV_CHECKPOINT_EVERY),
            resume_from=os.environ.get(ENV_RESUME_FROM) or None,
        )

    @property
    def active(self) -> bool:
        return self.telemetry_path is not None


def _jsonable_float(value: Optional[float]) -> Any:
    """NaN and inf are not JSON. Encode them as strings so the reader can
    tell 'the trainer reported a non-finite loss' from 'no loss reported'."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f != f:
        return "nan"
    if f == float("inf"):
        return "inf"
    if f == float("-inf"):
        return "-inf"
    return f


class TelemetryWriter:
    """Appends protocol events to the telemetry file. Safe to use when
    mdt is not present: every method becomes a no-op."""

    def __init__(self, path: Optional[str]):
        self._path = Path(path) if path else None
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._path is None:
            return
        payload = dict(payload)
        payload.setdefault("ts", time.time())
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True) + "\n")

    def start(self, step: int, resumed_from_step: Optional[int]) -> None:
        self._emit({"event": EVENT_START, "step": step, "resumed_from_step": resumed_from_step})

    def step(
        self,
        step: int,
        loss: Optional[float],
        step_time_s: float,
        loader_wait_s: Optional[float] = None,
        mem_peak_mb: Optional[float] = None,
        loss_resolution: Optional[float] = None,
        epoch: Optional[int] = None,
        batch_in_epoch: Optional[int] = None,
    ) -> None:
        payload = {
            "event": EVENT_STEP,
            "step": step,
            "loss": _jsonable_float(loss),
            "step_time_s": step_time_s,
            "loader_wait_s": loader_wait_s,
            "mem_peak_mb": mem_peak_mb,
            # Where this step sits in the data, which only the trainer knows.
            # "step 240 of 400" and "step 240, batch 118 of epoch 2" are
            # different amounts of information.
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
        }
        if loss_resolution is not None:
            payload["loss_resolution"] = loss_resolution
        self._emit(payload)

    def checkpoint(self, step: int, path: str) -> None:
        self._emit({"event": EVENT_CHECKPOINT, "step": step, "path": str(path)})

    def end(self, status: str = "ok", message: Optional[str] = None) -> None:
        self._emit({"event": EVENT_END, "status": status, "message": message})


def read_events(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream events from a telemetry file. Malformed lines are yielded as
    {"event": "malformed", "raw": ...} rather than dropped, so a broken
    trainer shows up in the report instead of vanishing."""
    p = Path(path)
    if not p.exists():
        return
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                yield {"event": EVENT_MALFORMED, "raw": line[:200]}
                continue
            if not isinstance(obj, dict):
                yield {"event": EVENT_MALFORMED, "raw": line[:200]}
                continue
            yield obj


def parse_loss(value: Any) -> Optional[float]:
    """Decode a loss written by _jsonable_float. Returns nan/inf as floats."""
    if value is None:
        return None
    if isinstance(value, str):
        if value == "nan":
            return float("nan")
        if value == "inf":
            return float("inf")
        if value == "-inf":
            return float("-inf")
        try:
            return float(value)
        except ValueError:
            return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")
