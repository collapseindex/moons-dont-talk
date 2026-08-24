"""Hugging Face Trainer adapter (EXPERIMENTAL, not yet exercised against a
live Trainer in this release; the toy trainer is the reference protocol
implementation).

Two pieces:

    from moons_dont_talk.adapters.hf import apply_directives, MDTCallback

    args = TrainingArguments(...)
    resume = apply_directives(args)          # honors MDT_MAX_STEPS etc.
    trainer = Trainer(..., args=args, callbacks=[MDTCallback()])
    trainer.train(resume_from_checkpoint=resume)

`apply_directives` rewrites max_steps, save_steps, and output_dir when mdt
is driving; it is a no-op otherwise. `MDTCallback` emits the protocol
events from Trainer callbacks. Peak memory comes from torch.cuda when a
GPU is present, else it is reported as unavailable.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from ..protocol import TelemetryWriter, TrainerDirectives

try:  # pragma: no cover - exercised only with transformers installed
    from transformers import TrainerCallback  # type: ignore
except ImportError:  # pragma: no cover
    TrainerCallback = object  # type: ignore

MB = 1024 * 1024
# Trainer logs `loss` rounded to four decimals; report that so the collapse
# floor never pretends to see finer than the source can show (F-005).
HF_LOSS_RESOLUTION = 1e-4


def apply_directives(training_args: Any) -> Optional[str]:
    """Mutate TrainingArguments per the MDT_* environment. Returns the
    checkpoint path to resume from, or None."""
    d = TrainerDirectives.from_env()
    if not d.active:
        return None
    if d.max_steps is not None:
        training_args.max_steps = d.max_steps
    if d.checkpoint_dir:
        training_args.output_dir = d.checkpoint_dir
    if d.checkpoint_every is not None:
        if d.checkpoint_every > 0:
            training_args.save_strategy = "steps"
            training_args.save_steps = d.checkpoint_every
        else:
            training_args.save_strategy = "no"
    training_args.logging_steps = 1
    return d.resume_from


def _peak_mem_mb() -> Optional[float]:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / MB
    except ImportError:
        pass
    return None


class MDTCallback(TrainerCallback):  # type: ignore[misc]
    def __init__(self) -> None:
        self._d = TrainerDirectives.from_env()
        self._tele = TelemetryWriter(self._d.telemetry_path)
        self._t0: Optional[float] = None
        self._pending: Optional[tuple[int, float]] = None
        self._resumed: Optional[int] = None

    def on_train_begin(self, args, state, control, **kwargs):
        resumed = state.global_step if state.global_step else None
        self._resumed = resumed
        self._tele.start(state.global_step, resumed)

    def on_step_begin(self, args, state, control, **kwargs):
        self._t0 = time.perf_counter()

    # Trainer fires on_step_end before it logs that step's loss, so the step
    # event is held until on_log (logging_steps=1) delivers the loss, and
    # flushed with no loss if the next step arrives first.
    def _flush(self, loss: Optional[float]) -> None:
        if self._pending is None:
            return
        step, dt = self._pending
        self._pending = None
        self._tele.step(step, loss, dt, None, _peak_mem_mb(), loss_resolution=HF_LOSS_RESOLUTION)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            try:
                loss = float(logs["loss"])
            except (TypeError, ValueError):
                loss = float("nan")
            self._flush(loss)

    def on_step_end(self, args, state, control, **kwargs):
        self._flush(None)
        dt = (time.perf_counter() - self._t0) if self._t0 is not None else 0.0
        self._pending = (state.global_step, dt)

    def on_save(self, args, state, control, **kwargs):
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        self._tele.checkpoint(state.global_step, str(path))

    def on_train_end(self, args, state, control, **kwargs):
        self._flush(None)
        self._tele.end("ok")
