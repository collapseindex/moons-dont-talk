"""The step loop that runs a Trainer, as a process that speaks the protocol.

`mdt run` and `mdt gate` both launch this module rather than calling into
it, for the same reason the canary always did: a checkpoint that only
restores inside the process that wrote it has not been proven. Everything
here is driven by the environment variables in protocol.py, plus:

    MDT_TRAINER       module:attr of the Trainer to run
    MDT_TRAINER_PATH  directory to put on sys.path first (the config's dir)
    MDT_PARAMS       JSON object handed to the trainer as ctx.params
    MDT_GROUP        batch size reported to the trainer as ctx.group
    MDT_GRAD_ACCUM   accumulation factor reported as ctx.grad_accum (the trainer
                     does the accumulating; mdt only carries the number)
    MDT_SEED         base seed; the trainer shuffles on seed + epoch
    MDT_OUT_DIR      the run directory
    MDT_EVAL_EVERY   run Trainer.evaluate every N steps (0 = only at the end)

Run it directly if you want to train without the gate:

    MDT_TRAINER=train_mine:Mine python -m moons_dont_talk.adapters.trainer_entry
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

from ..protocol import TelemetryWriter, TrainerDirectives
from ..trainer import Ctx, Trainer, load_trainer

ENV_TRAINER = "MDT_TRAINER"
ENV_TRAINER_PATH = "MDT_TRAINER_PATH"
ENV_PARAMS = "MDT_PARAMS"
ENV_GROUP = "MDT_GROUP"
ENV_GRAD_ACCUM = "MDT_GRAD_ACCUM"
ENV_SEED = "MDT_SEED"
ENV_OUT_DIR = "MDT_OUT_DIR"
ENV_EVAL_EVERY = "MDT_EVAL_EVERY"

CHECKPOINT_PREFIX = "step-"
# mdt writes this file into a checkpoint directory AFTER the trainer's own save
# returns. Its presence is what makes a checkpoint resumable, so a process
# killed mid-save leaves a directory that is visibly incomplete (D-009), and it
# carries the epoch so a resumed run does not re-walk an order it already
# trained on (D-008).
STATE_FILE = ".mdt_checkpoint.json"
# A guard against a batches() that yields nothing: without it an empty
# iterable would spin epochs forever and look like a hang.
MAX_EMPTY_EPOCHS = 3


def _int_env(name: str, default: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _step_of(path: Path) -> Optional[int]:
    if not path.name.startswith(CHECKPOINT_PREFIX):
        return None
    try:
        return int(path.name[len(CHECKPOINT_PREFIX):])
    except ValueError:
        return None


def _normalize(result: Any) -> tuple[Optional[float], dict[str, Any]]:
    """A trainer may return a float or a dict. Everything that is not the loss
    rides along into the telemetry untouched."""
    if isinstance(result, dict):
        extra = dict(result)
        loss = extra.pop("loss", None)
        try:
            loss = float(loss) if loss is not None else None
        except (TypeError, ValueError):
            loss = float("nan")
        return loss, extra
    if result is None:
        return None, {}
    try:
        return float(result), {}
    except (TypeError, ValueError):
        return float("nan"), {}


def _prune(ckpt_dir: Path, keep_last: int, protect: set[str]) -> None:
    if keep_last <= 0:
        return
    import shutil

    saved = sorted(
        (p for p in ckpt_dir.iterdir() if p.is_dir() and _step_of(p) is not None),
        key=lambda p: _step_of(p) or 0,
    )
    for old in saved[:-keep_last]:
        if str(old) in protect:
            continue
        shutil.rmtree(old, ignore_errors=True)


def main() -> int:
    spec = os.environ.get(ENV_TRAINER)
    if not spec:
        print(f"{ENV_TRAINER} is not set; nothing to run", file=sys.stderr)
        return 2

    extra_path = os.environ.get(ENV_TRAINER_PATH)
    if extra_path and extra_path not in sys.path:
        sys.path.insert(0, extra_path)

    directives = TrainerDirectives.from_env()
    tele = TelemetryWriter(directives.telemetry_path)
    max_steps = directives.max_steps
    ckpt_every = directives.checkpoint_every or 0
    eval_every = _int_env(ENV_EVAL_EVERY, 0)
    keep_last = _int_env("MDT_KEEP_LAST", 0)
    ckpt_dir = Path(directives.checkpoint_dir) if directives.checkpoint_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        params = json.loads(os.environ.get(ENV_PARAMS) or "{}")
        if not isinstance(params, dict):
            params = {}
    except json.JSONDecodeError:
        params = {}

    ctx = Ctx(
        step=0,
        epoch=0,
        max_steps=max_steps,
        group=_int_env(ENV_GROUP, 1) or 1,
        grad_accum=_int_env(ENV_GRAD_ACCUM, 1) or 1,
        seed=_int_env(ENV_SEED, 0),
        out_dir=Path(os.environ.get(ENV_OUT_DIR) or "."),
        checkpoint_dir=ckpt_dir,
        params=params,
    )

    trainer: Optional[Trainer] = None
    try:
        trainer = load_trainer(spec)
        trainer.setup(ctx)
    except Exception as exc:  # setup failing is a real verdict, not a crash to hide
        traceback.print_exc()
        tele.end(status="error", message=f"setup failed: {exc}")
        return 1

    # Resume before the first step, so the step counter is continuous.
    if directives.resume_from:
        resume_path = Path(directives.resume_from)
        step = _step_of(resume_path)
        try:
            trainer.load(ctx, resume_path)
        except Exception as exc:
            traceback.print_exc()
            tele.end(status="error", message=f"resume failed: {exc}")
            trainer.teardown(ctx)
            return 1
        if step is not None:
            ctx.step = step
            ctx.resumed_from_step = step
        # Restore where in the schedule we were. Without this the loop starts at
        # epoch 0 again and batches() reshuffles on seed + 0, so a resumed run
        # re-trains on the exact batches it already did (D-008).
        try:
            saved = json.loads((resume_path / STATE_FILE).read_text(encoding="utf-8"))
            ctx.epoch = int(saved.get("epoch", 0))
            ctx.batch_in_epoch = int(saved.get("batch_in_epoch", 0))
        except (OSError, ValueError, TypeError):
            ctx.log(f"warning: {resume_path.name} has no mdt state file; "
                    "resuming at epoch 0, so the data order will repeat")
        ctx.log(f"resumed from {resume_path.name} at epoch {ctx.epoch}, batch {ctx.batch_in_epoch}")

    tele.start(step=ctx.step, resumed_from_step=ctx.resumed_from_step)

    def checkpoint(step: int) -> None:
        if ckpt_dir is None:
            return
        path = ckpt_dir / f"{CHECKPOINT_PREFIX}{step}"
        path.mkdir(parents=True, exist_ok=True)
        trainer.save(ctx, path)
        # Written last, on purpose: a checkpoint is only complete once the
        # trainer's save has returned, and the reader requires this file.
        (path / STATE_FILE).write_text(
            json.dumps({"step": step, "epoch": ctx.epoch, "batch_in_epoch": ctx.batch_in_epoch,
                        "written_at": time.time(), "trainer": spec}),
            encoding="utf-8",
        )
        tele.checkpoint(step=step, path=str(path))
        _prune(ckpt_dir, keep_last, protect={str(path)})

    def run_eval(step: int) -> None:
        metrics = trainer.evaluate(ctx)
        if metrics:
            tele._emit({"event": "eval", "step": step, "metrics": metrics})
            ctx.log(f"eval @{step}: " + ", ".join(f"{k}={v}" for k, v in metrics.items()))

    status, message = "ok", None
    empty_epochs = 0
    try:
        while max_steps is None or ctx.step < max_steps:
            produced = 0
            # Skip forward to where the checkpoint left off inside this epoch, so
            # the resumed run continues the order instead of restarting it.
            skip = ctx.batch_in_epoch
            seen_in_epoch = 0
            t_batch = time.perf_counter()
            for batch in trainer.batches(ctx):
                if seen_in_epoch < skip:
                    seen_in_epoch += 1
                    t_batch = time.perf_counter()
                    continue
                loader_wait = time.perf_counter() - t_batch
                if max_steps is not None and ctx.step >= max_steps:
                    break
                t0 = time.perf_counter()
                result = trainer.train_step(ctx, batch)
                loss, extra = _normalize(result)
                ctx.step += 1
                seen_in_epoch += 1
                ctx.batch_in_epoch = seen_in_epoch
                produced += 1
                tele.step(
                    step=ctx.step,
                    loss=loss,
                    step_time_s=time.perf_counter() - t0,
                    loader_wait_s=loader_wait,
                    mem_peak_mb=extra.pop("mem_peak_mb", None),
                    loss_resolution=extra.pop("loss_resolution", None),
                    epoch=ctx.epoch,
                    batch_in_epoch=ctx.batch_in_epoch,
                )
                if extra:
                    tele._emit({"event": "metrics", "step": ctx.step, "metrics": extra})
                if ckpt_every and ctx.step % ckpt_every == 0:
                    checkpoint(ctx.step)
                if eval_every and ctx.step % eval_every == 0:
                    run_eval(ctx.step)
                t_batch = time.perf_counter()
            ctx.batch_in_epoch = 0
            skip = 0
            if produced == 0:
                empty_epochs += 1
                if empty_epochs >= MAX_EMPTY_EPOCHS:
                    status, message = "error", "batches() yielded nothing for three epochs"
                    break
            else:
                empty_epochs = 0
            if max_steps is None:
                break  # no step budget and one pass done: an epoch is the run
            ctx.epoch += 1
    except KeyboardInterrupt:
        status, message = "error", "interrupted"
    except Exception as exc:
        traceback.print_exc()
        status, message = "error", f"{type(exc).__name__}: {exc}"

    # A final checkpoint on a clean finish, so the last steps are not lost to
    # a cadence that did not divide evenly.
    if status == "ok" and ckpt_dir is not None and ctx.step > 0:
        try:
            if not (ckpt_dir / f"{CHECKPOINT_PREFIX}{ctx.step}").exists():
                checkpoint(ctx.step)
            run_eval(ctx.step)
        except Exception as exc:
            traceback.print_exc()
            status, message = "error", f"final checkpoint failed: {exc}"

    try:
        trainer.teardown(ctx)
    except Exception:
        traceback.print_exc()

    tele.end(status=status, message=message)
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
