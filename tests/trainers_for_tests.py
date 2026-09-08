"""Trainers the run tests drive. Kept out of test_run.py because the runner
imports them by name in a fresh subprocess, which is the whole point."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from moons_dont_talk import Ctx, Trainer


class Counter(Trainer):
    """Loss falls predictably, so a test can assert on the curve."""

    def setup(self, ctx: Ctx) -> None:
        self.value = float(ctx.get("start", 1.0))
        self.per_epoch = int(ctx.get("batches_per_epoch", 10))

    def batches(self, ctx: Ctx):
        for i in range(self.per_epoch):
            yield i

    def train_step(self, ctx: Ctx, batch) -> float:
        self.value *= 0.97
        return self.value

    def save(self, ctx: Ctx, path: Path) -> None:
        (path / "state.json").write_text(json.dumps({"value": self.value}), encoding="utf-8")

    def load(self, ctx: Ctx, path: Path) -> None:
        self.value = json.loads((path / "state.json").read_text(encoding="utf-8"))["value"]

    def evaluate(self, ctx: Ctx) -> dict:
        return {"value": round(self.value, 6)}


class CrashOnce(Counter):
    """Dies hard at a given step, once. A file on disk remembers that it has
    already crashed, so the relaunch gets through: this is the preempted-GPU
    case, not a trainer that is simply broken."""

    def setup(self, ctx: Ctx) -> None:
        super().setup(ctx)
        self.crash_at = int(ctx.get("crash_at", 12))
        self.marker = Path(ctx.get("marker", "crashed.marker"))

    def train_step(self, ctx: Ctx, batch) -> float:
        if ctx.step + 1 == self.crash_at and not self.marker.exists():
            self.marker.write_text("crashed", encoding="utf-8")
            os._exit(9)  # no traceback, no cleanup: a killed process, not an exception
        return super().train_step(ctx, batch)


class Recorder(Counter):
    """Writes down every (epoch, batch) it trains on and dies once at
    `crash_at`. The ordering test reads the file back: a resumed run must not
    re-walk an order it already trained on (D-008)."""

    def setup(self, ctx: Ctx) -> None:
        super().setup(ctx)
        self.log = Path(ctx.get("log", "seen.jsonl"))
        self.crash_at = int(ctx.get("crash_at", 0))
        self.marker = Path(ctx.get("marker", "crashed.marker"))

    def batches(self, ctx: Ctx):
        for i in range(self.per_epoch):
            yield (ctx.epoch, i)

    def train_step(self, ctx: Ctx, batch) -> float:
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"step": ctx.step + 1, "epoch": batch[0], "batch": batch[1]}) + "\n")
        if self.crash_at and ctx.step + 1 == self.crash_at and not self.marker.exists():
            self.marker.write_text("x", encoding="utf-8")
            os._exit(9)
        self.value *= 0.97
        return self.value


class Slow(Counter):
    """Steps slowly enough that a person, or a test, can press stop mid-run."""

    def train_step(self, ctx: Ctx, batch) -> float:
        time.sleep(float(ctx.get("step_sleep", 0.05)))
        return super().train_step(ctx, batch)


class AlwaysCrashes(Counter):
    """Never gets past its first step. The run should give up after the
    configured number of restarts rather than looping forever."""

    def train_step(self, ctx: Ctx, batch) -> float:
        raise RuntimeError("this trainer is broken on purpose")


class Hangs(Counter):
    """Trains a few steps at a normal pace, then stops responding forever.
    A hung run is indistinguishable from a slow one except by the job's own
    pace, which is what the stall detector is for."""

    def train_step(self, ctx: Ctx, batch) -> float:
        if ctx.step + 1 > int(ctx.get("hang_after", 5)):
            while True:
                time.sleep(3600)
        time.sleep(float(ctx.get("step_sleep", 0.02)))
        return super().train_step(ctx, batch)


class NoBatches(Counter):
    """Yields nothing. Without a guard this would spin epochs forever and look
    like a hang instead of a failure."""

    def batches(self, ctx: Ctx):
        return iter(())


class Fits(Counter):
    """Implements the probe capability with a pretend accelerator.

    `probe_step` raises a realistic out-of-memory error above `fits_up_to` and
    reports a peak that grows with the batch below it, so the search can be
    driven end to end without a GPU.
    """

    def probe_step(self, ctx: Ctx, micro_batch: int):
        total = float(ctx.get("device_mb", 24000))
        per_example = float(ctx.get("mb_per_example", 2000))
        overhead = float(ctx.get("mb_overhead", 1000))
        peak = overhead + per_example * micro_batch
        if peak > total:
            raise RuntimeError(
                f"CUDA out of memory. Tried to allocate {peak - total:.0f} MiB"
            )
        return {"mem_peak_mb": peak, "mem_total_mb": total}


class ProbeBroken(Counter):
    """Its probe raises something that is not an out-of-memory error.

    "your trainer is broken" must never be reported as "this size does not
    fit": the second silently shrinks somebody's batch because of a typo.
    """

    def probe_step(self, ctx: Ctx, micro_batch: int):
        raise KeyError("no such column: 'input_ids'")


class ProbeSilent(Counter):
    """Runs, and reports nothing. The margin is then unknown, not fine."""

    def probe_step(self, ctx: Ctx, micro_batch: int):
        return None
