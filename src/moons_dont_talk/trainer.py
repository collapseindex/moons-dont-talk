"""The trainer: the smallest thing you have to write to train something.

A training script is mostly not training. It is argument parsing, a step
loop, checkpoint cadence, resume logic, a run directory, and a logger,
rewritten from scratch for every project and subtly different each time.
`mdt run` owns all of that. You write four methods.

    from moons_dont_talk import Trainer

    class Mine(Trainer):
        def setup(self, ctx):
            self.model = build_model()
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=ctx.get("lr", 2e-4))

        def batches(self, ctx):
            rows = load_rows(ctx.get("data"))
            random.Random(ctx.seed + ctx.epoch).shuffle(rows)
            for i in range(0, len(rows), ctx.group):
                yield rows[i:i + ctx.group]

        def train_step(self, ctx, batch):
            loss = compute_loss(self.model, batch)
            loss.backward()
            self.opt.step()
            self.opt.zero_grad()
            return float(loss)

        def save(self, ctx, path):
            torch.save(self.model.state_dict(), path / "model.pt")

        def load(self, ctx, path):
            self.model.load_state_dict(torch.load(path / "model.pt"))

Then point `mdt.yaml` at it and never write a launcher again:

    train:
      trainer: train_mine:Mine
      max_steps: 400
      checkpoint_every: 50

`mdt run` gates the job, launches the trainer in a fresh process, drives
the step count, writes checkpoints on cadence, resumes from the last one
if the process dies, records telemetry, stops on your budget, and writes
a receipt.

What mdt does NOT do: build your model, choose your optimizer, or touch
your data. Those are yours, because they are the part that is actually
different every time.

One consequence worth stating plainly: from `mdt run` on, the step loop
is mdt's code, so a bug here is a bug in your training run. The loop is
about a hundred lines in `adapters/trainer_entry.py`, it is covered by the
same planted-defect corpus as the checks, and anything it gets wrong goes
in FINDINGS.md as a D entry like everything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass
class Ctx:
    """What the runner tells the trainer. Read-only from the trainer's side,
    except that `params` is yours to read whatever you put in the config."""

    step: int = 0
    epoch: int = 0
    batch_in_epoch: int = 0  # how far into this epoch's batches() the run is
    max_steps: Optional[int] = None
    group: int = 1          # per_device_batch_size: how many examples in one batch
    grad_accum: int = 1     # how many batches to accumulate before stepping the optimizer
    seed: int = 0
    out_dir: Path = field(default_factory=Path)
    checkpoint_dir: Optional[Path] = None
    resumed_from_step: Optional[int] = None
    params: dict[str, Any] = field(default_factory=dict)
    _log: Any = None

    def get(self, key: str, default: Any = None) -> Any:
        """A value from the `params:` block of mdt.yaml. This is how a trainer
        takes options without owning an argument parser."""
        return self.params.get(key, default)

    def log(self, message: str) -> None:
        """Print a line that the runner will show and the dashboard will keep."""
        if self._log is not None:
            self._log(message)
        else:
            print(message, flush=True)


class Trainer:
    """Subclass this. `train_step` is the only method with no sane default.

    Five methods are the contract. Everything after `load` is a capability:
    implement it and mdt can do more, leave it out and mdt says what it could
    not do rather than assuming an answer.
    """

    def setup(self, ctx: Ctx) -> None:
        """Build the model, the optimizer, whatever the run needs. Called once
        per process, before any checkpoint is restored."""

    def batches(self, ctx: Ctx) -> Iterable[Any]:
        """Yield one batch per step, for one epoch. Called again for each new
        epoch with `ctx.epoch` advanced, so shuffle on `ctx.seed + ctx.epoch`.
        Yield whatever `train_step` wants; mdt never looks inside a batch."""
        raise NotImplementedError("a trainer must implement batches()")

    def train_step(self, ctx: Ctx, batch: Any) -> Any:
        """Do the forward, backward and optimizer step for one batch.

        Return the loss as a float, or a dict to report more:
            {"loss": 0.31, "mem_peak_mb": 21800, "lr": 2e-4}
        Anything else in the dict is carried into the telemetry and the
        dashboard untouched.

        **Gradient accumulation is yours, and there is a trap in it.** mdt
        hands you `ctx.grad_accum` and counts one step per call; it does not
        accumulate for you, because doing that correctly needs the token count
        of the whole accumulation window and only your code knows how to get
        it. The trap: dividing each microbatch loss by `grad_accum` is NOT
        equivalent to a larger batch when sequences have different lengths,
        because a mean-reduced loss already divided by that microbatch's own
        token count. This shipped in every major trainer until October 2024
        (huggingface/transformers#34191 and #34198). Sum-reduce, and divide
        once by the token count of the whole window."""
        raise NotImplementedError("a trainer must implement train_step()")

    def save(self, ctx: Ctx, path: Path) -> None:
        """Write a checkpoint into `path`, a directory mdt has created. Write
        everything needed to continue: weights and optimizer state. mdt proves
        the checkpoint by restoring it in a fresh process, so a save that
        forgets the optimizer will be caught rather than discovered at hour six."""
        raise NotImplementedError("a trainer must implement save() to be checkpointable")

    def load(self, ctx: Ctx, path: Path) -> None:
        """Restore what `save` wrote. Called after `setup`, before training."""
        raise NotImplementedError("a trainer must implement load() to be resumable")

    def probe_step(self, ctx: Ctx, micro_batch: int) -> Optional[dict[str, Any]]:
        """Optional. One forward and backward at `micro_batch`, and what it cost.

        This is the first method mdt calls that is not part of training. It
        exists so the gate can answer "will this fit" by measuring instead of
        by arithmetic, and it is optional because answering that question means
        running your model at a shape mdt picked, which is exactly the thing
        the rest of this API refuses to do.

        Build the **worst case you expect**, not an average one: the longest
        sequences, the widest images. A batch size that fits on a median batch
        and dies on the longest one has not been proven to fit, and the run
        that finds out is the expensive one.

        Return what it cost, or None:

            {"mem_peak_mb": 20800, "mem_total_mb": 24564}

        `mem_total_mb` is what makes headroom a number rather than a feeling.
        With only `mem_peak_mb`, mdt reports that the size ran and says it
        could not judge the margin.

        **Let an out-of-memory error propagate.** Do not catch it and return
        None: mdt separates "this size does not fit" from "this trainer is
        broken" by looking at what came out, and a swallowed OOM reads as the
        second one. Free what you allocated in `teardown` or in a `finally`.

        Not implementing this is a supported choice. The check then reports
        UNAVAILABLE and names the method, which is the honest answer and not
        the same as a pass.
        """
        return None

    def evaluate(self, ctx: Ctx) -> Optional[dict[str, Any]]:
        """Optional. Called on the eval cadence and at the end. Return a flat
        dict of numbers; they are logged and drawn on the dashboard."""
        return None

    def teardown(self, ctx: Ctx) -> None:
        """Optional. Called once when the process is finishing, including after
        a failure, so you can close files or free a device."""


def load_trainer(spec: str) -> Trainer:
    """Import `module:attr` and return an instance. The attr may be a Trainer
    subclass or a zero-argument factory that returns one."""
    import importlib

    if ":" not in spec:
        raise ValueError(f"trainer must be 'module:attr', got {spec!r}")
    mod_name, attr = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    try:
        obj = getattr(module, attr)
    except AttributeError as exc:
        raise ValueError(f"{mod_name} has no attribute {attr!r}") from exc
    if isinstance(obj, Trainer):
        return obj
    if isinstance(obj, type) and issubclass(obj, Trainer):
        return obj()
    if callable(obj):
        made = obj()
        if isinstance(made, Trainer):
            return made
        raise ValueError(f"{spec} returned {type(made).__name__}, not a Trainer")
    raise ValueError(f"{spec} is not a Trainer, a Trainer subclass, or a factory")
