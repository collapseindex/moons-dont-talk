"""moons-dont-talk: preflight gate and supervised runner for ML training.

Moons don't talk. Receipts do.

    from moons_dont_talk import Trainer, Ctx

`mdt gate` checks a job before the accelerators get it. `mdt run` gates it
and then runs it: driving the steps, writing checkpoints, resuming from one
if the process dies, stopping at the budget you declared, and issuing a
receipt for what actually happened.
"""

__version__ = "0.17.0"
ENGINE_NAME = "moons-dont-talk"

from .trainer import Ctx, Trainer  # noqa: E402

#: `Recipe` was the name through v0.3.0. Kept so existing code imports cleanly.
Recipe = Trainer

__all__ = ["Ctx", "Trainer", "Recipe", "__version__", "ENGINE_NAME"]
