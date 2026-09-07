"""moons-dont-talk: preflight gate and supervised runner for ML training.

Moons don't talk. Receipts do.

    from moons_dont_talk import Recipe, Ctx

`mdt gate` checks a job before the accelerators get it. `mdt run` gates it
and then runs it: driving the steps, writing checkpoints, resuming from one
if the process dies, stopping at the budget you declared, and issuing a
receipt for what actually happened.
"""

__version__ = "0.3.0"
ENGINE_NAME = "moons-dont-talk"

from .recipe import Ctx, Recipe  # noqa: E402

__all__ = ["Ctx", "Recipe", "__version__", "ENGINE_NAME"]
