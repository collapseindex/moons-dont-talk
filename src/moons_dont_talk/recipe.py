"""Deprecated: this module was renamed to `trainer`.

`Recipe` is `Trainer`. Both names work; `trainer` is the one that is
documented, because every other tool in the ecosystem uses "recipe" for a
preset it ships rather than a pointer to your own class.
"""

from .trainer import Ctx, Trainer, load_trainer  # noqa: F401

Recipe = Trainer
load_recipe = load_trainer

__all__ = ["Ctx", "Trainer", "Recipe", "load_trainer", "load_recipe"]
