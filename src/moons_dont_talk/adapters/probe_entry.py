"""Run one `Trainer.probe_step` and report what it cost, as its own process.

A probe is not training, so it does not go through the step loop. It gets its
own entry point for the same reason the canary gets its own process: an
out-of-memory error is not something you recover from inside the process that
hit it, and the only honest way to ask "does this size fit" more than once is
to ask it in a process that can die.

Driven by the environment, like everything else here:

    MDT_TRAINER        module:attr of the Trainer to probe
    MDT_TRAINER_PATH   directory to put on sys.path first
    MDT_PARAMS         JSON object handed to the trainer as ctx.params
    MDT_PROBE_BATCH    the micro-batch size to try
    MDT_PROBE_OUT      path to write the one-line JSON result to
    MDT_GRAD_ACCUM     carried into ctx, unchanged
    MDT_SEED           carried into ctx, unchanged
    MDT_OUT_DIR        the run directory

The result file is written whatever happens, because "the process died and left
nothing" and "this size does not fit" are different answers and a caller that
cannot tell them apart will report the wrong one.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from ..trainer import Ctx, load_trainer

ENV_TRAINER = "MDT_TRAINER"
ENV_TRAINER_PATH = "MDT_TRAINER_PATH"
ENV_PARAMS = "MDT_PARAMS"
ENV_PROBE_BATCH = "MDT_PROBE_BATCH"
ENV_PROBE_OUT = "MDT_PROBE_OUT"
ENV_GRAD_ACCUM = "MDT_GRAD_ACCUM"
ENV_SEED = "MDT_SEED"
ENV_OUT_DIR = "MDT_OUT_DIR"

#: Substrings that mean an accelerator ran out of memory rather than the
#: trainer being wrong. Every framework spells it differently and none of them
#: use a shared exception type, so this is matched on the text. Getting it wrong
#: in the safe direction reports "the probe failed" instead of "it did not fit",
#: which is a worse answer but never a false one.
OOM_MARKERS = (
    "out of memory",
    "outofmemory",
    "cuda_error_out_of_memory",
    "resource_exhausted",
    "resourceexhausted",
    "can't allocate memory",
    "cannot allocate memory",
    "failed to allocate",
    "insufficient memory",
    "hip out of memory",
    "mps backend out of memory",
)

#: Exception class names that are unambiguous on their own.
OOM_TYPES = ("OutOfMemoryError", "OutOfMemoryException", "ResourceExhaustedError")

RESULT_OK = "ok"
RESULT_OOM = "oom"
RESULT_ERROR = "error"
RESULT_UNSUPPORTED = "unsupported"


def looks_like_oom(exc: BaseException) -> bool:
    """Whether this exception is the accelerator saying no, rather than a bug.

    The distinction is the whole point of the probe. "This size does not fit"
    is a measurement; "your trainer raised" is a broken probe, and reporting
    the second as the first would quietly shrink somebody's batch size because
    of a typo in their data loader.
    """
    if type(exc).__name__ in OOM_TYPES:
        return True
    for cls in type(exc).__mro__:
        if cls.__name__ in OOM_TYPES:
            return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in OOM_MARKERS)


def _int_env(name: str, default: int = 0) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw not in (None, "") else default
    except ValueError:
        return default


def _write(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def main() -> int:
    out = Path(os.environ.get(ENV_PROBE_OUT) or "probe.json")
    batch = _int_env(ENV_PROBE_BATCH, 1)
    result: dict[str, Any] = {"micro_batch": batch, "result": RESULT_ERROR,
                              "detail": "the probe did not report", "wall_s": 0.0}

    extra = os.environ.get(ENV_TRAINER_PATH)
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)

    try:
        params = json.loads(os.environ.get(ENV_PARAMS) or "{}")
    except json.JSONDecodeError:
        params = {}

    t0 = time.perf_counter()
    trainer = None
    ctx = Ctx(
        group=batch,
        grad_accum=_int_env(ENV_GRAD_ACCUM, 1),
        seed=_int_env(ENV_SEED, 0),
        out_dir=Path(os.environ.get(ENV_OUT_DIR) or "."),
        params=params if isinstance(params, dict) else {},
    )

    try:
        trainer = load_trainer(os.environ.get(ENV_TRAINER) or "")
        # A trainer that has not overridden the capability is not a failure and
        # not a fit. It is a question this trainer cannot answer.
        from ..trainer import Trainer as Base

        if type(trainer).probe_step is Base.probe_step:
            result.update(result=RESULT_UNSUPPORTED,
                          detail=f"{type(trainer).__name__} does not implement probe_step")
            _write(out, {**result, "wall_s": round(time.perf_counter() - t0, 3)})
            return 0

        trainer.setup(ctx)
        cost = trainer.probe_step(ctx, batch)
        cost = cost if isinstance(cost, dict) else {}
        result.update(
            result=RESULT_OK,
            detail=f"one step at micro-batch {batch} completed",
            mem_peak_mb=_number(cost.get("mem_peak_mb")),
            mem_total_mb=_number(cost.get("mem_total_mb")),
            reported=({k: v for k, v in cost.items()
                       if k not in ("mem_peak_mb", "mem_total_mb")} or None),
        )
    except BaseException as exc:  # noqa: BLE001 - an OOM can be a BaseException
        kind = RESULT_OOM if looks_like_oom(exc) else RESULT_ERROR
        result.update(
            result=kind,
            detail=f"{type(exc).__name__}: {exc}"[:600],
            traceback=(None if kind == RESULT_OOM else traceback.format_exc()[-2000:]),
        )
    finally:
        if trainer is not None:
            try:
                trainer.teardown(ctx)
            except Exception:  # a failing teardown must not rewrite the answer
                pass
        result["wall_s"] = round(time.perf_counter() - t0, 3)
        _write(out, result)

    # The exit code is not the answer; the file is. A process killed by the
    # OOM killer never gets here at all, which is why the caller treats a
    # missing file as its own outcome rather than as a failure to fit.
    return 0


def _number(v: Any) -> Any:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


if __name__ == "__main__":
    raise SystemExit(main())
