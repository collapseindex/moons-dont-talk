"""Does this batch size fit? Measured, not calculated.

`per_device_batch_size` is the number most likely to end a run, and the way it
ends one is at hour six on a batch longer than the ones before it. Arithmetic
cannot answer it: activation memory depends on the model, the sequence lengths,
the attention implementation, the optimizer state and whatever the framework
decided to cache. So mdt runs the trainer at that size and reads the number.

That means running your model at a shape mdt chose, which is exactly what the
Trainer API otherwise refuses to do. So `probe_step` is optional, and a trainer
without it gets UNAVAILABLE naming the method, never a pass.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..adapters.probe_entry import (
    ENV_GRAD_ACCUM,
    ENV_OUT_DIR,
    ENV_PARAMS,
    ENV_PROBE_BATCH,
    ENV_PROBE_OUT,
    ENV_SEED,
    ENV_TRAINER,
    ENV_TRAINER_PATH,
    RESULT_ERROR,
    RESULT_OK,
    RESULT_OOM,
    RESULT_UNSUPPORTED,
)
from ..config import JobConfig
from ..findings import FAIL, PASS, PHASE_MEMORY, UNAVAILABLE, WARN, Finding

#: A process the accelerator's driver killed leaves no file and no exit code
#: worth reading. That is still an answer: this size did not survive.
RESULT_KILLED = "killed"
RESULT_TIMEOUT = "timeout"


@dataclass
class Probe:
    """One attempt at one size."""

    micro_batch: int
    result: str
    detail: str = ""
    mem_peak_mb: Optional[float] = None
    mem_total_mb: Optional[float] = None
    wall_s: float = 0.0

    @property
    def fits(self) -> bool:
        return self.result == RESULT_OK

    @property
    def headroom_pct(self) -> Optional[float]:
        """Free device memory after the step, as a percentage of the total."""
        if not self.fits or not self.mem_total_mb or self.mem_peak_mb is None:
            return None
        if self.mem_total_mb <= 0:
            return None
        return max(0.0, 100.0 * (1.0 - self.mem_peak_mb / self.mem_total_mb))

    def to_dict(self) -> dict[str, Any]:
        out = {"micro_batch": self.micro_batch, "result": self.result,
               "wall_s": round(self.wall_s, 2)}
        if self.mem_peak_mb is not None:
            out["mem_peak_mb"] = round(self.mem_peak_mb, 1)
        if self.mem_total_mb is not None:
            out["mem_total_mb"] = round(self.mem_total_mb, 1)
        head = self.headroom_pct
        if head is not None:
            out["headroom_pct"] = round(head, 1)
        if self.detail:
            out["detail"] = self.detail[:300]
        return out


@dataclass
class ProbeSearch:
    """Everything the search tried, and what it concluded."""

    probes: list[Probe] = field(default_factory=list)
    supported: bool = True
    largest_fitting: Optional[int] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported": self.supported,
            "largest_fitting": self.largest_fitting,
            "probes": [p.to_dict() for p in self.probes],
            "error": self.error,
        }


def run_probe(cfg: JobConfig, micro_batch: int, work: Path) -> Probe:
    """Launch one probe process and read what it wrote."""
    out = work / f"probe_{micro_batch}.json"
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env.update({
        ENV_TRAINER: str(cfg.train.trainer or ""),
        ENV_TRAINER_PATH: str(cfg.base_dir),
        ENV_PARAMS: json.dumps(cfg.params or {}),
        ENV_PROBE_BATCH: str(micro_batch),
        ENV_PROBE_OUT: str(out),
        ENV_GRAD_ACCUM: str(cfg.train.grad_accum or 1),
        ENV_SEED: str(cfg.run.seed),
        ENV_OUT_DIR: str(cfg.output_dir),
    })
    cmd = [sys.executable, "-m", "moons_dont_talk.adapters.probe_entry"]

    t0 = time.perf_counter()
    timed_out = False
    try:
        subprocess.run(cmd, cwd=str(cfg.base_dir), env=env, capture_output=True,
                       text=True, timeout=cfg.probe.timeout_s, check=False)
    except subprocess.TimeoutExpired:
        timed_out = True
    except OSError as exc:
        return Probe(micro_batch, RESULT_ERROR, f"could not launch the probe: {exc}",
                     wall_s=time.perf_counter() - t0)
    wall = time.perf_counter() - t0

    if out.exists():
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            return Probe(
                micro_batch=int(data.get("micro_batch", micro_batch)),
                result=str(data.get("result", RESULT_ERROR)),
                detail=str(data.get("detail", "")),
                mem_peak_mb=data.get("mem_peak_mb"),
                mem_total_mb=data.get("mem_total_mb"),
                wall_s=float(data.get("wall_s") or wall),
            )
    if timed_out:
        return Probe(micro_batch, RESULT_TIMEOUT,
                     f"no answer in {cfg.probe.timeout_s}s", wall_s=wall)
    # No file. The process did not get to its own `finally`, which on an
    # accelerator usually means something outside the process ended it.
    return Probe(micro_batch, RESULT_KILLED,
                 "the probe process died without reporting", wall_s=wall)


def search_micro_batch(cfg: JobConfig, work: Path,
                       launch: Any = run_probe) -> ProbeSearch:
    """Find the largest size that fits with the headroom the config asks for.

    Starts at the configured size, because the useful answer most of the time
    is "yes, and here is the margin". If that does not hold, it bisects
    downward, which costs a handful of probes rather than one per size.
    """
    search = ProbeSearch()
    want = max(1, int(cfg.train.per_device_batch_size or 1))
    budget = max(1, int(cfg.probe.max_probes))
    floor_pct = float(cfg.probe.min_headroom_pct)

    def good(p: Probe) -> bool:
        """Fits, and leaves the margin asked for when the margin is knowable."""
        if not p.fits:
            return False
        head = p.headroom_pct
        return True if head is None else head >= floor_pct

    first = launch(cfg, want, work)
    search.probes.append(first)
    if first.result == RESULT_UNSUPPORTED:
        search.supported = False
        return search
    if first.result in (RESULT_ERROR,):
        search.error = first.detail
        return search
    if good(first):
        search.largest_fitting = want
        return search

    # Bisect [1, want) for the largest size that holds. `lo` is known good once
    # anything passes; until then nothing has been proven to fit at all.
    lo, hi = 0, want - 1
    while hi >= 1 and len(search.probes) < budget and lo < hi:
        mid = (lo + hi + 1) // 2
        p = launch(cfg, mid, work)
        search.probes.append(p)
        if p.result == RESULT_ERROR:
            search.error = p.detail
            break
        if good(p):
            lo = mid
        else:
            hi = mid - 1
    if lo >= 1:
        search.largest_fitting = lo
    elif hi >= 1 and len(search.probes) < budget:
        p = launch(cfg, 1, work)
        search.probes.append(p)
        if good(p):
            search.largest_fitting = 1
    return search


def check_micro_batch(cfg: JobConfig, search: ProbeSearch) -> Finding:
    """Report what the probes measured, and nothing they did not."""
    want = max(1, int(cfg.train.per_device_batch_size or 1))
    floor_pct = float(cfg.probe.min_headroom_pct)
    evidence: dict[str, Any] = {"configured": want, "min_headroom_pct": floor_pct,
                                **search.to_dict()}

    if not search.supported:
        return Finding(
            "memory-micro-batch", UNAVAILABLE,
            f"batch size not measured: this trainer does not implement probe_step, so "
            f"whether {want} fits is unknown rather than fine",
            PHASE_MEMORY, evidence)
    if search.error:
        return Finding(
            "memory-micro-batch", UNAVAILABLE,
            f"batch size not measured: the probe failed for a reason that is not "
            f"memory ({search.error[:160]})",
            PHASE_MEMORY, evidence)

    at_want = next((p for p in search.probes if p.micro_batch == want), None)
    largest = search.largest_fitting

    if at_want is not None and at_want.fits:
        head = at_want.headroom_pct
        peak = f"{at_want.mem_peak_mb:,.0f} MB" if at_want.mem_peak_mb else "an unreported peak"
        if head is None:
            return Finding(
                "memory-micro-batch", UNAVAILABLE,
                f"micro-batch {want} ran and used {peak}, but the trainer did not report "
                f"the device total, so the margin was not judged",
                PHASE_MEMORY, evidence)
        if head >= floor_pct:
            return Finding(
                "memory-micro-batch", PASS,
                f"micro-batch {want} fits: {peak} peak, {head:.0f}% free "
                f"(the floor is {floor_pct:.0f}%)",
                PHASE_MEMORY, evidence)
        return Finding(
            "memory-micro-batch", WARN,
            f"micro-batch {want} fits with {head:.0f}% free, under the {floor_pct:.0f}% floor. "
            + (f"{largest} left enough room."
               if largest and largest < want else
               "A longer batch than the one probed is what runs out."),
            PHASE_MEMORY, evidence)

    what = "ran out of memory" if (at_want and at_want.result == RESULT_OOM) else \
           "did not survive" if at_want else "was not measured"
    tail = (f"{largest} is the largest that did, with room to spare."
            if largest else "Nothing down to 1 fit within the budget of probes.")
    return Finding(
        "memory-micro-batch", FAIL,
        f"micro-batch {want} {what}. {tail}",
        PHASE_MEMORY, evidence)


def run_memory_checks(cfg: JobConfig, work: Path) -> tuple[list[Finding], ProbeSearch]:
    """The full gate's memory phase. Never reached by the quick pass."""
    if not cfg.probe.micro_batch:
        return ([Finding("memory-micro-batch", UNAVAILABLE,
                         "batch size not measured: probe.micro_batch is off",
                         PHASE_MEMORY, {"configured": cfg.train.per_device_batch_size})],
                ProbeSearch(supported=False))
    if not cfg.train.trainer:
        return ([Finding("memory-micro-batch", UNAVAILABLE,
                         "batch size not measured: probing needs a Trainer, and this job "
                         "runs a command",
                         PHASE_MEMORY, {"configured": cfg.train.per_device_batch_size})],
                ProbeSearch(supported=False))
    work.mkdir(parents=True, exist_ok=True)
    search = search_micro_batch(cfg, work)
    return [check_micro_batch(cfg, search)], search
