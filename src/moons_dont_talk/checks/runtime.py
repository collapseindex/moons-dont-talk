"""Runtime checks: what the canary actually did, read from telemetry."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional

from ..config import DEFAULT_STEP_TIME_PROFILE_FLOOR_S, JobConfig
from ..findings import FAIL, NA, PASS, PHASE_CANARY, UNAVAILABLE, WARN, Finding
from ..protocol import EVENT_CHECKPOINT, EVENT_END, EVENT_MALFORMED, EVENT_START, EVENT_STEP, parse_loss

# A loss at or below this within a canary from a fresh start is treated as
# collapse, not convergence (F-001). The floor is 1e-4 because HF Trainer
# logs loss rounded to four decimals, so anything finer cannot be observed
# through that adapter (F-005); a trainer that reports a "loss_resolution"
# coarser than this raises the floor to match.
LOSS_COLLAPSE_FLOOR = 1e-4


@dataclass
class CanaryRun:
    """Parsed telemetry plus the process outcome for one launch."""

    label: str
    exit_code: Optional[int]
    timed_out: bool
    wall_s: float
    start: Optional[dict[str, Any]] = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    end: Optional[dict[str, Any]] = None
    malformed: int = 0
    stderr_tail: str = ""

    @classmethod
    def from_events(cls, label: str, events, exit_code: Optional[int], timed_out: bool, wall_s: float, stderr_tail: str = "") -> "CanaryRun":
        run = cls(label=label, exit_code=exit_code, timed_out=timed_out, wall_s=wall_s, stderr_tail=stderr_tail)
        for ev in events:
            kind = ev.get("event")
            if kind == EVENT_START:
                run.start = ev
            elif kind == EVENT_STEP:
                run.steps.append(ev)
            elif kind == EVENT_CHECKPOINT:
                run.checkpoints.append(ev)
            elif kind == EVENT_END:
                run.end = ev
            elif kind == EVENT_MALFORMED:
                run.malformed += 1
        return run

    @property
    def last_step(self) -> int:
        return max((int(s.get("step", 0)) for s in self.steps), default=0)

    @property
    def first_step(self) -> Optional[int]:
        return int(self.steps[0]["step"]) if self.steps else None

    def losses(self) -> list[Optional[float]]:
        return [parse_loss(s.get("loss")) for s in self.steps]

    def step_times(self, warmup: int) -> list[float]:
        vals = []
        for s in self.steps[warmup:]:
            try:
                vals.append(float(s.get("step_time_s")))
            except (TypeError, ValueError):
                continue
        return vals

    def summary(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "wall_s": round(self.wall_s, 3),
            "steps_reported": len(self.steps),
            "first_step": self.first_step,
            "last_step": self.last_step,
            "checkpoints": [c.get("path") for c in self.checkpoints],
            "resumed_from_step": (self.start or {}).get("resumed_from_step"),
            "end_status": (self.end or {}).get("status"),
            "malformed_lines": self.malformed,
        }


def _finite(x: Optional[float]) -> bool:
    return x is not None and math.isfinite(x)


def run_runtime_checks(cfg: JobConfig, run: CanaryRun, target_steps: int) -> list[Finding]:
    req, can = cfg.requirements, cfg.canary
    out: list[Finding] = []

    if run.timed_out:
        out.append(Finding("canary-exit", FAIL, f"canary timed out after {can.timeout_s}s", PHASE_CANARY, run.summary()))
    elif run.exit_code != 0:
        tail = (" stderr: " + run.stderr_tail.strip()[-300:]) if run.stderr_tail.strip() else ""
        out.append(Finding("canary-exit", FAIL, f"trainer exited with code {run.exit_code}.{tail}", PHASE_CANARY, run.summary()))
    elif run.end is None:
        out.append(Finding("canary-exit", FAIL, "trainer exited 0 but never reported an end event (protocol not honored?)", PHASE_CANARY, run.summary()))
    elif run.end.get("status") != "ok":
        out.append(Finding("canary-exit", FAIL, f"trainer reported end status {run.end.get('status')!r}: {run.end.get('message')}", PHASE_CANARY, run.summary()))
    else:
        out.append(Finding("canary-exit", PASS, f"trainer exited cleanly in {run.wall_s:.1f}s", PHASE_CANARY, {"wall_s": round(run.wall_s, 3)}))

    if run.malformed:
        out.append(Finding("canary-telemetry", WARN, f"{run.malformed} malformed telemetry line(s) ignored", PHASE_CANARY, {"malformed": run.malformed}))
    elif not run.steps:
        out.append(Finding("canary-telemetry", FAIL, "no step events received: the trainer did not speak the protocol", PHASE_CANARY, run.summary()))
    else:
        out.append(Finding("canary-telemetry", PASS, f"{len(run.steps)} step events received", PHASE_CANARY))

    if run.last_step >= target_steps:
        out.append(Finding("canary-progress", PASS, f"reached step {run.last_step} (target {target_steps})", PHASE_CANARY, {"last_step": run.last_step}))
    else:
        out.append(Finding("canary-progress", FAIL, f"stopped at step {run.last_step} of {target_steps}", PHASE_CANARY, {"last_step": run.last_step, "target": target_steps}))

    losses = run.losses()
    reported = [l for l in losses if l is not None]
    if not reported:
        out.append(Finding("canary-finite-loss", UNAVAILABLE, "trainer reported no loss values", PHASE_CANARY))
        out.append(Finding("canary-loss-collapse", UNAVAILABLE, "trainer reported no loss values", PHASE_CANARY))
        out.append(Finding("canary-loss-divergence", UNAVAILABLE, "trainer reported no loss values", PHASE_CANARY))
        out.append(Finding("canary-loss-trend", UNAVAILABLE, "trainer reported no loss values", PHASE_CANARY))
    else:
        bad = [i for i, l in enumerate(reported) if not _finite(l)]
        if bad:
            out.append(Finding("canary-finite-loss", FAIL, f"non-finite loss at {len(bad)} step(s); first at reported step index {bad[0]}", PHASE_CANARY, {"non_finite_steps": bad[:10]}))
            out.append(Finding("canary-loss-collapse", NA, "not evaluated: loss was non-finite", PHASE_CANARY))
            out.append(Finding("canary-loss-divergence", NA, "not evaluated: loss was non-finite", PHASE_CANARY))
            out.append(Finding("canary-loss-trend", NA, "not evaluated: loss was non-finite", PHASE_CANARY))
        else:
            out.append(Finding("canary-finite-loss", PASS, f"all {len(reported)} losses finite (first {reported[0]:.4f}, last {reported[-1]:.4f})", PHASE_CANARY))
            resolutions = [float(s.get("loss_resolution")) for s in run.steps if s.get("loss_resolution") is not None]
            floor = max([LOSS_COLLAPSE_FLOOR] + resolutions)
            collapsed = [i for i, l in enumerate(reported) if l <= floor]
            if collapsed:
                out.append(Finding("canary-loss-collapse", WARN, f"loss reached {reported[collapsed[0]]:.2e} at reported step index {collapsed[0]} (floor {floor:.0e}): a loss at zero this early means saturated weights, label leakage, or a toy dataset the model memorized; confirm before trusting the run", PHASE_CANARY, {"collapsed_steps": collapsed[:10], "floor": floor}))
            else:
                out.append(Finding("canary-loss-collapse", PASS, f"loss stayed above {floor:.0e} (min {min(reported):.4f})", PHASE_CANARY, {"floor": floor}))
            k = max(1, len(reported) // 4)
            head, tail = statistics.fmean(reported[:k]), statistics.fmean(reported[-k:])
            peak = max(reported)
            blowup = (peak / head) if head > 0 else 0.0
            if blowup > req.max_loss_blowup_factor:
                out.append(Finding("canary-loss-divergence", FAIL, f"loss rose to {peak:.4g}, {blowup:.0f}x its opening level {head:.4g} (limit {req.max_loss_blowup_factor:g}x): the run is diverging while staying finite; F-006", PHASE_CANARY, {"peak": peak, "head": head, "factor": blowup}))
            else:
                out.append(Finding("canary-loss-divergence", PASS, f"loss peaked at {blowup:.1f}x its opening level (limit {req.max_loss_blowup_factor:g}x)", PHASE_CANARY, {"factor": blowup}))
            if not req.require_loss_decrease:
                out.append(Finding("canary-loss-trend", NA, "loss-decrease requirement disabled", PHASE_CANARY))
            elif len(reported) < 4:
                out.append(Finding("canary-loss-trend", UNAVAILABLE, "fewer than 4 losses; trend not evaluated", PHASE_CANARY))
            elif tail < head:
                out.append(Finding("canary-loss-trend", PASS, f"loss moved {head:.4f} -> {tail:.4f} over the canary (first/last quartile means)", PHASE_CANARY, {"head": head, "tail": tail}))
            else:
                out.append(Finding("canary-loss-trend", WARN, f"loss did not decrease over the canary ({head:.4f} -> {tail:.4f}); short canaries can be noisy, long ones should not be", PHASE_CANARY, {"head": head, "tail": tail}))

    times = run.step_times(can.warmup_steps)
    if len(times) < 3:
        out.append(Finding("canary-step-time", UNAVAILABLE, "fewer than 3 post-warmup step timings", PHASE_CANARY))
    else:
        med = statistics.median(times)
        if med < DEFAULT_STEP_TIME_PROFILE_FLOOR_S:
            out.append(Finding("canary-step-time", NA, f"median step {med * 1000:.1f}ms is below the {DEFAULT_STEP_TIME_PROFILE_FLOOR_S * 1000:.0f}ms profiling floor; variance not meaningful", PHASE_CANARY, {"median_s": med}))
        else:
            cv = (statistics.pstdev(times) / med) if med else 0.0
            status = WARN if cv > req.step_time_cv_warn else PASS
            out.append(Finding("canary-step-time", status, f"median step {med:.3f}s, CV {cv:.2f} (warn above {req.step_time_cv_warn})", PHASE_CANARY, {"median_s": med, "cv": cv}))

    waits = []
    for s in run.steps[can.warmup_steps:]:
        w = s.get("loader_wait_s")
        if w is not None:
            try:
                waits.append(float(w))
            except (TypeError, ValueError):
                pass
    if not waits or not times:
        out.append(Finding("canary-loader-wait", UNAVAILABLE, "trainer did not report loader wait", PHASE_CANARY))
    else:
        share = sum(waits) / max(1e-9, sum(times))
        status = WARN if share > req.loader_wait_warn_share else PASS
        out.append(Finding("canary-loader-wait", status, f"data loading is {share * 100:.0f}% of step time (warn above {req.loader_wait_warn_share * 100:.0f}%)", PHASE_CANARY, {"share": share}))

    mems = [s.get("mem_peak_mb") for s in run.steps if s.get("mem_peak_mb") is not None]
    if not mems:
        out.append(Finding("canary-memory", UNAVAILABLE, "trainer did not report peak memory", PHASE_CANARY))
    else:
        peak = max(float(m) for m in mems)
        out.append(Finding("canary-memory", PASS, f"peak memory {peak:.0f} MB reported", PHASE_CANARY, {"peak_mb": peak}))
    return out
