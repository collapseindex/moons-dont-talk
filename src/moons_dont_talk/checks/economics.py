"""Economics: how long, how much, against what you said you could spend.

A projection is a canary step time times the planned step count. It is
honest about being a projection, and it is never invented: no rate, no
cost estimate.
"""

from __future__ import annotations

import statistics
from typing import Any

from ..config import JobConfig
from ..findings import FAIL, NA, PASS, PHASE_ECONOMICS, UNAVAILABLE, Finding
from .runtime import CanaryRun

SECONDS_PER_HOUR = 3600.0


def project(cfg: JobConfig, run: CanaryRun) -> dict[str, Any]:
    times = run.step_times(cfg.canary.warmup_steps)
    med = statistics.median(times) if times else None
    steps = cfg.train.max_steps
    hours = (med * steps / SECONDS_PER_HOUR) if (med is not None and steps) else None
    rate = cfg.economics.gpu_hourly_usd
    devices = max(1, cfg.train.num_devices)
    cost = (hours * rate * devices) if (hours is not None and rate is not None) else None
    return {
        "median_step_s": med,
        "planned_steps": steps,
        "projected_hours": hours,
        "gpu_hourly_usd": rate,
        "num_devices": devices,
        "projected_cost_usd": cost,
        "basis": f"median of {len(times)} post-warmup canary steps" if times else "no step timings",
    }


def run_economics_checks(cfg: JobConfig, run: CanaryRun) -> tuple[list[Finding], dict[str, Any]]:
    req = cfg.requirements
    p = project(cfg, run)
    out: list[Finding] = []

    if p["projected_hours"] is None:
        out.append(Finding("econ-runtime", UNAVAILABLE, "runtime not projected (needs canary step timings and train.max_steps)", PHASE_ECONOMICS, p))
    else:
        h = p["projected_hours"]
        detail = f"projected {h:.2f} h at {p['median_step_s']:.3f}s/step x {p['planned_steps']:,} steps ({p['basis']})"
        if req.max_hours is not None and h > req.max_hours:
            out.append(Finding("econ-runtime", FAIL, detail + f"; exceeds max_hours {req.max_hours}", PHASE_ECONOMICS, p))
        else:
            out.append(Finding("econ-runtime", PASS, detail + (f"; within max_hours {req.max_hours}" if req.max_hours is not None else ""), PHASE_ECONOMICS, p))

    if p["projected_cost_usd"] is None:
        if p["gpu_hourly_usd"] is None:
            status = FAIL if req.max_cost_usd is not None else NA
            out.append(Finding("econ-cost", status, "cost NOT ESTIMATED: economics.gpu_hourly_usd not set" + (" (max_cost_usd declared, so this blocks)" if status == FAIL else ""), PHASE_ECONOMICS, p))
        else:
            out.append(Finding("econ-cost", UNAVAILABLE, "cost not projected (no runtime projection)", PHASE_ECONOMICS, p))
    else:
        c = p["projected_cost_usd"]
        detail = f"projected ${c:,.2f} ({p['projected_hours']:.2f} h x ${p['gpu_hourly_usd']}/h x {p['num_devices']} device(s))"
        if req.max_cost_usd is not None and c > req.max_cost_usd:
            out.append(Finding("econ-cost", FAIL, detail + f"; exceeds max_cost_usd ${req.max_cost_usd:,.2f}", PHASE_ECONOMICS, p))
        else:
            out.append(Finding("econ-cost", PASS, detail + (f"; within max_cost_usd ${req.max_cost_usd:,.2f}" if req.max_cost_usd is not None else ""), PHASE_ECONOMICS, p))
    return out, p
