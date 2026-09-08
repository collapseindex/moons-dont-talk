"""The supervised run: gate, launch, watch, resume, receipt.

The canary was always a training run with a cap on it. This removes the
cap and keeps everything else: the trainer is a fresh subprocess driven
by the protocol, progress is read from telemetry rather than from what
the process printed, checkpoints are written on a cadence, and the run
ends with a receipt bound to the same fingerprints as the gate.

Three things happen here that a hand-written launcher usually does not:

- **A crash resumes.** If the process dies non-zero and a checkpoint
  exists, the run relaunches from it, up to `run.max_restarts`. This is
  the preempted-GPU case, and it is why checkpoints exist.
- **The budget is enforced, not projected.** Hours and dollars are
  measured while the run burns them, and the run is stopped at the limit
  declared in `requirements`. A projection you never check is a wish.
- **The verdict is written down.** Whatever happened, the run produces a
  receipt saying so, including the runs that failed.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .approval import status as approval_status
from .canary import build_command, trainer_env, training_script
from .fingerprint import dataset_snapshot
from .config import JobConfig
from .dashboard import write_dashboard
from .findings import FAIL, PASS, UNAVAILABLE, WARN, Finding
from .gate import resolve_work_dir, run_plan
from .protocol import (
    ENV_CHECKPOINT_DIR,
    ENV_CHECKPOINT_EVERY,
    ENV_MAX_STEPS,
    ENV_RESUME_FROM,
    ENV_TELEMETRY,
    EVENT_CHECKPOINT,
    EVENT_END,
    EVENT_STEP,
    parse_loss,
)
from .receipt import build_receipt, stamp_now, write_receipt

PHASE_RUN = "run"
CHECKPOINT_PREFIX = "step-"
STATE_FILE = ".mdt_checkpoint.json"
#: How many step lines the run page keeps. It shows the tail of a run, and
#: holding a hundred thousand rows to display forty is a leak with a view.
STREAM_KEEP = 400
#: Touch this file in a run's work directory and the run stops at the next poll,
#: the same way a blown budget stops it. It is how the browser stops a run that
#: was started in a terminal.
STOP_FILE = ".mdt_stop"
POLL_S = 0.5
STDERR_TAIL_CHARS = 4000


def latest_checkpoint_dir(ckpt_dir: Path) -> Optional[tuple[int, Path]]:
    """The highest COMPLETE checkpoint on disk, not the one a log claims.

    Complete means the state file is there, which the writer only creates after
    the trainer's save has returned. A directory left half-written by a killed
    process has files in it and is not a checkpoint (D-009); resuming from one
    is worse than not resuming at all, because it looks like it worked."""
    if not ckpt_dir.exists():
        return None
    best: Optional[tuple[int, Path]] = None
    for p in ckpt_dir.iterdir():
        if not p.is_dir() or not p.name.startswith(CHECKPOINT_PREFIX):
            continue
        try:
            step = int(p.name[len(CHECKPOINT_PREFIX):])
        except ValueError:
            continue
        if (p / STATE_FILE).exists() and (best is None or step > best[0]):
            best = (step, p)
    return best


def incomplete_checkpoints(ckpt_dir: Path) -> list[Path]:
    """Checkpoint directories with no state file: started and never finished."""
    if not ckpt_dir.exists():
        return []
    out = []
    for p in ckpt_dir.iterdir():
        if p.is_dir() and p.name.startswith(CHECKPOINT_PREFIX) and not (p / STATE_FILE).exists():
            out.append(p)
    return sorted(out)


@dataclass
class Attempt:
    index: int
    resumed_from_step: Optional[int]
    exit_code: Optional[int]
    steps_done: int
    wall_s: float
    stderr_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.index,
            "resumed_from_step": self.resumed_from_step,
            "exit_code": self.exit_code,
            "steps_reached": self.steps_done,
            "wall_s": round(self.wall_s, 2),
        }


#: What an event is allowed to say about itself. Deliberately not a Finding
#: status: a finding judges the job, an event reports what happened to it. A
#: restart is not a WARN about your config, it is a thing that occurred.
EVENT_NOTE, EVENT_WARN, EVENT_FAIL = "note", "warn", "fail"


@dataclass
class Event:
    """One decision or milestone, with what the supervisor knew at the time.

    A log line says something happened and then scrolls away. An event says
    what happened, when, at which step, and on what evidence, which is the
    difference between a scrollback and a record you can ask questions of.
    """

    at_s: float
    kind: str
    summary: str
    step: Optional[int] = None
    level: str = EVENT_NOTE
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "at_s": round(self.at_s, 2),
            "kind": self.kind,
            "summary": self.summary,
            "step": self.step,
            "level": self.level,
            "evidence": self.evidence,
        }


@dataclass
class RunResult:
    findings: list[Finding] = field(default_factory=list)
    attempts: list[Attempt] = field(default_factory=list)
    steps_done: int = 0
    target_steps: Optional[int] = None
    losses: list[tuple[int, float]] = field(default_factory=list)
    checkpoints: list[int] = field(default_factory=list)   # steps a checkpoint was written at
    # anything else the trainer reported: grad_norm, lr, tokens_per_s, eval metrics
    metrics: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    wall_s: float = 0.0
    cost_usd: Optional[float] = None
    stopped_reason: Optional[str] = None
    hung_reason: Optional[str] = None
    telemetry_path: Optional[str] = None
    #: One entry per step, as the trainer reported it: the stream the run page
    #: shows. Bounded, because a 100,000 step run should not hold 100,000 rows
    #: of it in memory to display the last forty.
    stream: list[dict[str, Any]] = field(default_factory=list)
    epoch: int = 0
    dashboard_path: Optional[str] = None
    receipt: Optional[dict[str, Any]] = None
    receipt_path: Optional[Path] = None
    gate_findings: list[Finding] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    def curve(self) -> list[tuple[int, float]]:
        """One point per step, in step order. A resume replays the steps between
        the last checkpoint and the crash, so the raw list holds a step number
        twice; the later value is the one that happened (D-013)."""
        by_step: dict[int, float] = {}
        for step, loss in self.losses:
            by_step[step] = loss
        return sorted(by_step.items())

    def metric_summary(self) -> dict[str, dict[str, Any]]:
        """Final, lowest and highest for every series the trainer reported.

        No "best". Whether high or low is better depends on what the number
        means, and mdt does not know: accuracy and perplexity are both just
        floats here. Recording all three lets a reader decide, and refuses to
        make a claim the tool cannot support."""
        out: dict[str, dict[str, Any]] = {}
        for key, points in self.metrics.items():
            series = sorted(dict(points).items())
            if not series:
                continue
            values = [v for _, v in series]
            lo = min(range(len(values)), key=values.__getitem__)
            hi = max(range(len(values)), key=values.__getitem__)
            out[key] = {
                "final": values[-1], "final_step": series[-1][0],
                "min": values[lo], "min_step": series[lo][0],
                "max": values[hi], "max_step": series[hi][0],
                "n": len(values),
            }
        return out

    def summary(self) -> dict[str, Any]:
        curve = self.curve()
        first = curve[0][1] if curve else None
        last = curve[-1][1] if curve else None
        return {
            "steps_reached": self.steps_done,
            "target_steps": self.target_steps,
            "attempts": [a.to_dict() for a in self.attempts],
            "wall_s": round(self.wall_s, 2),
            "cost_usd": self.cost_usd,
            "first_loss": first,
            "last_loss": last,
            "stopped_reason": self.stopped_reason,
            "hung_reason": self.hung_reason,
            "checkpoints": sorted(set(self.checkpoints)),
            "metrics": sorted(self.metrics),
            "metric_summary": self.metric_summary(),
            "events": [e.to_dict() for e in self.events],
            "telemetry": self.telemetry_path,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "checks": [f.to_dict() for f in self.findings],
            "run": self.summary(),
            "receipt": self.receipt,
            "receipt_path": str(self.receipt_path) if self.receipt_path else None,
            "dashboard": self.dashboard_path,
        }


def _trainer_env(cfg: JobConfig, work: Path, ckpt_dir: Path, tele: Path, resume: Optional[Path]) -> dict[str, str]:
    """The trainer's identity from `trainer_env`, plus what this launch adds."""
    env = dict(os.environ)
    env.update(trainer_env(cfg))
    env[ENV_TELEMETRY] = str(tele)
    env[ENV_CHECKPOINT_DIR] = str(ckpt_dir)
    env[ENV_CHECKPOINT_EVERY] = str(cfg.train.checkpoint_every or 0)
    env[ENV_MAX_STEPS] = str(cfg.train.max_steps) if cfg.train.max_steps else ""
    env[ENV_RESUME_FROM] = str(resume) if resume else ""
    return env


def _tail_events(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read whatever is new in the telemetry file since `offset`. Partial last
    lines are left for the next poll rather than parsed as malformed."""
    if not path.exists():
        return [], offset
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        fh.seek(offset)
        chunk = fh.read()
        new_offset = fh.tell()
    if not chunk:
        return [], offset
    if not chunk.endswith("\n"):
        cut = chunk.rfind("\n")
        if cut == -1:
            return [], offset
        new_offset = offset + len(chunk[: cut + 1].encode("utf-8"))
        chunk = chunk[: cut + 1]
    events = []
    for line in chunk.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            events.append(obj)
    return events, new_offset


def _fmt_eta(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "?"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def run_training(
    cfg: JobConfig,
    with_gate: bool = True,
    on_line: Optional[Callable[[str], None]] = None,
    dashboard: bool = True,
    should_stop: Optional[Callable[[], bool]] = None,
    on_event: Optional[Callable[["Event"], None]] = None,
) -> RunResult:
    """Gate, launch, watch, resume, receipt.

    `should_stop` is polled between checks; when it returns True the run is
    stopped the same way a blown budget stops it, which means the current
    process is terminated and the last checkpoint stands. Asking to stop is a
    decision, not a failure, so it ends WARN rather than FAIL.

    `on_event` is called with each `Event` as it is recorded, so a caller can
    show the timeline while the run is still going rather than after it."""
    say = on_line or (lambda line: print(line, flush=True))
    stamp = stamp_now()
    work_root, _fallback = resolve_work_dir(cfg)
    work = work_root / "run"
    work.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(cfg.run.checkpoint_dir) if cfg.run.checkpoint_dir else work / "ckpt"
    if not ckpt_dir.is_absolute():
        ckpt_dir = cfg.base_dir / ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    result = RunResult(target_steps=cfg.train.max_steps)
    stop_file = work / STOP_FILE
    stop_file.unlink(missing_ok=True)
    t_events = time.perf_counter()
    wall_start = time.time()

    def record(kind: str, summary: str, level: str = EVENT_NOTE,
               step: Optional[int] = None, at_s: Optional[float] = None,
               **evidence: Any) -> None:
        """Write down a decision and what it was based on.

        `at_s` overrides the clock for things the trainer timestamped itself.
        The supervisor reads telemetry in polls, so four checkpoints written
        over a minute are all seen at once; using the read time would put them
        at the same instant and the timeline would be reporting the poller
        rather than the run.
        """
        when = at_s if at_s is not None else (time.perf_counter() - t_events)
        ev = Event(max(0.0, when), kind, summary,
                   step if step is not None else (result.steps_done or None),
                   level, evidence)
        result.events.append(ev)
        # Beside the telemetry, so anything watching this run from outside the
        # process can read the supervisor's decisions too, not only the
        # trainer's steps.
        try:
            with events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev.to_dict(), sort_keys=True) + "\n")
        except OSError:
            pass
        if on_event is not None:
            on_event(ev)

    def told_at(ev: dict[str, Any]) -> Optional[float]:
        """When the trainer says it happened, in seconds since this run began."""
        ts = ev.get("ts")
        return (ts - wall_start) if isinstance(ts, (int, float)) else None

    tele = work / f"{stamp}_run.jsonl"
    events_path = work / f"{stamp}_events.jsonl"
    result.telemetry_path = str(tele)
    log_path = work / f"{stamp}_run.log"
    dash_path = work / f"{stamp}_dashboard.html"

    # A config somebody else wrote does not run until a person has said yes to
    # it. This is before the gate on purpose: the gate asks whether the job is
    # sound, and this asks whether anyone chose it.
    appr = approval_status(cfg.path) if cfg.path else None
    if appr is not None and appr.blocks_run:
        result.findings.append(Finding("run-approval", FAIL, appr.detail, PHASE_RUN,
                                       {"state": appr.state, "imported": appr.imported}))
        record("approval-refused", "Refused to start: the config has not been approved",
               EVENT_FAIL, state=appr.state, imported=appr.imported, detail=appr.detail)
        say(f"[run] not approved: {appr.detail}")
        say("[run] review it with `mdt ui`, or approve it with `mdt approve`. Nothing was run.")
        _finish(cfg, result, stamp, work_root, tele, dash_path, dashboard)
        return result
    if appr is not None and appr.approval:
        result.findings.append(Finding("run-approval", PASS, appr.detail, PHASE_RUN,
                                       {"approval": appr.approval}))
        record("approval", "A person approved this exact config", **{
            "by": (appr.approval or {}).get("by"),
            "config_sha256": (appr.approval or {}).get("config_sha256"),
        })

    if with_gate:
        gate_findings = run_plan(cfg)
        result.gate_findings = gate_findings
        blocking = [f for f in gate_findings if f.status == FAIL]
        for f in gate_findings:
            if f.status in (FAIL, WARN):
                say(f"  {f.status}  {f.check_id:<28} {f.detail}")
        if blocking:
            result.findings.append(
                Finding("run-gate", FAIL, f"{len(blocking)} blocking finding(s) before launch; nothing was run", PHASE_RUN)
            )
            record("gate-refused",
                   f"Refused to launch: {len(blocking)} blocking finding(s) in the gate",
                   EVENT_FAIL, blocking=[f.check_id for f in blocking],
                   details=[f.detail for f in blocking])
            say("gate failed. Nothing launched. Fix the findings or run with --no-gate.")
            _finish(cfg, result, stamp, work_root, tele, dash_path, dashboard)
            return result
        result.findings.append(Finding("run-gate", PASS, f"{len(gate_findings)} static checks passed before launch", PHASE_RUN))
        warned = [f.check_id for f in gate_findings if f.status == WARN]
        record("gate-passed", f"Gate cleared {len(gate_findings)} checks before launch",
               checks=len(gate_findings), warnings=warned)

    # Resume automatically from whatever is on disk, so a re-invocation after a
    # laptop sleeping continues instead of restarting.
    resume: Optional[Path] = None
    if cfg.run.resume:
        found = latest_checkpoint_dir(ckpt_dir)
        if found:
            resume = found[1]
            result.steps_done = found[0]
            record("resumed", f"Picked up an existing checkpoint at step {found[0]}",
                   step=found[0], checkpoint=found[1].name, path=str(found[1]))
            say(f"resuming from {found[1].name}")
            if cfg.train.max_steps and found[0] >= cfg.train.max_steps:
                # Re-running a finished run is a no-op, which is correct, but a
                # silent no-op looks identical to a run that did nothing wrong.
                result.findings.append(Finding(
                    "run-completed", PASS,
                    f"already at step {found[0]} of {cfg.train.max_steps}; nothing to do. "
                    f"Delete {ckpt_dir} or raise train.max_steps to train further.",
                    PHASE_RUN,
                ))
                record("nothing-to-do",
                       f"Already at step {found[0]} of {cfg.train.max_steps}; did not launch",
                       step=found[0], max_steps=cfg.train.max_steps,
                       checkpoint_dir=str(ckpt_dir))
                say(f"already at step {found[0]} of {cfg.train.max_steps}. Nothing to do.")
                _finish(cfg, result, stamp, work_root, tele, dash_path, dashboard)
                return result

    rate = cfg.economics.gpu_hourly_usd
    devices = max(1, cfg.train.num_devices or 1)
    max_hours = cfg.requirements.max_hours
    max_cost = cfg.requirements.max_cost_usd
    t_run = time.perf_counter()
    offset = 0
    attempt_index = 0
    restarts_used = 0
    zero_progress_streak = 0
    last_dash = 0.0

    while True:
        attempt_index += 1
        env = _trainer_env(cfg, work, ckpt_dir, tele, resume)
        cmd = build_command(cfg)
        t0 = time.perf_counter()
        start_steps = result.steps_done
        record("attempt-started",
               f"Attempt {attempt_index} launched"
               + (f", resuming from step {start_steps}" if resume else " from scratch"),
               step=start_steps or None, attempt=attempt_index,
               resuming_from=(str(resume) if resume else None),
               command=" ".join(cmd))
        say(f"[run] attempt {attempt_index}: {' '.join(cmd[:3])}{' ...' if len(cmd) > 3 else ''}")
        try:
            log_fh = log_path.open("a", encoding="utf-8")
        except OSError:
            log_fh = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cfg.base_dir),
                env=env,
                stdout=log_fh or subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except OSError as exc:
            if log_fh:
                log_fh.close()
            result.attempts.append(Attempt(attempt_index, None, -1, result.steps_done, 0.0, str(exc)))
            result.findings.append(Finding("run-launch", FAIL, f"could not launch {cmd[0]!r}: {exc}", PHASE_RUN))
            record("launch-failed", f"Could not launch {cmd[0]!r}", EVENT_FAIL,
                   attempt=attempt_index, error=f"{type(exc).__name__}: {exc}",
                   command=" ".join(cmd))
            break

        attempt_started_at = start_steps if resume else None
        stopped = None
        stalled = None
        last_event_at = time.perf_counter()
        step_times: list[float] = []
        prev_step_at = time.perf_counter()
        while True:
            events, offset = _tail_events(tele, offset)
            if events:
                last_event_at = time.perf_counter()
            for ev in events:
                kind = ev.get("event")
                if kind == EVENT_STEP:
                    if isinstance(ev.get("epoch"), int):
                        result.epoch = ev["epoch"]
                    result.stream.append({
                        "step": ev.get("step"), "loss": parse_loss(ev.get("loss")),
                        "epoch": ev.get("epoch"), "batch": ev.get("batch_in_epoch"),
                        "step_time_s": ev.get("step_time_s"),
                        "mem_peak_mb": ev.get("mem_peak_mb"),
                    })
                    del result.stream[:-STREAM_KEEP]
                    step = ev.get("step")
                    loss = parse_loss(ev.get("loss"))
                    now = time.perf_counter()
                    step_times.append(now - prev_step_at)
                    prev_step_at = now
                    if len(step_times) > 50:
                        del step_times[0]
                    if isinstance(step, int):
                        result.steps_done = max(result.steps_done, step)
                    if loss is not None and loss == loss and isinstance(step, int):
                        result.losses.append((step, loss))
                elif kind == EVENT_CHECKPOINT and isinstance(ev.get("step"), int):
                    result.checkpoints.append(ev["step"])
                    record("checkpoint", f"Checkpoint written at step {ev['step']}",
                           step=ev["step"], at_s=told_at(ev), path=ev.get("path"))
                elif kind in ("metrics", "eval") and isinstance(ev.get("step"), int):
                    if result.stream and result.stream[-1]["step"] == ev.get("step"):
                        result.stream[-1].setdefault("extra", {}).update(
                            {k: v for k, v in (ev.get("metrics") or {}).items()})
                    for key, val in (ev.get("metrics") or {}).items():
                        try:
                            f = float(val)
                        except (TypeError, ValueError):
                            continue
                        if f == f:                       # a NaN metric is not a data point
                            result.metrics.setdefault(str(key), []).append((ev["step"], f))
                elif kind == EVENT_END and ev.get("status") == "error":
                    record("trainer-error", "The trainer reported an error and stopped",
                           EVENT_FAIL, at_s=told_at(ev), message=str(ev.get("message") or ""))
                    say(f"  trainer reported an error: {ev.get('message')}")

            if stopped is None and should_stop is not None and should_stop():
                stopped = "asked to stop"
            if stopped is None and stop_file.exists():
                # Written by whatever is watching. The supervisor polls anyway,
                # so this costs one stat per poll and lets a browser stop a run
                # it never started.
                stopped = "asked to stop"

            elapsed_h = (time.perf_counter() - t_run) / 3600.0
            cost = elapsed_h * rate * devices if rate is not None else None
            result.cost_usd = round(cost, 4) if cost is not None else None
            if max_hours is not None and elapsed_h > max_hours:
                stopped = f"hour limit reached: {elapsed_h:.2f} h of {max_hours} h"
            elif max_cost is not None and cost is not None and cost > max_cost:
                stopped = f"cost limit reached: ${cost:,.2f} of ${max_cost:,.2f}"

            # A hang is indistinguishable from slowness except by the job's own
            # pace, so the threshold is learned rather than declared (D-010).
            quiet_for = time.perf_counter() - last_event_at
            if not step_times:
                if quiet_for > cfg.run.startup_grace_s:
                    human = (f"{quiet_for:.0f}s" if quiet_for < 120 else f"{quiet_for / 60:.0f} min")
                    stalled = (f"no first step after {human}; the process is alive "
                               "but has not started training")
            else:
                typical = sorted(step_times)[len(step_times) // 2]
                limit = max(cfg.run.stall_factor * typical, float(cfg.run.stall_floor_s))
                if quiet_for > limit:
                    stalled = (f"no telemetry for {quiet_for:.0f}s at step {result.steps_done}, "
                               f"against a typical step of {typical:.2f}s")

            if stalled:
                typical = (sorted(step_times)[len(step_times) // 2] if step_times else None)
                record("stalled", "Treated as hung and killed", EVENT_WARN,
                       quiet_for_s=round(quiet_for, 1),
                       typical_step_s=(round(typical, 3) if typical is not None else None),
                       threshold_s=(round(max(cfg.run.stall_factor * typical,
                                              float(cfg.run.stall_floor_s)), 1)
                                    if typical is not None else cfg.run.startup_grace_s),
                       stall_factor=cfg.run.stall_factor, detail=stalled)
                say(f"[run] {stalled}")
                say("[run] treating it as hung and killing it")
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break

            if stopped:
                record("stopped", f"Stopped: {stopped}", EVENT_WARN,
                       elapsed_h=round(elapsed_h, 4), cost_usd=result.cost_usd,
                       max_hours=max_hours, max_cost_usd=max_cost, detail=stopped)
                say(f"[run] stopping: {stopped}")
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            if proc.poll() is not None:
                break

            if result.steps_done > start_steps:
                done = result.steps_done
                rate_s = (time.perf_counter() - t0) / max(1, done - start_steps)
                eta = (cfg.train.max_steps - done) * rate_s if cfg.train.max_steps else None
                loss_s = f"{result.losses[-1][1]:.4f}" if result.losses else "?"
                target = f"/{cfg.train.max_steps}" if cfg.train.max_steps else ""
                cost_s = f"  ${result.cost_usd:,.2f}" if result.cost_usd is not None else ""
                say(f"\r  step {done}{target}  loss {loss_s}  eta {_fmt_eta(eta)}{cost_s}   ")

            if dashboard and time.perf_counter() - last_dash > cfg.run.dashboard_every_s:
                write_dashboard(dash_path, cfg, result, live=True)
                last_dash = time.perf_counter()

            time.sleep(POLL_S)

        events, offset = _tail_events(tele, offset)
        for ev in events:
            if ev.get("event") == EVENT_STEP and isinstance(ev.get("step"), int):
                result.steps_done = max(result.steps_done, ev["step"])
                loss = parse_loss(ev.get("loss"))
                if loss is not None and loss == loss:
                    result.losses.append((ev["step"], loss))
        if log_fh:
            log_fh.close()

        exit_code = proc.returncode
        tail = ""
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-STDERR_TAIL_CHARS:]
        result.attempts.append(
            Attempt(attempt_index, attempt_started_at, exit_code, result.steps_done, time.perf_counter() - t0, tail)
        )
        record("attempt-ended",
               f"Attempt {attempt_index} ended with exit code {exit_code} at step {result.steps_done}",
               EVENT_NOTE if exit_code == 0 and not stalled else EVENT_WARN,
               attempt=attempt_index, exit_code=exit_code,
               started_at_step=start_steps, reached_step=result.steps_done,
               wall_s=round(time.perf_counter() - t0, 2))

        if stalled and result.hung_reason is None:
            result.hung_reason = stalled
        if stopped:
            result.stopped_reason = stopped
            break
        if exit_code == 0 and not stalled:
            break

        made_progress = result.steps_done > start_steps
        if made_progress:
            # Healthy running earns the restart budget back. Otherwise three real
            # hardware glitches spread over twelve hours cost the same as three
            # instant crashes, which is the wrong shape.
            restarts_used = 0
        else:
            restarts_used += 1

        # A process that never produced one step is not a glitch. It is a trainer
        # that does not run: a typo, a missing file, a bad import. Retrying it
        # produces the same failure at machine speed.
        if not made_progress and zero_progress_streak >= 1:
            record("not-the-machine",
                   "Stopped retrying: two attempts in a row produced no steps at all",
                   EVENT_FAIL, attempts_without_a_step=zero_progress_streak + 1,
                   exit_code=exit_code)
            say("[run] two attempts in a row produced no steps at all. This is the job, "
                "not the machine. Stopping.")
            break
        zero_progress_streak = 0 if made_progress else zero_progress_streak + 1

        found = latest_checkpoint_dir(ckpt_dir)
        if restarts_used >= cfg.run.max_restarts or not found:
            if not found:
                record("no-checkpoint-to-resume",
                       "Stopped: nothing on disk to resume from", EVENT_FAIL,
                       checkpoint_dir=str(ckpt_dir))
            else:
                record("restarts-exhausted",
                       f"Stopped: {restarts_used} restart(s) without progress, "
                       f"the limit is {cfg.run.max_restarts}",
                       EVENT_FAIL, restarts_since_progress=restarts_used,
                       max_restarts=cfg.run.max_restarts,
                       attempts=len(result.attempts))
            break
        wait = min(cfg.run.backoff_s * (2 ** max(0, restarts_used - 1)), cfg.run.backoff_cap_s)
        resume = found[1]
        result.steps_done = found[0]
        why = "hung" if stalled else f"exited {exit_code}"
        record("restarting",
               f"Restarting from step {found[0]} after attempt {attempt_index} {why}",
               EVENT_WARN, step=found[0], attempt=attempt_index, why=why,
               backoff_s=round(wait, 1),
               restarts_since_progress=restarts_used,
               max_restarts=cfg.run.max_restarts, checkpoint=found[1].name)
        say(f"[run] attempt {attempt_index} {why}; waiting {wait:.0f}s, then resuming from {found[1].name}")
        time.sleep(wait)

    stop_file.unlink(missing_ok=True)
    result.wall_s = time.perf_counter() - t_run
    record("finished",
           f"Run ended at step {result.steps_done}"
           + (f" of {result.target_steps}" if result.target_steps else ""),
           EVENT_WARN if (result.stopped_reason or result.hung_reason) else EVENT_NOTE,
           reached_step=result.steps_done, target_steps=result.target_steps,
           wall_s=round(result.wall_s, 2), cost_usd=result.cost_usd,
           attempts=len(result.attempts),
           stopped_reason=result.stopped_reason, hung_reason=result.hung_reason)
    result.findings.extend(_judge(cfg, result, ckpt_dir))
    _finish(cfg, result, stamp, work_root, tele, dash_path, dashboard)
    return result


def _judge(cfg: JobConfig, result: RunResult, ckpt_dir: Optional[Path] = None) -> list[Finding]:
    """The run's own checks. Same rule as everywhere else in this tool: a thing
    that could not be evaluated says so rather than passing quietly."""
    out: list[Finding] = []
    last = result.attempts[-1] if result.attempts else None

    if last is None:
        out.append(Finding("run-completed", FAIL, "no attempt was launched", PHASE_RUN))
        return out

    target = cfg.train.max_steps
    if result.stopped_reason == "asked to stop":
        out.append(Finding("run-completed", WARN,
                           f"stopped by request at step {result.steps_done}"
                           + (f" of {target}" if target else "")
                           + "; the last checkpoint stands", PHASE_RUN,
                           {"steps": result.steps_done, "target": target}))
    elif result.stopped_reason:
        out.append(Finding("run-completed", WARN, f"stopped early: {result.stopped_reason}", PHASE_RUN,
                           {"steps": result.steps_done, "target": target}))
    elif result.hung_reason and (target is None or result.steps_done < target):
        out.append(Finding("run-completed", FAIL, f"hung and was killed: {result.hung_reason}", PHASE_RUN,
                           {"steps": result.steps_done, "target": target}))
    elif last.exit_code == 0 and (target is None or result.steps_done >= target):
        out.append(Finding("run-completed", PASS,
                           f"reached step {result.steps_done}" + (f" of {target}" if target else ""), PHASE_RUN))
    else:
        out.append(Finding("run-completed", FAIL,
                           f"ended at step {result.steps_done}" + (f" of {target}" if target else "") +
                           f" with exit code {last.exit_code}", PHASE_RUN,
                           {"stderr_tail": last.stderr_tail[-1200:]}))

    restarts = len(result.attempts) - 1
    if restarts == 0:
        out.append(Finding("run-restarts", PASS, "ran without a restart", PHASE_RUN))
    elif restarts <= cfg.run.max_restarts:
        out.append(Finding("run-restarts", WARN, f"{restarts} restart(s) from a checkpoint; the run continued", PHASE_RUN,
                           {"attempts": [a.to_dict() for a in result.attempts]}))
    else:
        out.append(Finding("run-restarts", FAIL, f"{restarts} restart(s), past the limit of {cfg.run.max_restarts}", PHASE_RUN))

    curve = result.curve()
    if not curve:
        out.append(Finding("run-loss-finite", UNAVAILABLE, "the trainer reported no loss", PHASE_RUN))
        out.append(Finding("run-loss-trend", UNAVAILABLE, "the trainer reported no loss", PHASE_RUN))
    else:
        first, last_loss = curve[0][1], curve[-1][1]
        bad = [s for s, v in curve if v != v or v in (float("inf"), float("-inf"))]
        if bad:
            out.append(Finding("run-loss-finite", FAIL, f"non-finite loss first at step {bad[0]}", PHASE_RUN))
        else:
            out.append(Finding("run-loss-finite", PASS, f"all {len(curve)} losses finite "
                                                        f"(first {first:.4f}, last {last_loss:.4f})", PHASE_RUN))
        if last_loss < first:
            out.append(Finding("run-loss-trend", PASS, f"loss fell {first:.4f} -> {last_loss:.4f}", PHASE_RUN))
        else:
            out.append(Finding("run-loss-trend", WARN, f"loss did not fall: {first:.4f} -> {last_loss:.4f}. "
                                                       "Falling loss is not success, and neither is this number by itself.",
                               PHASE_RUN))

    if cfg.train.checkpoint_every:
        # the directory the run actually used, not one re-derived from a path (D-014)
        found = latest_checkpoint_dir(ckpt_dir) if ckpt_dir else None
        if found:
            out.append(Finding("run-checkpoint-final", PASS, f"last checkpoint on disk is step {found[0]}", PHASE_RUN))
        else:
            out.append(Finding("run-checkpoint-final", FAIL, "checkpointing was configured but nothing is on disk", PHASE_RUN))
    else:
        out.append(Finding("run-checkpoint-final", WARN, "no checkpoint cadence configured; a crash loses the run", PHASE_RUN))

    if result.cost_usd is None:
        out.append(Finding("run-cost", UNAVAILABLE, "NOT ESTIMATED: no economics.gpu_hourly_usd given", PHASE_RUN,
                           {"wall_hours": round(result.wall_s / 3600, 3)}))
    else:
        limit = cfg.requirements.max_cost_usd
        detail = f"${result.cost_usd:,.2f} over {result.wall_s / 3600:.2f} h"
        if limit is not None and result.cost_usd > limit:
            out.append(Finding("run-cost", FAIL, detail + f", past the ${limit:,.2f} limit", PHASE_RUN))
        else:
            out.append(Finding("run-cost", PASS, detail + (f" of ${limit:,.2f}" if limit else ""), PHASE_RUN))
    return out


def _finish(cfg: JobConfig, result: RunResult, stamp: str, work_root: Path, tele: Path, dash: Path, dashboard: bool) -> None:
    all_findings = result.gate_findings + result.findings
    economics = {
        "wall_hours": round(result.wall_s / 3600, 4),
        "gpu_hourly_usd": cfg.economics.gpu_hourly_usd,
        "num_devices": cfg.train.num_devices,
        "actual_cost_usd": result.cost_usd,
        "max_hours": cfg.requirements.max_hours,
        "max_cost_usd": cfg.requirements.max_cost_usd,
    }
    receipt = build_receipt(cfg, all_findings, result.summary(), economics,
                            training_script(cfg), kind="run",
                            dataset_snapshot=dataset_snapshot(cfg, all_findings))
    result.receipt = receipt
    try:
        result.receipt_path = write_receipt(receipt, stamp, work_root)
    except OSError:
        result.receipt_path = None
    if dashboard:
        try:
            write_dashboard(dash, cfg, result, live=False)
            result.dashboard_path = str(dash)
        except OSError:
            result.dashboard_path = None
