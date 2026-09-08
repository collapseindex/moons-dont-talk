"""Watch a run this process did not start.

`mdt run` goes in a terminal, in an agent's session. The browser is there to
watch it, which means it has to be able to watch something it never launched.

Everything needed is already on disk. The trainer writes telemetry as it steps,
and the supervisor writes its decisions beside it. This reads both back into a
`RunResult`, which is the shape every renderer already takes, so the live view
of an attached run is drawn by exactly the same code as one the app started.

Nothing here judges anything. It reads files and rebuilds what they say.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from .protocol import EVENT_CHECKPOINT, EVENT_END, EVENT_STEP
from .run import STREAM_KEEP, Attempt, Event, RunResult, parse_loss

#: How long a telemetry file can go untouched before a run counts as gone
#: rather than quiet. A slow step is normal; four minutes of nothing at all,
#: with no end event, means the process is not there any more.
STALE_AFTER_S = 240.0

#: Directories that never hold a run, skipped so a workspace with a dataset in
#: it does not cost a full walk.
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "data", ".mdt"}

#: Bounded, like the registry scan. A page that walks the whole disk to find a
#: log is a page nobody opens twice.
MAX_DEPTH = 6


def find_latest(root: Path) -> Optional[Path]:
    """The newest run telemetry under `root`, or None."""
    root = Path(root).resolve()
    best: Optional[Path] = None
    best_at = -1.0
    stack = [(root, 0)]
    while stack:
        here, depth = stack.pop()
        if depth > MAX_DEPTH:
            continue
        try:
            entries = list(here.iterdir())
        except OSError:
            continue
        for p in entries:
            if p.is_dir():
                if p.name not in SKIP_DIRS and not p.name.startswith("."):
                    stack.append((p, depth + 1))
            elif p.name.endswith("_run.jsonl"):
                try:
                    at = p.stat().st_mtime
                except OSError:
                    continue
                if at > best_at:
                    best, best_at = p, at
    return best


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every complete line. A half-written last line is left for next time."""
    out: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    out.append(row)
    except OSError:
        return out
    return out


def attach(root: Path) -> Optional[dict[str, Any]]:
    """Rebuild the newest run under `root` from what it wrote.

    Returns `{"result": RunResult, "running": bool, "telemetry": Path}`, or
    None when there is nothing to watch. `running` is a reading of the files
    rather than a fact about a process: an end event means finished, and a
    telemetry file nobody has touched in minutes means gone.
    """
    tele = find_latest(root)
    if tele is None:
        return None

    events_path = tele.with_name(tele.name.replace("_run.jsonl", "_events.jsonl"))
    rows = _read_jsonl(tele)
    events = _read_jsonl(events_path) if events_path.exists() else []

    r = RunResult()
    r.telemetry_path = str(tele)
    ended = False
    error: Optional[str] = None

    for ev in rows:
        kind = ev.get("event")
        step = ev.get("step")
        if kind == EVENT_STEP and isinstance(step, int):
            r.steps_done = max(r.steps_done, step)
            loss = parse_loss(ev.get("loss"))
            if loss is not None and loss == loss:
                r.losses.append((step, loss))
            if isinstance(ev.get("epoch"), int):
                r.epoch = ev["epoch"]
            r.stream.append({
                "step": step, "loss": loss, "epoch": ev.get("epoch"),
                "batch": ev.get("batch_in_epoch"), "step_time_s": ev.get("step_time_s"),
                "mem_peak_mb": ev.get("mem_peak_mb"),
            })
            del r.stream[:-STREAM_KEEP]
        elif kind == "metrics" and isinstance(step, int):
            if r.stream and r.stream[-1]["step"] == step:
                r.stream[-1].setdefault("extra", {}).update(ev.get("metrics") or {})
            for key, val in (ev.get("metrics") or {}).items():
                try:
                    f = float(val)
                except (TypeError, ValueError):
                    continue
                if f == f:
                    r.metrics.setdefault(str(key), []).append((step, f))
        elif kind == EVENT_CHECKPOINT and isinstance(step, int):
            r.checkpoints.append(step)
        elif kind == EVENT_END:
            ended = True
            if ev.get("status") == "error":
                error = str(ev.get("message") or "")

    for row in events:
        r.events.append(Event(
            at_s=float(row.get("at_s") or 0.0),
            kind=str(row.get("kind") or ""),
            summary=str(row.get("summary") or ""),
            step=row.get("step"),
            level=str(row.get("level") or "note"),
            evidence=row.get("evidence") or {},
        ))

    # The supervisor's own record of the run is better than anything guessed
    # from the telemetry, so it wins wherever it exists.
    finished = next((e for e in r.events if e.kind == "finished"), None)
    if finished:
        ended = True
        r.target_steps = finished.evidence.get("target_steps") or r.target_steps
        r.wall_s = float(finished.evidence.get("wall_s") or 0.0)
        r.cost_usd = finished.evidence.get("cost_usd")
        r.stopped_reason = finished.evidence.get("stopped_reason")
        r.hung_reason = finished.evidence.get("hung_reason")
    for e in r.events:
        if e.kind == "attempt-started":
            r.attempts.append(Attempt(
                index=int(e.evidence.get("attempt") or len(r.attempts) + 1),
                resumed_from_step=e.evidence.get("started_at_step"),
                exit_code=None, steps_done=0, wall_s=0.0, stderr_tail="",
            ))
        elif e.kind == "attempt-ended" and r.attempts:
            r.attempts[-1].exit_code = e.evidence.get("exit_code")
            r.attempts[-1].steps_done = e.evidence.get("reached_step") or 0
            r.attempts[-1].wall_s = float(e.evidence.get("wall_s") or 0.0)
        elif e.kind == "trainer-error":
            error = error or e.evidence.get("message")

    if not r.target_steps:
        started = next((e for e in r.events if e.kind == "nothing-to-do"), None)
        if started:
            r.target_steps = started.evidence.get("max_steps")

    try:
        quiet_for = time.time() - tele.stat().st_mtime
    except OSError:
        quiet_for = STALE_AFTER_S + 1
    running = (not ended) and quiet_for < STALE_AFTER_S

    if not r.wall_s:
        # No supervisor record: either the run is still going, or it predates
        # the events sidecar. The telemetry stamps every line, so first to last
        # is a real elapsed time rather than the sum of the step times, which
        # leaves out everything between the steps.
        stamps = [row["ts"] for row in rows if isinstance(row.get("ts"), (int, float))]
        if len(stamps) >= 2:
            r.wall_s = max(0.0, max(stamps) - min(stamps))

    return {"result": r, "running": running, "error": error,
            "telemetry": tele, "quiet_for_s": quiet_for}


def request_stop(root: Path) -> bool:
    """Ask the newest run to stop, by leaving a note where it will look.

    The browser cannot signal a process it did not start. The supervisor polls
    its own work directory anyway, so this costs it one stat per poll.
    """
    from .run import STOP_FILE

    tele = find_latest(root)
    if tele is None:
        return False
    try:
        (tele.parent / STOP_FILE).write_text("stop", encoding="utf-8")
    except OSError:
        return False
    return True
