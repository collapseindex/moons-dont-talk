"""Checkpoint gate: a checkpoint you have not restored from is a rumor.

Phase A wrote one. Phase B is a fresh process told to resume from it and
run a few more steps. The proof is in the telemetry: the resumed process
must say where it came from, and its first step must be the next step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..findings import FAIL, PASS, PHASE_CHECKPOINT, Finding
from .runtime import CanaryRun


def latest_checkpoint(run: CanaryRun) -> Optional[tuple[int, Path]]:
    best: Optional[tuple[int, Path]] = None
    for ev in run.checkpoints:
        try:
            step = int(ev.get("step"))
            path = Path(str(ev.get("path")))
        except (TypeError, ValueError):
            continue
        if best is None or step > best[0]:
            best = (step, path)
    return best


def check_checkpoint_written(run: CanaryRun) -> Finding:
    latest = latest_checkpoint(run)
    if latest is None:
        return Finding("checkpoint-write", FAIL, "no checkpoint event during the canary", PHASE_CHECKPOINT, run.summary())
    step, path = latest
    if not path.exists():
        return Finding("checkpoint-write", FAIL, f"checkpoint reported at step {step} but {path} does not exist", PHASE_CHECKPOINT)
    size = path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    if size == 0:
        return Finding("checkpoint-write", FAIL, f"checkpoint at step {step} is empty: {path}", PHASE_CHECKPOINT)
    return Finding("checkpoint-write", PASS, f"checkpoint at step {step} ({size:,} bytes): {path}", PHASE_CHECKPOINT, {"step": step, "path": str(path), "bytes": size})


def check_checkpoint_restore(ckpt_step: int, resume: CanaryRun, target_steps: int) -> list[Finding]:
    out: list[Finding] = []
    if resume.timed_out or resume.exit_code != 0:
        tail = (" stderr: " + resume.stderr_tail.strip()[-300:]) if resume.stderr_tail.strip() else ""
        out.append(Finding("checkpoint-restore", FAIL, f"resumed trainer failed (exit {resume.exit_code}, timed_out={resume.timed_out}).{tail}", PHASE_CHECKPOINT, resume.summary()))
        out.append(Finding("checkpoint-resume", FAIL, "not evaluated: restore failed", PHASE_CHECKPOINT))
        return out
    claimed = (resume.start or {}).get("resumed_from_step")
    if claimed != ckpt_step:
        out.append(Finding("checkpoint-restore", FAIL, f"trainer did not report restoring from step {ckpt_step} (reported {claimed!r})", PHASE_CHECKPOINT, resume.summary()))
    else:
        out.append(Finding("checkpoint-restore", PASS, f"fresh process restored from the step-{ckpt_step} checkpoint", PHASE_CHECKPOINT, {"resumed_from_step": claimed}))

    first = resume.first_step
    if first != ckpt_step + 1:
        out.append(Finding("checkpoint-resume", FAIL, f"first step after restore was {first!r}, expected {ckpt_step + 1}", PHASE_CHECKPOINT, resume.summary()))
    elif resume.last_step < target_steps:
        out.append(Finding("checkpoint-resume", FAIL, f"resumed run stopped at step {resume.last_step} of {target_steps}", PHASE_CHECKPOINT, resume.summary()))
    else:
        out.append(Finding("checkpoint-resume", PASS, f"resumed at step {first} and reached step {resume.last_step}", PHASE_CHECKPOINT, {"first_step": first, "last_step": resume.last_step}))
    return out
