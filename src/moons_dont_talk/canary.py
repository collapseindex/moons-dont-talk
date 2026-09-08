"""Canary runner: launch the trainer twice and read its paperwork.

Phase A runs `canary.steps` steps with a checkpoint every
`canary.checkpoint_every`. Phase B is a fresh process told to resume from
the last checkpoint and run `canary.resume_steps` more. Both write
telemetry; the checks read it.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .checks.checkpoint import check_checkpoint_restore, check_checkpoint_written, latest_checkpoint
from .checks.runtime import CanaryRun, run_runtime_checks
from .config import JobConfig
from .findings import Finding
from .protocol import (
    ENV_CHECKPOINT_DIR,
    ENV_CHECKPOINT_EVERY,
    ENV_MAX_STEPS,
    ENV_RESUME_FROM,
    ENV_TELEMETRY,
    read_events,
)

STDERR_TAIL_CHARS = 2000
PYTHON_PLACEHOLDER = "{python}"


def build_command(cfg: JobConfig) -> list[str]:
    """How to start this job.

    A trainer runs through the entry module; a bare command runs as given. Both
    `mdt run` and the canary come through here, because the canary exists to
    prove the thing `mdt run` will actually launch, and a canary that launches
    something else has proven nothing. Reading `train.command` directly is what
    made the full gate unable to check a Trainer job at all (D-017).
    """
    if cfg.train.trainer:
        return [sys.executable, "-m", "moons_dont_talk.adapters.trainer_entry"]
    cmd = cfg.train.command
    if isinstance(cmd, list):
        parts = [str(c) for c in cmd]
    else:
        text = str(cmd)
        if os.name == "nt":
            parts = [p.strip('"') for p in shlex.split(text, posix=False)]
        else:
            parts = shlex.split(text)
    return [sys.executable if p == PYTHON_PLACEHOLDER else p for p in parts]


def trainer_env(cfg: JobConfig) -> dict[str, str]:
    """The identity of the trainer, for the entry module to pick up.

    Only what stays the same across every launch of this job. Anything that
    differs per launch (the telemetry file, the step target, which checkpoint
    to resume from) is the caller's to add.
    """
    from .adapters.trainer_entry import (
        ENV_EVAL_EVERY,
        ENV_GRAD_ACCUM,
        ENV_GROUP,
        ENV_OUT_DIR,
        ENV_PARAMS,
        ENV_SEED,
        ENV_TRAINER,
        ENV_TRAINER_PATH,
    )

    env = {
        ENV_OUT_DIR: str(cfg.output_dir),
        ENV_EVAL_EVERY: str(cfg.train.eval_every or 0),
        "MDT_KEEP_LAST": str(cfg.run.keep_last),
    }
    if cfg.train.trainer:
        env[ENV_TRAINER] = cfg.train.trainer
        env[ENV_TRAINER_PATH] = str(cfg.base_dir)
        env[ENV_PARAMS] = json.dumps(cfg.params, default=str)
        # Different numbers with different units. Before D-011 they were fused
        # with an `or`, so a job that set only grad_accum was told its batch
        # size was the accumulation factor.
        env[ENV_GROUP] = str(cfg.train.per_device_batch_size or 1)
        env[ENV_GRAD_ACCUM] = str(max(1, cfg.train.grad_accum or 1))
        env[ENV_SEED] = str(cfg.run.seed)
    return env


def training_script(cfg: JobConfig) -> Optional[Path]:
    """Best-effort: the first .py argument in the command, for code fingerprints."""
    for part in build_command(cfg):
        if part.endswith(".py"):
            p = Path(part)
            return p if p.is_absolute() else cfg.base_dir / p
    return None


@dataclass
class CanaryResult:
    phase_a: Optional[CanaryRun] = None
    phase_b: Optional[CanaryRun] = None
    checkpoint_step: Optional[int] = None
    checkpoint_path: Optional[str] = None
    findings: list[Finding] = field(default_factory=list)
    telemetry_paths: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "phase_a": self.phase_a.summary() if self.phase_a else None,
            "phase_b": self.phase_b.summary() if self.phase_b else None,
            "checkpoint_step": self.checkpoint_step,
            "checkpoint_path": self.checkpoint_path,
            "telemetry": self.telemetry_paths,
        }


def launch(cfg: JobConfig, label: str, telemetry: Path, overrides: dict[str, str]) -> CanaryRun:
    env = dict(os.environ)
    env[ENV_TELEMETRY] = str(telemetry)
    env.update(trainer_env(cfg))
    env.update(overrides)
    if telemetry.exists():
        telemetry.unlink()
    telemetry.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(cfg)
    t0 = time.perf_counter()
    timed_out = False
    exit_code: Optional[int] = None
    stderr_tail = ""
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cfg.base_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=cfg.canary.timeout_s,
            check=False,
        )
        exit_code = res.returncode
        stderr_tail = (res.stderr or "")[-STDERR_TAIL_CHARS:]
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw = exc.stderr
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        stderr_tail = (raw or "")[-STDERR_TAIL_CHARS:]
    except OSError as exc:
        exit_code = -1
        stderr_tail = f"could not launch {cmd[0]!r}: {exc}"
    wall = time.perf_counter() - t0
    return CanaryRun.from_events(label, read_events(telemetry), exit_code, timed_out, wall, stderr_tail)


def run_canary(cfg: JobConfig, stamp: str, work_root: Path) -> CanaryResult:
    can = cfg.canary
    work = work_root / "canary"
    ckpt_dir = work / "ckpt"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    result = CanaryResult()

    tele_a = work / f"{stamp}_canary_a.jsonl"
    result.telemetry_paths.append(str(tele_a))
    a = launch(
        cfg,
        "phase_a",
        tele_a,
        {
            ENV_MAX_STEPS: str(can.steps),
            ENV_CHECKPOINT_DIR: str(ckpt_dir),
            ENV_CHECKPOINT_EVERY: str(can.checkpoint_every),
            ENV_RESUME_FROM: "",
        },
    )
    result.phase_a = a
    result.findings.extend(run_runtime_checks(cfg, a, can.steps))

    written = check_checkpoint_written(a)
    result.findings.append(written)
    latest = latest_checkpoint(a)
    if written.status != "PASS" or latest is None:
        result.findings.append(Finding("checkpoint-restore", "FAIL", "not evaluated: no checkpoint to restore", "checkpoint"))
        result.findings.append(Finding("checkpoint-resume", "FAIL", "not evaluated: no checkpoint to restore", "checkpoint"))
        return result

    step, path = latest
    result.checkpoint_step, result.checkpoint_path = step, str(path)
    target_b = step + can.resume_steps
    tele_b = work / f"{stamp}_canary_b.jsonl"
    result.telemetry_paths.append(str(tele_b))
    b = launch(
        cfg,
        "phase_b",
        tele_b,
        {
            ENV_MAX_STEPS: str(target_b),
            ENV_CHECKPOINT_DIR: str(ckpt_dir),
            ENV_CHECKPOINT_EVERY: "0",
            ENV_RESUME_FROM: str(path),
        },
    )
    result.phase_b = b
    result.findings.extend(check_checkpoint_restore(step, b, target_b))
    return result
