"""Human approval for a config somebody else wrote.

An agent can now write a whole training job: the trainer, the config, the
budget. That is useful and it moves the risk. The person who pays for the GPU
did not choose the numbers and may never have read them, and a config is a very
quiet place to put a mistake, because every field looks equally reasonable.

So an imported config is inert until a person approves it, and the approval is
bound to the exact bytes they saw:

    mdt import job/mdt.yaml --by "claude, session 4a1" --note "moondream lora, run 4"
    mdt ui                     # stage 2 shows the review screen
    mdt run                    # refuses until approved

Approval is a receipt like everything else here. It records the config hash, so
editing one number after approval voids it and says which field changed. It is
not a signature and it is not security: it is a record of what a person saw and
agreed to, which is the thing that is missing when a machine writes the job.

Two files sit next to the config:

    .mdt_import.json     where this config came from, and that it needs review
    .mdt_approval.json   who approved which hash, when, and what they were told
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .fingerprint import fingerprint_config

IMPORT_FILE = ".mdt_import.json"
APPROVAL_FILE = ".mdt_approval.json"

NEEDS_REVIEW = "NEEDS_REVIEW"
APPROVED = "APPROVED"
STALE = "STALE"
NOT_IMPORTED = "NOT_IMPORTED"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _raw(config_path: Path) -> dict[str, Any]:
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".json":
        return json.loads(text)
    import yaml

    return yaml.safe_load(text) or {}


def record_import(config_path: Path, by: str = "", note: str = "") -> dict[str, Any]:
    """Mark a config as written by someone other than the person who will run it."""
    body = {
        "imported_at": _now(),
        "by": by or os.environ.get("MDT_IMPORTED_BY", "") or "unknown",
        "note": note,
        "config_sha256": fingerprint_config(_raw(config_path)),
        "source": str(config_path),
    }
    (config_path.parent / IMPORT_FILE).write_text(json.dumps(body, indent=2), encoding="utf-8")
    return body


@dataclass
class Status:
    state: str
    detail: str
    imported: Optional[dict[str, Any]] = None
    approval: Optional[dict[str, Any]] = None

    @property
    def blocks_run(self) -> bool:
        return self.state in (NEEDS_REVIEW, STALE)

    def to_dict(self) -> dict[str, Any]:
        return {"state": self.state, "detail": self.detail,
                "imported": self.imported, "approval": self.approval}


def status(config_path: Path) -> Status:
    """Whether this config may run, and why."""
    folder = config_path.parent
    imp_file, app_file = folder / IMPORT_FILE, folder / APPROVAL_FILE
    if not imp_file.exists():
        return Status(NOT_IMPORTED, "you wrote this config; no approval is required")

    try:
        imported = json.loads(imp_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return Status(NEEDS_REVIEW, "the import record is unreadable; review it again")

    try:
        current = fingerprint_config(_raw(config_path))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return Status(NEEDS_REVIEW, f"cannot read the config to check it: {exc}", imported)

    if not app_file.exists():
        return Status(NEEDS_REVIEW,
                      f"imported by {imported.get('by', 'unknown')} and not yet approved",
                      imported)
    try:
        approval = json.loads(app_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return Status(NEEDS_REVIEW, "the approval record is unreadable; approve it again", imported)

    if approval.get("config_sha256") != current:
        return Status(
            STALE,
            "the config changed after it was approved, so the approval no longer describes it. "
            "Review it again.",
            imported, approval,
        )
    return Status(APPROVED,
                  f"approved by {approval.get('by', 'someone')} at {approval.get('approved_at')}",
                  imported, approval)


def approve(config_path: Path, by: str = "", shown: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Record that a person read this exact config and agreed to it.

    `shown` is what the reviewer was actually told, stored verbatim. If the
    summary were computed later from the config it would only ever agree with
    itself, which proves nothing about what was on the screen."""
    body = {
        "approved_at": _now(),
        "by": by or "the person at the keyboard",
        "config_sha256": fingerprint_config(_raw(config_path)),
        "shown": shown or {},
    }
    (config_path.parent / APPROVAL_FILE).write_text(json.dumps(body, indent=2), encoding="utf-8")
    return body


def revoke(config_path: Path) -> bool:
    p = config_path.parent / APPROVAL_FILE
    if p.exists():
        p.unlink()
        return True
    return False


def summarise(cfg: Any) -> dict[str, Any]:
    """What a reviewer needs, in the order they need it: what will run, on what,
    for how long, and what it may cost. Money last because it is the part people
    remember and the part an agent is least able to judge."""
    t, r, e, req = cfg.train, cfg.run, cfg.economics, cfg.requirements
    hours = None
    cost = None
    if req.max_hours is not None:
        hours = req.max_hours
    if req.max_cost_usd is not None:
        cost = req.max_cost_usd

    return {
        "what runs": t.trainer or (t.command if isinstance(t.command, str) else " ".join(map(str, t.command or []))),
        "model": cfg.model.name or "not stated",
        "model revision": cfg.model.revision or "not pinned",
        "training data": str(cfg.resolve(cfg.data.train) or "not stated"),
        "steps": f"{t.max_steps:,}" if t.max_steps else "not stated",
        "batch": f"{t.per_device_batch_size or '?'} x {t.grad_accum or 1} accumulation x {t.num_devices or 1} device(s)",
        "learning rate": t.learning_rate if t.learning_rate is not None else "not stated",
        "checkpoint every": f"{t.checkpoint_every} steps" if t.checkpoint_every else "never, so a crash loses the run",
        "writes to": str(cfg.output_dir),
        "restarts allowed": r.max_restarts,
        "stops after": f"{hours} hours" if hours is not None else "no time limit set",
        "stops at": f"${cost:,.2f}" if cost is not None else "no cost limit set",
        "hourly rate assumed": f"${e.gpu_hourly_usd}/h" if e.gpu_hourly_usd is not None else "none given, so cost is NOT ESTIMATED",
        "your parameters": cfg.params or {},
    }
