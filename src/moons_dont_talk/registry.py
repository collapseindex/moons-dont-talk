"""Every model you trained here, read off the receipts.

There is no separate database, because there does not need to be one. A run
already writes a receipt bound to the data, config, code and environment that
produced it, and the checkpoints sit next to it. Reading those back is the
registry, and it has a property a database would not: it cannot drift from what
actually happened, because it *is* what happened.

    from moons_dont_talk.registry import scan
    for m in scan(Path(".")):
        print(m.when, m.trainer, m.last_loss, m.verdict)

What this can and cannot tell you is worth stating, because a page listing
models invites a conclusion it has not earned:

- It knows what ran, on what data, for how long, at what cost, and whether the
  run's own checks passed.
- It knows whatever numbers your trainer chose to report.
- It does not know whether the model is any good. Loss is not comparable across
  objectives, and a metric a trainer reports about itself is a claim, not a
  measurement. The score comes from a held-out evaluation, which is a different
  tool's job.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

RECEIPT_GLOB = "*_receipt_*.json"
MAX_DEPTH = 6


@dataclass
class Model:
    """One trained thing, as its receipt describes it."""

    receipt_id: str
    path: Path
    when: str
    kind: str                      # "run" or "gate"
    verdict: str
    trainer: str = ""
    model_name: str = ""
    model_revision: str = ""
    data: str = ""
    steps: Optional[int] = None
    target_steps: Optional[int] = None
    wall_s: float = 0.0
    cost_usd: Optional[float] = None
    first_loss: Optional[float] = None
    last_loss: Optional[float] = None
    stopped_reason: Optional[str] = None
    restarts: int = 0
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    fingerprints: dict[str, Any] = field(default_factory=dict)
    checkpoint_dir: Optional[Path] = None
    checkpoint_steps: list[int] = field(default_factory=list)
    checkpoint_bytes: int = 0
    engine_version: str = ""

    @property
    def label(self) -> str:
        return self.trainer or self.model_name or self.receipt_id

    @property
    def finished(self) -> bool:
        return bool(self.target_steps) and (self.steps or 0) >= self.target_steps

    @property
    def progress(self) -> float:
        if not self.target_steps:
            return 1.0 if self.steps else 0.0
        return min(1.0, (self.steps or 0) / self.target_steps)

    @property
    def weights_exist(self) -> bool:
        return bool(self.checkpoint_steps)

    @property
    def failures(self) -> int:
        return sum(1 for c in self.checks if c.get("status") == "FAIL")

    @property
    def warnings(self) -> int:
        return sum(1 for c in self.checks if c.get("status") == "WARN")

    def to_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k not in ("path", "checkpoint_dir")}
        d["path"] = str(self.path)
        d["checkpoint_dir"] = str(self.checkpoint_dir) if self.checkpoint_dir else None
        d["weights_exist"] = self.weights_exist
        d["label"] = self.label
        return d


def _checkpoints(cfg: dict[str, Any], receipt_path: Path) -> tuple[Optional[Path], list[int], int]:
    """Where the weights are, if they are still there.

    A receipt records a run; the checkpoints are a separate fact on disk that
    can be deleted independently, so this reports what exists now rather than
    what existed then."""
    from .run import STATE_FILE

    train = cfg.get("train") or {}
    run = cfg.get("run") or {}
    base = receipt_path.parent.parent            # <output_dir>/mdt/x.json -> <output_dir>

    candidates = []
    if run.get("checkpoint_dir"):
        candidates.append(Path(str(run["checkpoint_dir"])))
    candidates.append(receipt_path.parent / "run" / "ckpt")
    if train.get("output_dir"):
        candidates.append(Path(str(train["output_dir"])) / "mdt" / "run" / "ckpt")
    candidates.append(base / "mdt" / "run" / "ckpt")

    for c in candidates:
        if not c.is_absolute():
            c = (receipt_path.parent / c).resolve()
        if not c.exists():
            continue
        steps, total = [], 0
        for p in c.iterdir():
            if not (p.is_dir() and p.name.startswith("step-") and (p / STATE_FILE).exists()):
                continue
            try:
                steps.append(int(p.name[5:]))
            except ValueError:
                continue
            total += sum(f.stat().st_size for f in p.iterdir() if f.is_file())
        if steps:
            return c, sorted(steps), total
    return None, [], 0


def read(receipt_path: Path) -> Optional[Model]:
    """One receipt into one Model, or None if it is not a receipt."""
    try:
        body = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(body, dict) or "receipt_id" not in body:
        return None

    cfg = body.get("config_snapshot") or {}
    train = cfg.get("train") or {}
    model = cfg.get("model") or {}
    data = cfg.get("data") or {}
    summ = body.get("canary") or {}
    fp = body.get("fingerprints") or {}
    ck_dir, ck_steps, ck_bytes = _checkpoints(cfg, receipt_path)

    return Model(
        receipt_id=str(body.get("receipt_id", "")),
        path=receipt_path,
        when=str(body.get("created_at", "")),
        kind=str(body.get("kind", "gate")),
        verdict=str(body.get("verdict", "")),
        trainer=str(train.get("trainer") or train.get("recipe") or ""),
        model_name=str(model.get("name") or ""),
        model_revision=str(model.get("revision") or ""),
        data=str(data.get("train") or ""),
        steps=summ.get("steps_reached"),
        target_steps=summ.get("target_steps"),
        wall_s=float(summ.get("wall_s") or 0.0),
        cost_usd=summ.get("cost_usd"),
        first_loss=summ.get("first_loss"),
        last_loss=summ.get("last_loss"),
        stopped_reason=summ.get("stopped_reason"),
        restarts=max(0, len(summ.get("attempts") or []) - 1),
        metrics=summ.get("metric_summary") or {},
        checks=body.get("checks") or [],
        config=cfg,
        fingerprints=fp,
        checkpoint_dir=ck_dir,
        checkpoint_steps=ck_steps,
        checkpoint_bytes=ck_bytes,
        engine_version=str((body.get("engine") or {}).get("version", "")),
    )


def scan(root: Path, runs_only: bool = True, limit: int = 500) -> list[Model]:
    """Every receipt under `root`, newest first.

    Bounded on depth and count: a working directory can contain a dataset
    directory with a hundred thousand files in it, and a page that walks the
    whole disk to draw a table is a page nobody opens twice."""
    root = Path(root).resolve()
    seen: dict[str, Model] = {}
    stack = [(root, 0)]
    while stack and len(seen) < limit:
        folder, depth = stack.pop()
        try:
            entries = list(folder.iterdir())
        except OSError:
            continue
        for p in entries:
            if p.is_dir():
                if depth < MAX_DEPTH and not p.name.startswith(".") and p.name not in (
                    "node_modules", "__pycache__", "site-packages", ".git", ".venv", "venv"
                ):
                    stack.append((p, depth + 1))
                continue
            if not (p.name.endswith(".json") and "_receipt_" in p.name):
                continue
            m = read(p)
            if m is None or (runs_only and m.kind != "run"):
                continue
            # the same receipt id can be written twice; keep the newest file
            prior = seen.get(m.receipt_id)
            if prior is None or p.stat().st_mtime > prior.path.stat().st_mtime:
                seen[m.receipt_id] = m
    return sorted(seen.values(), key=lambda m: m.when, reverse=True)


def metric_names(models: list[Model]) -> list[str]:
    """Metrics that more than one model reports, so a column is worth drawing."""
    counts: dict[str, int] = {}
    for m in models:
        for k in m.metrics:
            counts[k] = counts.get(k, 0) + 1
    return sorted(counts, key=lambda k: (-counts[k], k))
