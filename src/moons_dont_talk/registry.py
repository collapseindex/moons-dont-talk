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
    # Declared in the config, never inferred: "this run continues that one" is a
    # statement about intent, and guessing it would put a claim in a record that
    # exists to hold measurements.
    parent: Optional[str] = None
    family: Optional[str] = None
    version: Optional[str] = None
    #: What the run was for: "probe", "validation", "smoke", "real". Not to be
    #: confused with `kind` above, which is what the receipt is (run or gate).
    purpose: Optional[str] = None
    note: Optional[str] = None
    dataset_snapshot: dict[str, Any] = field(default_factory=dict)

    @property
    def trained(self) -> bool:
        """Whether this run actually trained anything.

        A re-run that finds the checkpoint already at the target step launches
        no trainer and produces no weights. It is a real run and it belongs on
        the record, but reporting it the same way as the one that did the work
        is the failure this tool exists to prevent."""
        return bool(self.steps) and self.last_loss is not None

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
        parent=(body.get("lineage") or {}).get("parent"),
        family=(body.get("lineage") or {}).get("family"),
        version=(body.get("lineage") or {}).get("version"),
        purpose=(body.get("lineage") or {}).get("purpose"),
        note=(body.get("lineage") or {}).get("note"),
        dataset_snapshot=body.get("dataset_snapshot") or {},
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


# ---------------------------------------------------------------- lineage
UNNAMED_FAMILY = "Unnamed"


def family_of(m: "Model") -> str:
    """The family a run belongs to.

    A declared name wins. Otherwise runs are grouped by what they actually
    trained, which is a description rather than a claim about intent: two runs
    of the same trainer on the same base model are versions of one thing far
    more often than not.
    """
    if m.family:
        return m.family
    if m.model_name:
        return m.model_name
    return m.trainer or UNNAMED_FAMILY


def families(models: list["Model"]) -> dict[str, list["Model"]]:
    """Group runs by family, newest first inside each, families by newest run."""
    out: dict[str, list["Model"]] = {}
    for m in models:
        out.setdefault(family_of(m), []).append(m)
    for group in out.values():
        group.sort(key=lambda m: m.when, reverse=True)
    return dict(sorted(out.items(), key=lambda kv: kv[1][0].when, reverse=True))


def ancestry(models: list["Model"], receipt_id: str) -> list["Model"]:
    """A run and everything it descends from, oldest first.

    Stops at a parent that is not in this workspace and at a cycle, because a
    receipt id is a claim written into a config by hand and neither of those is
    a reason to hang.
    """
    by_id = {m.receipt_id: m for m in models}
    chain: list[Model] = []
    seen: set[str] = set()
    at: Optional[str] = receipt_id
    while at and at in by_id and at not in seen:
        seen.add(at)
        chain.append(by_id[at])
        at = by_id[at].parent
    chain.reverse()
    return chain


def children(models: list["Model"], receipt_id: str) -> list["Model"]:
    return sorted((m for m in models if m.parent == receipt_id), key=lambda m: m.when)


# ---------------------------------------------------------------- the diff
#: Config keys worth naming in a diff, in the order a person reads them. Anything
#: else that moved is still reported, just after these.
DIFF_ORDER = [
    "train.trainer", "model.name", "model.revision",
    "train.max_steps", "train.learning_rate",
    "train.per_device_batch_size", "train.grad_accum", "train.num_devices",
    "train.max_seq_len", "run.seed", "environment.target",
]

#: Config keys the diff does not report. `lineage` names the two runs, which the
#: diff header already does, so listing it again is a row that says nothing.
DIFF_SKIP_PREFIXES = ("lineage.",)


def _flat(d: Any, prefix: str = "") -> dict[str, Any]:
    """A nested config as dotted keys, so two of them can be compared by key."""
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flat(v, key))
            else:
                out[key] = v
    return out


def _effective_batch(cfg: dict[str, Any]) -> Optional[int]:
    t = (cfg or {}).get("train") or {}
    try:
        per = int(t.get("per_device_batch_size"))
        return per * max(1, int(t.get("grad_accum") or 1)) * max(1, int(t.get("num_devices") or 1))
    except (TypeError, ValueError):
        return None


def diff(a: "Model", b: "Model") -> dict[str, Any]:
    """What changed between two runs, measured, with nothing inferred.

    This says the data grew by 2,184 rows, the learning rate halved, and the
    following score dropped 7 points. It does not say the new rows caused the
    drop. That is a hypothesis, and a hypothesis set in the same type as a
    measurement is the fastest way to make a record worth less than no record.
    """
    out: dict[str, Any] = {"from": a.receipt_id, "to": b.receipt_id,
                           "from_label": a.version or a.label, "to_label": b.version or b.label}

    # data
    sa, sb = a.dataset_snapshot or {}, b.dataset_snapshot or {}
    data: dict[str, Any] = {"changed": bool(sa.get("sha256") != sb.get("sha256"))}
    for key in ("id", "path", "rows", "valid_rows", "bytes"):
        if sa.get(key) != sb.get(key):
            data[key] = {"from": sa.get(key), "to": sb.get(key)}
    if isinstance(sa.get("rows"), int) and isinstance(sb.get("rows"), int):
        data["rows_delta"] = sb["rows"] - sa["rows"]
    out["data"] = data

    # config
    fa, fb = _flat(a.config), _flat(b.config)
    moved = {k: {"from": fa.get(k), "to": fb.get(k)}
             for k in sorted(set(fa) | set(fb))
             if fa.get(k) != fb.get(k) and not k.startswith(DIFF_SKIP_PREFIXES)}
    ordered = {k: moved.pop(k) for k in DIFF_ORDER if k in moved}
    ordered.update(moved)
    out["config"] = ordered
    ea, eb = _effective_batch(a.config), _effective_batch(b.config)
    if ea != eb:
        out["effective_batch"] = {"from": ea, "to": eb}

    # code and environment: identity only, because that is all a fingerprint says
    out["code"] = {"changed": (a.fingerprints.get("code") != b.fingerprints.get("code")),
                   "from": (a.fingerprints.get("code") or {}).get("git_head"),
                   "to": (b.fingerprints.get("code") or {}).get("git_head")}
    out["env"] = {"changed": (a.fingerprints.get("env") != b.fingerprints.get("env"))}

    # results
    metrics: dict[str, Any] = {}
    for key in sorted(set(a.metrics) | set(b.metrics)):
        va = (a.metrics.get(key) or {}).get("final")
        vb = (b.metrics.get(key) or {}).get("final")
        row: dict[str, Any] = {"from": va, "to": vb}
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            row["delta"] = vb - va
        metrics[key] = row
    out["metrics"] = metrics
    out["loss"] = {"from": a.last_loss, "to": b.last_loss}
    out["steps"] = {"from": a.steps, "to": b.steps}
    out["cost_usd"] = {"from": a.cost_usd, "to": b.cost_usd}
    out["verdict"] = {"from": a.verdict, "to": b.verdict}
    out["restarts"] = {"from": a.restarts, "to": b.restarts}
    return out
