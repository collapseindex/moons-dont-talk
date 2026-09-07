"""Job configuration: the one file mdt reads about the job.

Defaults live here and nowhere else. Every threshold a check compares
against comes out of `Requirements`, so changing a number changes it for
the report, the receipt, and the tests at once.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

CONFIG_VERSION = 1
DEFAULT_CONFIG_NAMES = ("mdt.yaml", "mdt.yml", "mdt.json")

# Requirement defaults. WARN thresholds are soft, FAIL thresholds are hard.
DEFAULT_MAX_TRAIN_VAL_OVERLAP_PCT = 0.0
DEFAULT_MAX_DUPLICATE_PCT = 1.0
DEFAULT_MAX_MALFORMED_PCT = 0.5
DEFAULT_MIN_CLASS_SHARE_PCT = 5.0
DEFAULT_MAX_OVERLENGTH_WARN_PCT = 1.0
DEFAULT_MAX_OVERLENGTH_FAIL_PCT = 10.0
DEFAULT_MIN_FREE_DISK_GB = 5.0
DEFAULT_MAX_LEARNING_RATE_WARN = 1.0
DEFAULT_LOADER_WAIT_WARN_SHARE = 0.30
DEFAULT_STEP_TIME_CV_WARN = 0.50
DEFAULT_STEP_TIME_PROFILE_FLOOR_S = 0.05
# Loss rising to this multiple of its opening level inside a canary is divergence.
DEFAULT_MAX_LOSS_BLOWUP_FACTOR = 10.0
DEFAULT_CANARY_STEPS = 20
DEFAULT_CANARY_CHECKPOINT_EVERY = 10
DEFAULT_CANARY_RESUME_STEPS = 5
DEFAULT_CANARY_TIMEOUT_S = 600
DEFAULT_CANARY_WARMUP_STEPS = 2
# A supervised run relaunches from the last checkpoint this many times before
# it gives up, which is the preempted-GPU case rather than a broken trainer.
DEFAULT_MAX_RESTARTS = 3
# A hung run looks exactly like a slow one, so "stalled" is defined against the
# job's own measured step time rather than a fixed number. Floors matter because
# the first steps include compilation and cache warming.
DEFAULT_STALL_FACTOR = 8.0
DEFAULT_STALL_FLOOR_S = 300
DEFAULT_STARTUP_GRACE_S = 900
DEFAULT_BACKOFF_S = 10.0
DEFAULT_BACKOFF_CAP_S = 300.0
DEFAULT_DASHBOARD_EVERY_S = 10.0
DEFAULT_SEED = 0
# Approximate tokens per whitespace word when no tokenizer is available.
DEFAULT_TOKENS_PER_WORD = 1.3

UNPINNED_REVISIONS = {"", "main", "master", "latest", "head"}


@dataclass
class TrainSpec:
    command: Any = None  # str or list[str]
    trainer: Optional[str] = None  # "module:attr" of a Trainer; mdt then owns the loop
    recipe: Optional[str] = None   # deprecated spelling of `trainer`, still accepted
    max_steps: Optional[int] = None
    per_device_batch_size: Optional[int] = None
    grad_accum: int = 1
    num_devices: int = 1
    checkpoint_every: Optional[int] = None
    eval_every: Optional[int] = None
    learning_rate: Optional[float] = None
    max_seq_len: Optional[int] = None
    output_dir: str = "runs/mdt"


@dataclass
class DataSpec:
    train: Optional[str] = None
    val: Optional[str] = None
    text_field: str = "text"
    label_field: Optional[str] = None


@dataclass
class ModelSpec:
    name: Optional[str] = None
    revision: Optional[str] = None
    tokenizer_revision: Optional[str] = None


@dataclass
class CanarySpec:
    steps: int = DEFAULT_CANARY_STEPS
    checkpoint_every: int = DEFAULT_CANARY_CHECKPOINT_EVERY
    resume_steps: int = DEFAULT_CANARY_RESUME_STEPS
    timeout_s: int = DEFAULT_CANARY_TIMEOUT_S
    warmup_steps: int = DEFAULT_CANARY_WARMUP_STEPS


@dataclass
class Requirements:
    max_train_val_overlap_pct: float = DEFAULT_MAX_TRAIN_VAL_OVERLAP_PCT
    max_duplicate_pct: float = DEFAULT_MAX_DUPLICATE_PCT
    max_malformed_pct: float = DEFAULT_MAX_MALFORMED_PCT
    min_class_share_pct: float = DEFAULT_MIN_CLASS_SHARE_PCT
    max_overlength_warn_pct: float = DEFAULT_MAX_OVERLENGTH_WARN_PCT
    max_overlength_fail_pct: float = DEFAULT_MAX_OVERLENGTH_FAIL_PCT
    min_free_disk_gb: float = DEFAULT_MIN_FREE_DISK_GB
    max_learning_rate_warn: float = DEFAULT_MAX_LEARNING_RATE_WARN
    loader_wait_warn_share: float = DEFAULT_LOADER_WAIT_WARN_SHARE
    step_time_cv_warn: float = DEFAULT_STEP_TIME_CV_WARN
    max_hours: Optional[float] = None
    max_cost_usd: Optional[float] = None
    require_gpu: bool = False
    require_pinned_revision: bool = False
    require_loss_decrease: bool = True
    max_loss_blowup_factor: float = DEFAULT_MAX_LOSS_BLOWUP_FACTOR


@dataclass
class RunSpec:
    """Settings for `mdt run`, the supervised full-length run."""

    max_restarts: int = DEFAULT_MAX_RESTARTS
    resume: bool = True
    stall_factor: float = DEFAULT_STALL_FACTOR      # stalled after this many typical steps of silence
    stall_floor_s: int = DEFAULT_STALL_FLOOR_S      # never call it stalled sooner than this
    startup_grace_s: int = DEFAULT_STARTUP_GRACE_S  # alive but no first step yet
    backoff_s: float = DEFAULT_BACKOFF_S            # wait before the first restart, then double
    backoff_cap_s: float = DEFAULT_BACKOFF_CAP_S
    keep_last: int = 0  # 0 keeps every checkpoint
    seed: int = DEFAULT_SEED
    checkpoint_dir: Optional[str] = None  # default: <output_dir>/mdt/run/ckpt
    dashboard_every_s: float = DEFAULT_DASHBOARD_EVERY_S


@dataclass
class EconomicsSpec:
    gpu_hourly_usd: Optional[float] = None


@dataclass
class JobConfig:
    train: TrainSpec = field(default_factory=TrainSpec)
    data: DataSpec = field(default_factory=DataSpec)
    model: ModelSpec = field(default_factory=ModelSpec)
    canary: CanarySpec = field(default_factory=CanarySpec)
    run: RunSpec = field(default_factory=RunSpec)
    requirements: Requirements = field(default_factory=Requirements)
    economics: EconomicsSpec = field(default_factory=EconomicsSpec)
    params: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    path: Optional[Path] = None

    @property
    def base_dir(self) -> Path:
        return self.path.parent if self.path else Path.cwd()

    def resolve(self, rel: Optional[str]) -> Optional[Path]:
        if rel is None:
            return None
        p = Path(rel)
        return p if p.is_absolute() else (self.base_dir / p)

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.train.output_dir) or (self.base_dir / "runs" / "mdt")

    @property
    def mdt_dir(self) -> Path:
        return self.output_dir / "mdt"


class ConfigError(ValueError):
    pass


def _coerce(name: str, key: str, annotation: str, value: Any) -> Any:
    """YAML 1.1 reads `1.0e9` as a string (it wants `1.0e+9`), and users
    quote numbers. Numeric fields are coerced; anything that will not
    coerce is a config error, never a crash inside a check."""
    if value is None or isinstance(value, bool):
        return value
    if "float" in annotation:
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{name}.{key} must be a number, got {value!r}") from None
    if "int" in annotation:
        try:
            as_float = float(value)
        except (TypeError, ValueError):
            raise ConfigError(f"{name}.{key} must be an integer, got {value!r}") from None
        if as_float != int(as_float):
            raise ConfigError(f"{name}.{key} must be an integer, got {value!r}")
        return int(as_float)
    return value


def _build(cls, section: Any, name: str):
    if section is None:
        return cls()
    if not isinstance(section, dict):
        raise ConfigError(f"section {name!r} must be a mapping")
    fields = cls.__dataclass_fields__
    unknown = sorted(set(section) - set(fields))
    if unknown:
        raise ConfigError(f"section {name!r} has unknown keys: {unknown}")
    coerced = {k: _coerce(name, k, str(fields[k].type), v) for k, v in section.items()}
    return cls(**coerced)


def _params(section: Any) -> dict[str, Any]:
    """`params:` is the trainer's own options and is deliberately not validated:
    mdt does not know what your trainer needs. It is fingerprinted with the rest
    of the config, so changing one invalidates the receipt."""
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ConfigError("section 'params' must be a mapping")
    return copy.deepcopy(section)


def load_config(path: str | Path) -> JobConfig:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"config not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ConfigError("PyYAML is required to read YAML configs; use mdt.json instead") from exc
        raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    version = raw.get("version", CONFIG_VERSION)
    if version != CONFIG_VERSION:
        raise ConfigError(f"unsupported config version {version!r} (expected {CONFIG_VERSION})")
    cfg = JobConfig(
        train=_build(TrainSpec, raw.get("train"), "train"),
        data=_build(DataSpec, raw.get("data"), "data"),
        model=_build(ModelSpec, raw.get("model"), "model"),
        canary=_build(CanarySpec, raw.get("canary"), "canary"),
        run=_build(RunSpec, raw.get("run"), "run"),
        requirements=_build(Requirements, raw.get("requirements"), "requirements"),
        economics=_build(EconomicsSpec, raw.get("economics"), "economics"),
        params=_params(raw.get("params")),
        raw=copy.deepcopy(raw),
        path=p.resolve(),
    )
    # `recipe:` was the key through v0.3.0. Accept it, and say so once.
    legacy = (raw.get("train") or {}).get("recipe") if isinstance(raw.get("train"), dict) else None
    if legacy and not cfg.train.trainer:
        cfg.train.trainer = legacy
    if cfg.train.command is None and not cfg.train.trainer:
        raise ConfigError("train needs either a command or a trainer")
    if cfg.train.trainer and ":" not in str(cfg.train.trainer):
        raise ConfigError(f"train.trainer must be 'module:attr', got {cfg.train.trainer!r}")
    return cfg


def find_config(explicit: Optional[str] = None) -> Path:
    if explicit:
        return Path(explicit)
    for name in DEFAULT_CONFIG_NAMES:
        if Path(name).exists():
            return Path(name)
    raise ConfigError(
        f"no config found; looked for {', '.join(DEFAULT_CONFIG_NAMES)}. Run `mdt init`."
    )


INIT_TEMPLATE = """# moons-dont-talk job config (version 1)
# Moons don't talk. Receipts do.
version: 1

train:
  # Two ways to say what to train. Pick one.
  #
  # 1. A trainer: you write setup/batches/train_step/save/load and mdt owns the
  #    CLI, the step loop, checkpoints, resume and logging. No launcher script.
  # trainer: "train_mine:Mine"
  #
  # 2. A command: any trainer that honors the MDT_* environment variables
  #    (see README, Protocol). `{python}` expands to the interpreter running mdt.
  command: "{python} train.py"
  max_steps: 5000
  per_device_batch_size: 8
  grad_accum: 4
  num_devices: 1
  checkpoint_every: 500
  eval_every: 500
  learning_rate: 2.0e-5
  max_seq_len: 2048
  output_dir: runs/exp1

data:
  train: data/train.jsonl
  val: data/val.jsonl
  text_field: text
  label_field: label      # remove if the task has no labels

model:
  name: my-org/base-model
  revision: ""            # pin a commit hash; "main" is not a pin
  tokenizer_revision: ""

canary:
  steps: 20
  checkpoint_every: 10
  resume_steps: 5
  timeout_s: 600

run:                      # `mdt run`, the supervised full-length run
  max_restarts: 3         # relaunch from the last checkpoint after a crash
  resume: true            # pick up an existing checkpoint instead of starting over
  stall_factor: 8         # silence for 8x the typical step time means hung, not slow
  startup_grace_s: 900    # alive but not one step yet: still loading, or wedged
  backoff_s: 10           # wait before restarting, doubling each time
  keep_last: 0            # 0 keeps every checkpoint; 3 keeps the last three
  seed: 0
  dashboard_every_s: 10

params:                   # handed to your trainer as ctx.get("...")
  # lr: 2.0e-4

requirements:
  max_train_val_overlap_pct: 0.0
  max_duplicate_pct: 1.0
  max_malformed_pct: 0.5
  min_free_disk_gb: 5
  require_gpu: false
  require_pinned_revision: false
  # max_hours: 10
  # max_cost_usd: 400

economics:
  # gpu_hourly_usd: 2.50   # leave unset and cost is reported as NOT ESTIMATED
"""
