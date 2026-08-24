"""The planted-defect corpus.

Every case is a clean job with exactly one thing wrong, and a statement
of which check must catch it. The clean control has nothing wrong and
must pass with zero FAIL and zero WARN: that is the false-block measure.
Everything here runs on CPU in seconds through the toy trainer.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import yaml

VOCAB = [
    "pallet", "dock", "carrier", "invoice", "lane", "shard", "queue", "lease",
    "ledger", "gate", "canary", "receipt", "moon", "silent", "manifest", "hold",
    "cage", "seal", "spec", "batch", "route", "audit", "buffer", "drift",
]
POSITIVE = {"receipt", "gate", "seal", "audit"}

N_TRAIN = 240
N_VAL = 60
WORDS_PER_ROW = (5, 12)
SEED = 20260824

CANARY_STEPS = 20
CANARY_CKPT_EVERY = 10
CANARY_RESUME_STEPS = 5
TRAIN_MAX_STEPS = 200
TRAIN_CKPT_EVERY = 50
TRAIN_LR = 0.5
TRAIN_BATCH = 16
MAX_SEQ_LEN = 64


def make_rows(n: int, seed: int, positive_share: float = 0.5) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        want_positive = rng.random() < positive_share
        k = rng.randint(*WORDS_PER_ROW)
        pool = [w for w in VOCAB if (w in POSITIVE) == want_positive] if want_positive else [w for w in VOCAB if w not in POSITIVE]
        words = [rng.choice(pool) for _ in range(k)]
        if want_positive:
            words[rng.randrange(k)] = rng.choice(sorted(POSITIVE))
            filler = [w for w in VOCAB if w not in POSITIVE]
            words = [w if rng.random() < 0.4 else rng.choice(filler) for w in words]
            words[rng.randrange(k)] = rng.choice(sorted(POSITIVE))
        text = " ".join(words) + f" #{i}"
        label = 1 if any(w in POSITIVE for w in words) else 0
        rows.append({"text": text, "label": label})
    return rows


def write_jsonl(path: Path, rows: list, raw_lines: Optional[list[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        for line in raw_lines or []:
            fh.write(line + "\n")


def base_config(root: Path, fault: str = "none") -> dict:
    cmd = (
        "{python} -m moons_dont_talk.adapters.toy_trainer "
        f"--train {root / 'data' / 'train.jsonl'} --lr {TRAIN_LR} --batch-size {TRAIN_BATCH}"
    )
    if fault != "none":
        cmd += f" --fault {fault}"
    return {
        "version": 1,
        "train": {
            "command": cmd,
            "max_steps": TRAIN_MAX_STEPS,
            "per_device_batch_size": TRAIN_BATCH,
            "grad_accum": 1,
            "num_devices": 1,
            "checkpoint_every": TRAIN_CKPT_EVERY,
            "eval_every": TRAIN_CKPT_EVERY,
            "learning_rate": TRAIN_LR,
            "max_seq_len": MAX_SEQ_LEN,
            "output_dir": "runs/case",
        },
        "data": {"train": "data/train.jsonl", "val": "data/val.jsonl", "text_field": "text", "label_field": "label"},
        "canary": {
            "steps": CANARY_STEPS,
            "checkpoint_every": CANARY_CKPT_EVERY,
            "resume_steps": CANARY_RESUME_STEPS,
            "timeout_s": 120,
        },
        "requirements": {"min_free_disk_gb": 0.1},
    }


@dataclass
class Case:
    name: str
    expect_check: Optional[str]
    expect_status: Optional[str]
    plant: Callable[[Path, dict, list, list], None]
    needs_canary: bool = True


def _noop(root, cfg, train, val):
    pass


def _overlap(root, cfg, train, val):
    train.extend(val[:12])


def _duplicates(root, cfg, train, val):
    train.extend(train[:30])


def _malformed(root, cfg, train, val):
    cfg["_raw_lines"] = ["", "", "", "{not json", "[1,2,3]", '{"label": 1}', '{"text": "   ", "label": 0}', ""]


def _missing_labels(root, cfg, train, val):
    for r in train[:20]:
        del r["label"]


def _imbalanced(root, cfg, train, val):
    train[:] = make_rows(N_TRAIN, SEED + 7, positive_share=0.02)
    val[:] = make_rows(N_VAL, SEED + 8, positive_share=0.02)


def _overlength(root, cfg, train, val):
    cfg["train"]["max_seq_len"] = 4


def _no_checkpoint_cadence(root, cfg, train, val):
    cfg["train"]["checkpoint_every"] = TRAIN_MAX_STEPS * 5


def _bad_lr(root, cfg, train, val):
    cfg["train"]["learning_rate"] = -1.0


def _unwritable_output(root, cfg, train, val):
    blocker = root / "runs" / "case"
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("i am a file where a directory should be", encoding="utf-8")


def _unpinned_required(root, cfg, train, val):
    cfg["model"] = {"name": "some-org/some-model", "revision": "main", "tokenizer_revision": "main"}
    cfg["requirements"]["require_pinned_revision"] = True


def _missing_train(root, cfg, train, val):
    cfg["data"]["train"] = "data/does_not_exist.jsonl"


def _fault(name: str):
    def plant(root, cfg, train, val):
        cfg["train"]["command"] += f" --fault {name}"

    return plant


def _cost_over_budget(root, cfg, train, val):
    cfg["train"]["max_steps"] = 50_000_000
    cfg["economics"] = {"gpu_hourly_usd": 1000.0}
    cfg["requirements"]["max_cost_usd"] = 1.0


def _runtime_over_budget(root, cfg, train, val):
    cfg["train"]["max_steps"] = 50_000_000
    cfg["requirements"]["max_hours"] = 0.0001


def _cost_declared_no_rate(root, cfg, train, val):
    cfg["requirements"]["max_cost_usd"] = 100.0


CASES: list[Case] = [
    Case("clean_control", None, None, _noop),
    Case("train_val_overlap", "data-train-val-overlap", "FAIL", _overlap, needs_canary=False),
    Case("exact_duplicates", "data-duplicates", "FAIL", _duplicates, needs_canary=False),
    Case("malformed_rows", "data-malformed-rows", "FAIL", _malformed, needs_canary=False),
    Case("missing_labels", "data-malformed-rows", "FAIL", _missing_labels, needs_canary=False),
    Case("class_imbalance", "data-label-balance", "WARN", _imbalanced, needs_canary=False),
    Case("overlength_rows", "data-seq-length", "FAIL", _overlength, needs_canary=False),
    Case("checkpoint_cadence", "config-checkpoint-cadence", "FAIL", _no_checkpoint_cadence, needs_canary=False),
    Case("negative_lr", "config-learning-rate", "FAIL", _bad_lr, needs_canary=False),
    Case("unwritable_output_dir", "env-output-dir-writable", "FAIL", _unwritable_output, needs_canary=False),
    Case("unpinned_revision_required", "env-model-revision-pinned", "FAIL", _unpinned_required, needs_canary=False),
    Case("missing_train_file", "data-train-present", "FAIL", _missing_train, needs_canary=False),
    Case("nan_loss", "canary-finite-loss", "FAIL", _fault("nan_loss")),
    Case("loss_collapse_to_zero", "canary-loss-collapse", "WARN", _fault("zero_loss")),
    Case("loss_divergence_finite", "canary-loss-divergence", "FAIL", _fault("diverge")),
    Case("no_progress", "canary-progress", "FAIL", _fault("no_progress")),
    Case("trainer_crash", "canary-exit", "FAIL", _fault("crash")),
    Case("silent_trainer", "canary-telemetry", "FAIL", _fault("silent")),
    Case("corrupt_checkpoint", "checkpoint-restore", "FAIL", _fault("bad_checkpoint")),
    Case("starved_loader", "canary-loader-wait", "WARN", _fault("slow_loader")),
    Case("cost_over_budget", "econ-cost", "FAIL", _cost_over_budget),
    Case("runtime_over_budget", "econ-runtime", "FAIL", _runtime_over_budget),
    Case("cost_limit_without_rate", "econ-cost", "FAIL", _cost_declared_no_rate),
]


def build_case(root: Path, case: Case) -> Path:
    """Materialize a case under `root`; return the config path."""
    train = make_rows(N_TRAIN, SEED)
    val = make_rows(N_VAL, SEED + 1)
    cfg = base_config(root)
    case.plant(root, cfg, train, val)
    raw_lines = cfg.pop("_raw_lines", None)
    write_jsonl(root / "data" / "train.jsonl", train, raw_lines)
    write_jsonl(root / "data" / "val.jsonl", val)
    cfg_path = root / "mdt.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path
