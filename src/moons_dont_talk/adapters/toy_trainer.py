"""A pure-Python trainer that speaks the mdt protocol.

Logistic regression on hashed bag-of-words features, plain SGD, no numpy.
It exists so the planted-defect corpus and the test-suite run on any
laptop in seconds, and so a user can see a complete protocol
implementation in one file. `--fault` injects the failures the corpus
needs; a real trainer does those by accident.

Usage:
    python -m moons_dont_talk.adapters.toy_trainer --train data/train.jsonl [--lr 0.1]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Optional

from ..protocol import TelemetryWriter, TrainerDirectives

FEATURE_DIM = 64
DEFAULT_STEPS = 100
DEFAULT_LR = 0.1
DEFAULT_BATCH = 16
FAULTS = ("none", "nan_loss", "zero_loss", "diverge", "no_progress", "bad_checkpoint", "slow_loader", "crash", "silent")
SLOW_LOADER_S = 0.08


def featurize(text: str) -> list[float]:
    vec = [0.0] * FEATURE_DIM
    for word in text.lower().split():
        # zlib.crc32, not hash(): Python salts hash() per process, and the
        # restored process must see the same features as the one that saved.
        vec[zlib.crc32(word.encode("utf-8")) % FEATURE_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def load_rows(path: Path, text_field: str, label_field: str) -> list[tuple[list[float], float]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text, label = obj.get(text_field), obj.get(label_field)
            if not isinstance(text, str) or label is None:
                continue
            rows.append((featurize(text), float(label)))
    return rows


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class Model:
    def __init__(self) -> None:
        self.w = [0.0] * FEATURE_DIM
        self.b = 0.0

    def state(self) -> dict:
        return {"w": self.w, "b": self.b}

    def load(self, state: dict) -> None:
        self.w = [float(x) for x in state["w"]]
        self.b = float(state["b"])

    def step(self, batch: list[tuple[list[float], float]], lr: float) -> float:
        gw = [0.0] * FEATURE_DIM
        gb = 0.0
        loss = 0.0
        for x, y in batch:
            z = sum(wi * xi for wi, xi in zip(self.w, x)) + self.b
            p = sigmoid(z)
            eps = 1e-12
            loss += -(y * math.log(p + eps) + (1 - y) * math.log(1 - p + eps))
            err = p - y
            for i, xi in enumerate(x):
                gw[i] += err * xi
            gb += err
        n = len(batch)
        self.w = [wi - lr * gi / n for wi, gi in zip(self.w, gw)]
        self.b -= lr * gb / n
        return loss / n


def save_checkpoint(path: Path, step: int, model: Model, corrupt: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"step": step, "model": model.state()})
    if corrupt:
        payload = payload[: len(payload) // 2]
    path.write_text(payload, encoding="utf-8")


def load_checkpoint(path: Path, model: Model) -> int:
    obj = json.loads(path.read_text(encoding="utf-8"))
    model.load(obj["model"])
    return int(obj["step"])


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="toy trainer speaking the mdt protocol")
    ap.add_argument("--train", required=True)
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--label-field", default="label")
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--fault", choices=FAULTS, default="none")
    args = ap.parse_args(argv)

    d = TrainerDirectives.from_env()
    tele = TelemetryWriter(None if args.fault == "silent" else d.telemetry_path)
    max_steps = d.max_steps if d.max_steps is not None else args.steps
    ckpt_every = d.checkpoint_every
    ckpt_dir = Path(d.checkpoint_dir) if d.checkpoint_dir else Path("checkpoints")

    rows = load_rows(Path(args.train), args.text_field, args.label_field)
    if not rows:
        tele.end("error", "no usable rows")
        print("toy_trainer: no usable rows", file=sys.stderr)
        return 2

    model = Model()
    step = 0
    resumed_from = None
    if d.resume_from:
        try:
            step = load_checkpoint(Path(d.resume_from), model)
            resumed_from = step
        except (OSError, ValueError, KeyError) as exc:
            tele.end("error", f"failed to restore checkpoint: {exc}")
            print(f"toy_trainer: failed to restore checkpoint: {exc}", file=sys.stderr)
            return 3
    tele.start(step, resumed_from)

    lr = args.lr
    if args.fault == "nan_loss":
        lr = float("inf")
    cursor = (step * args.batch_size) % len(rows)
    while step < max_steps:
        t0 = time.perf_counter()
        loader_wait = 0.0
        if args.fault == "slow_loader":
            time.sleep(SLOW_LOADER_S)
            loader_wait = SLOW_LOADER_S
        batch = [rows[(cursor + i) % len(rows)] for i in range(args.batch_size)]
        cursor = (cursor + args.batch_size) % len(rows)
        step += 1
        if args.fault == "no_progress" and step > 3:
            tele.end("ok", "stalled on purpose")
            return 0
        if args.fault == "crash" and step > 3:
            print("toy_trainer: simulated crash", file=sys.stderr)
            return 1
        try:
            loss = model.step(batch, lr)
        except (OverflowError, ValueError):
            loss = float("nan")
        if not math.isfinite(loss):
            loss = float("nan")
        if args.fault == "diverge" and step > 3:
            # What lr 5e-4 did to pythia-410m: finite loss, 250x in four steps (D-006).
            loss = loss * (4.0 ** (step - 3))
        if args.fault == "zero_loss" and step > 3:
            # What an absurd learning rate did to a real AdamW+clipping run:
            # saturation, loss pinned at zero, no NaN (FINDINGS.md D-001).
            loss = 0.0
        tele.step(step, loss, time.perf_counter() - t0, loader_wait, None)
        if ckpt_every and step % ckpt_every == 0:
            path = ckpt_dir / f"step-{step}.json"
            save_checkpoint(path, step, model, corrupt=(args.fault == "bad_checkpoint"))
            tele.checkpoint(step, str(path))
    tele.end("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
