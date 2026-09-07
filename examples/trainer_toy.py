"""A complete trainer in one file, with no dependencies and no CLI.

Logistic regression on hashed bag-of-words features, the same model the toy
trainer uses. The point is the shape, not the model: this is everything you
have to write to get `mdt run` to train, checkpoint, resume from a crash,
enforce a budget, draw a dashboard and issue a receipt.

    python examples/make_data.py
    mdt run -c examples/mdt_trainer.yaml

Compare it to `adapters/toy_trainer.py`, which does the same job as a
standalone script: that file is 192 lines, most of them argument parsing, a
step loop, checkpoint cadence and resume bookkeeping. This one is the model.
"""

from __future__ import annotations

import json
import math
import random
import zlib
from pathlib import Path

from moons_dont_talk import Ctx, Trainer

FEATURE_DIM = 64


def featurize(text: str) -> list[float]:
    vec = [0.0] * FEATURE_DIM
    for word in text.lower().split():
        # zlib.crc32, not hash(): Python salts hash() per process, so a resumed
        # process must not depend on it or it silently sees different features.
        vec[zlib.crc32(word.encode("utf-8")) % FEATURE_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class ToyTrainer(Trainer):
    def setup(self, ctx: Ctx) -> None:
        self.lr = float(ctx.get("lr", 0.5))
        self.weights = [0.0] * FEATURE_DIM
        self.bias = 0.0
        # mdt runs the trainer with the config's directory as the working
        # directory, so a path from mdt.yaml resolves the way it reads.
        rows_path = Path(ctx.get("train_file", "data/train.jsonl"))
        self.rows = []
        with rows_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                self.rows.append((featurize(row["text"]), float(row["label"])))
        ctx.log(f"{len(self.rows)} training rows, lr {self.lr}")

    def batches(self, ctx: Ctx):
        order = list(self.rows)
        random.Random(ctx.seed + ctx.epoch).shuffle(order)
        for i in range(0, len(order), ctx.group):
            batch = order[i : i + ctx.group]
            if batch:
                yield batch

    def train_step(self, ctx: Ctx, batch) -> float:
        total = 0.0
        grad_w = [0.0] * FEATURE_DIM
        grad_b = 0.0
        for features, label in batch:
            z = sum(w * f for w, f in zip(self.weights, features)) + self.bias
            p = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
            total += -(label * math.log(max(p, 1e-12)) + (1 - label) * math.log(max(1 - p, 1e-12)))
            err = p - label
            for j, f in enumerate(features):
                grad_w[j] += err * f
            grad_b += err
        n = len(batch)
        for j in range(FEATURE_DIM):
            self.weights[j] -= self.lr * grad_w[j] / n
        self.bias -= self.lr * grad_b / n
        return total / n

    def save(self, ctx: Ctx, path: Path) -> None:
        # Everything needed to continue. mdt restores this in a fresh process
        # and checks the next step number, so a partial save gets caught here
        # rather than at hour six of a real run.
        (path / "state.json").write_text(
            json.dumps({"weights": self.weights, "bias": self.bias, "lr": self.lr}),
            encoding="utf-8",
        )

    def load(self, ctx: Ctx, path: Path) -> None:
        state = json.loads((path / "state.json").read_text(encoding="utf-8"))
        self.weights = state["weights"]
        self.bias = state["bias"]
        self.lr = state.get("lr", self.lr)

    def evaluate(self, ctx: Ctx) -> dict:
        correct = 0
        for features, label in self.rows:
            z = sum(w * f for w, f in zip(self.weights, features)) + self.bias
            correct += int((z > 0) == (label > 0.5))
        return {"train_accuracy": round(correct / max(1, len(self.rows)), 4)}
