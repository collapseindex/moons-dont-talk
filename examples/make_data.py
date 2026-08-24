"""Write a small clean dataset next to examples/mdt.yaml."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))

from corpus import N_TRAIN, N_VAL, SEED, make_rows, write_jsonl  # noqa: E402

if __name__ == "__main__":
    write_jsonl(HERE / "data" / "train.jsonl", make_rows(N_TRAIN, SEED))
    write_jsonl(HERE / "data" / "val.jsonl", make_rows(N_VAL, SEED + 1))
    print(f"wrote {HERE / 'data'}")
