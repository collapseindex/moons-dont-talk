# Changelog

### v0.1.0 (2026-08-24)

First cut. Renamed from the Moonwatch PRD (docs/PRD_v0_moonwatch_original.md).

- `mdt init | plan | gate | canary | verify` CLI, exit codes documented.
- Framework-agnostic telemetry protocol (five env vars in, JSONL events out).
- Static checks: data (presence, malformed rows, duplicates, train/val overlap,
  label balance, sequence length), config (max_steps, effective batch,
  checkpoint and eval cadence, learning rate), environment (output dir
  writable, disk free, GPU visible, model revision pinned).
- Canary: launch, exit, telemetry, progress, finite loss, loss trend, step-time
  stability, loader wait, peak memory.
- Checkpoint proof: write, restore in a fresh process, resume at the next step.
- Economics: projected runtime and cost against declared limits; cost is
  NOT ESTIMATED when no rate is given.
- Receipts with data/config/code/env fingerprints; `verify` reports VALID,
  STALE, INVALID (with field-level config diff), or TAMPERED.
- Pure-Python toy trainer as the reference protocol implementation.
- Planted-defect corpus: 22 planted cases plus a clean control, all CPU.
- Hugging Face Trainer adapter, live-tested on a tiny offline GPT-2
  (examples/hf_train.py). That test produced FINDINGS D-001 to D-003:
  `canary-loss-collapse` check, numeric config coercion, loss/step alignment.
- `canary-loss-divergence` (D-006) after a pythia-410m reproduction diverged
  250x while finite; `env-disk-free` reports UNAVAILABLE on implausible
  container free space (D-004); protocol `loss_resolution` field (D-005).
- Modal GPU example (examples/modal_gate.py), run on a T4 and an A10G.
- FINDINGS.md ledger in three series (D, O, N), CITATION.cff.
