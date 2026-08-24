# moons-dont-talk

**v0.1.0** · Apache-2.0 · Python 3.10+

Preflight gate for ML training runs. **Moons don't talk. Receipts do.**

## Overview

Training runs fail for stupid reasons: a checkpoint that was never restorable,
a validation set that leaked into train, a config that never checkpoints, a
learning rate that produces NaN at step 3, an output directory nobody can
write to. Each one is found hours (and dollars) into the run.

`mdt` checks the job before the GPUs get it. It reads the data, the config,
and the machine; runs a short **canary** of the real training command; proves
the checkpoint by **restoring it in a fresh process**; projects runtime and
cost; and writes a **receipt** that binds the verdict to fingerprints of the
data, config, code, and environment. Change any of them and `mdt verify` says
the verdict no longer applies, and which field moved.

Every check is negative-tested: it ships only after it has been shown to fire
on a planted defect, and the clean control has to pass with nothing raised.
The whole corpus runs on CPU in under a minute.

## Features

- **One command**: `mdt gate` = plan + canary + checkpoint proof + economics + receipt.
- **Framework-agnostic protocol**: five environment variables in, JSON lines out.
  Anything that can honor them can be gated. A pure-Python reference trainer is included.
- **Checkpoint proof, not checkpoint hope**: write, exit, relaunch from the
  checkpoint, confirm the next step is the next step.
- **Honest coverage**: every check reports PASS, WARN, FAIL, n/a, or UNAVAILABLE.
  Silence is never a pass. Cost is **NOT ESTIMATED** unless you give a rate.
- **Receipts with drift invalidation**: VALID / STALE / INVALID (with field-level
  config diff) / TAMPERED.
- **Local-first**: no network, no telemetry leaves the machine, nothing from your
  environment variables is written anywhere.
- **Zero heavy dependencies**: PyYAML only. Torch and transformers are optional extras
  for the Hugging Face adapter.

## Installation

```bash
pip install -e .          # from a checkout
pip install -e ".[hf]"    # plus the Hugging Face adapter
```

## Quick Start

```bash
python examples/make_data.py      # small synthetic dataset
mdt gate -c examples/mdt.yaml     # gate the example job
mdt verify examples/runs/toy/mdt/<stamp>_receipt_mdt_xxxxxx.json
```

What it prints (trimmed):

```
moons-dont-talk v0.1.0
[plan]
  PASS  data-train-val-overlap       train/val overlap: 0.00% (0 of 60 distinct val rows; limit 0.0%)
  PASS  config-checkpoint-cadence    10 checkpoints over the run (every 200 steps)
  PASS  env-output-dir-writable      output_dir writable: .../examples/runs/toy
  n/a   env-gpu-visible              no GPU visible (not required; CPU job)
[canary]
  PASS  canary-finite-loss           all 20 losses finite (first 0.6931, last 0.5965)
  PASS  canary-loss-trend            loss moved 0.6845 -> 0.5971 over the canary
  UNAV  canary-memory                trainer did not report peak memory
[checkpoint]
  PASS  checkpoint-write             checkpoint at step 20 (1,490 bytes)
  PASS  checkpoint-restore           fresh process restored from the step-20 checkpoint
  PASS  checkpoint-resume            resumed at step 21 and reached step 25
[economics]
  PASS  econ-cost                    projected $0.00 (0.00 h x $2.5/h x 1 device(s))
coverage: 30 checks, 26 applicable: 26 pass, 0 warn, 0 fail; 3 n/a, 1 unavailable
receipt: mdt_8261c5 -> .../runs/toy/mdt/20260824_072204_receipt_mdt_8261c5.json
verdict: PASS: cleared to launch.
```

Edit one number in the config and verify again:

```
receipt mdt_8261c5: INVALID
  - config changed: requirements.max_hours: 2 -> 3
the verdict no longer applies. Re-run the gate.
```

## Usage

| Command | What it does | Exit code |
|---|---|---|
| `mdt init [path]` | write a starter `mdt.yaml` | 0, 2 if it exists |
| `mdt plan` | static checks only: data, config, environment | 0 pass/warn, 1 fail |
| `mdt gate` | plan + canary + checkpoint proof + economics + receipt | 0 pass/warn, 1 fail |
| `mdt canary` | alias for `gate` (the canary is the gate) | same |
| `mdt verify <receipt>` | re-check a receipt against current data/config/code/env | 0 VALID, 1 STALE, 2 INVALID or TAMPERED |

All commands take `-c/--config` and `--json`. `gate` also takes `--no-canary`
and `--no-receipt`. Outputs land in `<output_dir>/mdt/` with timestamped
filenames (`YYYYMMDD_HHMMSS_receipt_mdt_xxxxxx.json`, `..._canary_a.jsonl`,
`..._canary_b.jsonl`). If the output dir cannot be created, they go to
`.mdt/` next to the config so the FAIL still has a receipt.

### Wiring a trainer: the protocol

`mdt` sets these before launching `train.command`:

| Variable | Meaning |
|---|---|
| `MDT_TELEMETRY` | JSONL file to append events to |
| `MDT_MAX_STEPS` | stop after this absolute step |
| `MDT_CHECKPOINT_DIR` | where to write checkpoints |
| `MDT_CHECKPOINT_EVERY` | checkpoint every N steps (`0` = never) |
| `MDT_RESUME_FROM` | checkpoint path to restore before training (empty = fresh) |

The trainer appends one JSON object per line:

```json
{"event": "start", "step": 0, "resumed_from_step": null}
{"event": "step", "step": 1, "loss": 0.69, "step_time_s": 0.41, "loader_wait_s": 0.02, "mem_peak_mb": 11820}
{"event": "checkpoint", "step": 10, "path": "runs/x/mdt/canary/ckpt/step-10"}
{"event": "end", "status": "ok", "message": null}
```

Use `moons_dont_talk.protocol.TrainerDirectives.from_env()` and
`TelemetryWriter` and it is ten lines. The complete reference implementation is
[src/moons_dont_talk/adapters/toy_trainer.py](src/moons_dont_talk/adapters/toy_trainer.py).

Hugging Face `Trainer` (live-tested against a tiny offline GPT-2 on CPU; see
`examples/hf_train.py` and `examples/mdt_hf.yaml`, `mdt gate -c examples/mdt_hf.yaml`
runs it in about 40 seconds with no downloads):

```python
from moons_dont_talk.adapters.hf import apply_directives, MDTCallback

args = TrainingArguments(...)
resume = apply_directives(args)
trainer = Trainer(..., args=args, callbacks=[MDTCallback()])
trainer.train(resume_from_checkpoint=resume)
```

### On a rented GPU (Modal)

The gate is substrate-agnostic, so it runs unchanged inside a Modal container:

```bash
modal profile activate <profile>
modal run examples/modal_gate.py                  # tiny random GPT-2 on a T4
modal run examples/modal_gate.py --model EleutherAI/pythia-160m --gpu A10G
```

`env-gpu-visible` and `canary-memory` report real numbers there, and the
receipt is saved back to `examples/runs/modal/`. What leaves your machine: the
package, `examples/`, and the generated example data. Cost: a few minutes of
T4 at Modal's list price. This is opt-in by construction; nothing in `mdt`
itself ever talks to the network.

## Configuration

`mdt init` writes a commented template. Sections: `train` (command, max_steps,
batch, grad_accum, num_devices, checkpoint_every, eval_every, learning_rate,
max_seq_len, output_dir), `data` (train, val, text_field, label_field),
`model` (name, revision, tokenizer_revision), `canary` (steps, checkpoint_every,
resume_steps, timeout_s), `requirements` (every threshold below), `economics`
(gpu_hourly_usd). `{python}` in the command expands to the interpreter running mdt.

All defaults live in one place: [src/moons_dont_talk/config.py](src/moons_dont_talk/config.py).

## Checks

| Check | Phase | Fires when |
|---|---|---|
| data-train-present | plan | train split missing, unreadable, or empty |
| data-val-present | plan | val configured but missing or empty |
| data-malformed-rows | plan | blank, invalid, empty-text, or unlabeled rows above `max_malformed_pct` |
| data-duplicates | plan | exact duplicates above `max_duplicate_pct` |
| data-train-val-overlap | plan | val rows present in train above `max_train_val_overlap_pct` |
| data-label-balance | plan | WARN when the smallest class is below `min_class_share_pct` |
| data-seq-length | plan | rows over `max_seq_len` (approximate tokens; the finding says so) |
| config-max-steps | plan | non-positive; UNAVAILABLE if unset |
| config-effective-batch | plan | non-positive factors; reports the effective batch |
| config-checkpoint-cadence | plan | no checkpoint would ever be written |
| config-eval-cadence | plan | WARN when no evaluation would run |
| config-learning-rate | plan | non-positive; WARN above `max_learning_rate_warn` |
| env-output-dir-writable | plan | output dir cannot be created or written |
| env-disk-free | plan | free space under `min_free_disk_gb` |
| env-gpu-visible | plan | FAIL only with `require_gpu`; otherwise n/a or UNAVAILABLE |
| env-model-revision-pinned | plan | WARN on floating refs; FAIL with `require_pinned_revision` |
| canary-exit | canary | non-zero exit, timeout, or error end event |
| canary-telemetry | canary | no step events (trainer does not speak the protocol) |
| canary-progress | canary | fewer steps than the canary target |
| canary-finite-loss | canary | any NaN/inf loss |
| canary-loss-collapse | canary | WARN when loss hits zero during the canary (saturation or leakage; see FINDINGS F-001) |
| canary-loss-divergence | canary | FAIL when loss rises past `max_loss_blowup_factor` (10x) its opening level while finite (FINDINGS F-006) |
| canary-loss-trend | canary | WARN when loss did not fall across the canary |
| canary-step-time | canary | WARN when step-time CV exceeds `step_time_cv_warn` (n/a below 50 ms/step) |
| canary-loader-wait | canary | WARN when data loading exceeds `loader_wait_warn_share` of step time |
| canary-memory | canary | reports peak memory; UNAVAILABLE if the trainer has none |
| checkpoint-write | checkpoint | no checkpoint event, missing file, or empty file |
| checkpoint-restore | checkpoint | fresh process could not restore, or did not say it did |
| checkpoint-resume | checkpoint | first step after restore is not checkpoint step + 1 |
| econ-runtime | economics | projection exceeds `max_hours` |
| econ-cost | economics | projection exceeds `max_cost_usd`; FAIL if a limit is declared with no rate |

## Receipts

A receipt is JSON with the verdict, every finding, coverage, the canary
summary, the economics projection, a snapshot of the config, and
fingerprints: SHA-256 of each data file, canonical hash of the config,
git HEAD plus a hash of the dirty diff (or the script hash without git), and a
hash of the installed Python distributions. The receipt's own hash is its ID.

`mdt verify` recomputes everything:

- **VALID**: nothing bound has changed.
- **STALE**: only the Python environment changed.
- **INVALID**: data, config, or code changed. Config drift is reported field by field.
- **TAMPERED**: the receipt body no longer matches its hash.

## Validation

`python -m pytest` runs the planted-defect corpus in
[tests/corpus.py](tests/corpus.py): 22 jobs with exactly one thing wrong each,
plus a clean control. The suite reports **defect recall** (planted defects
caught by the named check) and **false blocks** (FAIL or WARN on the clean
control) separately, because "we catch everything" and "we block nothing good"
are different claims. Current: recall 22/22, false blocks 0/1.

What the tool got wrong and what changed because of it lives in
[FINDINGS.md](FINDINGS.md). Two live Trainer tests and two Modal GPU runs produced the first six entries.

## Security and privacy

- No network calls, ever. Nothing is uploaded.
- Environment variables are passed through to your trainer unchanged (it may
  need its own tokens) and are never written to telemetry or receipts.
- Receipts contain paths, hashes, and config values. Treat them like logs.
- Subprocesses run under `canary.timeout_s`; data files are streamed, not slurped.

## Roadmap

- Add the live HF job to the automated corpus (today it is a manual example; ~40 s).
- Tokenizer-aware sequence-length check when a tokenizer is configured.
- Signed receipts and a receipt registry (the control plane; not in the OSS core).
- Multi-device canary (reported as **not tested** today).

## Changelog

See [CHANGELOG.md](CHANGELOG.md).

## License

Apache-2.0. See [LICENSE](LICENSE).

## Lineage

Sibling of [dinostomp](https://github.com/collapseindex/dinostomp) (dataset and
eval validity). Same method: negative-tested checks, honest coverage, a public
defect ledger. Different cargo: dinostomp inspects what goes on the pallet,
moons-dont-talk inspects the truck before it leaves. The original PRD, written
under the working name Moonwatch, is in
[docs/PRD_v0_moonwatch_original.md](docs/PRD_v0_moonwatch_original.md).
