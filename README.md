# 🌙 moons-dont-talk

**Moons don't talk. Receipts do.**

<sub>v0.1.0 · Apache-2.0 · [what it found](FINDINGS.md) · [changelog](CHANGELOG.md) · [citation](CITATION.cff)</sub>

A training run is a launch. Almost nobody runs the preflight.

## What it found

The gate was built in a day and tested the same day on a live Hugging Face
`Trainer`, a rented T4, a rented A10G, and a 410m-parameter reproduction. Every
one of those found something, and **six of the first nine ledger entries are
against this tool**:

- an absurd learning rate did not produce NaN; it saturated the weights and the loss read exactly 0.0000, which the gate cleared ([D-001](FINDINGS.md#d-001), [O-001](FINDINGS.md#o-001))
- YAML read `1.0e9` as a string and a check crashed instead of judging ([D-002](FINDINGS.md#d-002))
- the disk check passed on **8 exabytes** of free space reported by a container overlay ([D-004](FINDINGS.md#d-004))
- the collapse floor was finer than `Trainer` can report; it logs loss to four decimals ([D-005](FINDINGS.md#d-005))
- a loss that exploded 250x while staying finite only earned the soft "did not improve" WARN ([D-006](FINDINGS.md#d-006))
- pythia at lr 5e-4, full fine-tune: 160m saturates to 0.0 on an A10G, 410m diverges to 2,211 on CPU with held-out loss 12,076 ([O-002](FINDINGS.md#o-002))

Each is one entry in **[FINDINGS.md](FINDINGS.md)** with the record and the
command that reproduces it.

| series | count | what it records |
|---|--:|---|
| **D** | 6 | defects in moons-dont-talk itself |
| **O** | 2 | observations about real training runs |
| **N** | 1 | negative results, recorded rather than dropped |

Every D entry is the same shape: a check passing on something it had not
verified. That is the failure class the whole tool exists to catch, and the
ledger says it caught it in itself first.

## What it is

`mdt` checks the job before the accelerators get it:

```
   plan  ──▶  canary  ──▶  checkpoint  ──▶  economics  ──▶  receipt
    │           │             │               │               │
  data,      real command,  write, exit,    projected      fingerprints of
  config,    N steps,       relaunch from   hours and $    data, config, code,
  machine    telemetry      it, resume      vs. limits     env; drift invalidates
```

One invariant runs under all of it: **nothing is verified because the trainer
said so.** The checkpoint is proven by restoring it in a fresh process. The
loss is read from telemetry the trainer emitted, not from a log it printed. The
receipt binds the verdict to hashes, and `mdt verify` recomputes them.

Thirty checks, each negative-tested to prove it fires, each reporting PASS,
WARN, FAIL, n/a, or UNAVAILABLE. Silence is never a pass; cost is **NOT
ESTIMATED** unless you gave a rate.

| phase | what goes wrong there |
|---|---|
| **your data** | val rows inside train, exact duplicates, blank and unlabeled rows, a class at 2%, rows past `max_seq_len` |
| **your config** | a checkpoint cadence longer than the run, no evaluation, a negative learning rate |
| **your machine** | an output dir you cannot write, no GPU when one is required, a model pinned to `main` |
| **your canary** | NaN, collapse to zero, a 250x explosion that stays finite, a trainer that stalls, crashes, or says nothing |
| **your checkpoint** | written but empty; restorable but resuming at the wrong step; corrupted on disk |
| **your budget** | projected hours or dollars past the limit you declared; a limit declared with no rate |
| **this tool** | see the D series: it has already been wrong six times, in writing |

## Install

```bash
pip install -e .            # from a checkout; PyYAML is the only dependency
pip install -e ".[hf]"      # plus torch and transformers for the Hugging Face adapter
```

Python 3.10+. No network calls, ever. Nothing leaves the machine.

## Quick start

```bash
python examples/make_data.py         # small synthetic dataset
mdt gate -c examples/mdt.yaml        # gate the toy job, about 5 s
mdt gate -c examples/mdt_hf.yaml     # gate a real Trainer job, about 40 s, CPU, no downloads
mdt verify examples/runs/toy/mdt/<stamp>_receipt_mdt_xxxxxx.json
```

What it prints (trimmed):

```
moons-dont-talk v0.1.0
[plan]
  PASS  data-train-val-overlap       train/val overlap: 0.00% (0 of 60 distinct val rows; limit 0.0%)
  PASS  config-checkpoint-cadence    10 checkpoints over the run (every 200 steps)
  n/a   env-gpu-visible              no GPU visible (not required; CPU job)
[canary]
  PASS  canary-finite-loss           all 20 losses finite (first 0.6931, last 0.5965)
  PASS  canary-loss-collapse         loss stayed above 1e-04 (min 0.5965)
  PASS  canary-loss-divergence       loss peaked at 1.0x its opening level (limit 10x)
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

## Commands

| command | what it does | exit code |
|---|---|---|
| `mdt init [path]` | write a starter `mdt.yaml` | 0; 2 if it exists |
| `mdt plan` | static checks only: data, config, environment | 0 pass/warn, 1 fail |
| `mdt gate` | plan + canary + checkpoint proof + economics + receipt | 0 pass/warn, 1 fail |
| `mdt canary` | alias for `gate`; the canary is the gate | same |
| `mdt verify <receipt>` | re-check a receipt against current data, config, code, environment | 0 VALID, 1 STALE, 2 INVALID or TAMPERED |

All take `-c/--config` and `--json`. `gate` also takes `--no-canary` and
`--no-receipt`. Outputs land in `<output_dir>/mdt/` with timestamped names
(`YYYYMMDD_HHMMSS_receipt_mdt_xxxxxx.json`, `..._canary_a.jsonl`,
`..._canary_b.jsonl`). If the output dir cannot be created they go to `.mdt/`
beside the config, so the FAIL still has a receipt.

## Wiring a trainer: the protocol

`mdt` never guesses what a trainer is doing. It sets five variables before
launching `train.command`:

| variable | meaning |
|---|---|
| `MDT_TELEMETRY` | JSONL file to append events to |
| `MDT_MAX_STEPS` | stop after this absolute step |
| `MDT_CHECKPOINT_DIR` | where to write checkpoints |
| `MDT_CHECKPOINT_EVERY` | checkpoint every N steps (`0` = never) |
| `MDT_RESUME_FROM` | checkpoint to restore before training (empty = fresh) |

and the trainer appends one JSON object per line:

```json
{"event": "start", "step": 0, "resumed_from_step": null}
{"event": "step", "step": 1, "loss": 0.69, "step_time_s": 0.41, "loader_wait_s": 0.02, "mem_peak_mb": 11820, "loss_resolution": 0.0001}
{"event": "checkpoint", "step": 10, "path": "runs/x/mdt/canary/ckpt/step-10"}
{"event": "end", "status": "ok", "message": null}
```

`TrainerDirectives.from_env()` and `TelemetryWriter` in
[protocol.py](src/moons_dont_talk/protocol.py) make it ten lines. The complete
reference implementation is the pure-Python
[toy trainer](src/moons_dont_talk/adapters/toy_trainer.py), which is also why
the whole planted-defect corpus runs on CPU in about a minute.

**Hugging Face `Trainer`**, live-tested on CPU, a T4, and an A10G
([examples/hf_train.py](examples/hf_train.py)):

```python
from moons_dont_talk.adapters.hf import apply_directives, MDTCallback

args = TrainingArguments(...)
resume = apply_directives(args)                 # honors MDT_* when mdt is driving; no-op otherwise
trainer = Trainer(..., args=args, callbacks=[MDTCallback()])
trainer.train(resume_from_checkpoint=resume)
```

## On a rented GPU

The gate runs unchanged inside a Modal container
([examples/modal_gate.py](examples/modal_gate.py)); run it from the repo root:

```bash
modal profile activate <profile>
modal run examples/modal_gate.py                                  # tiny random GPT-2 on a T4
modal run examples/modal_gate.py --model EleutherAI/pythia-160m --gpu A10G
```

`env-gpu-visible` and `canary-memory` report real numbers there and the
receipt is saved back to `examples/runs/modal/`. What leaves your machine: the
package, `examples/`, and the generated synthetic data. This is opt-in by
construction; `mdt` itself never talks to the network.

## Checks

| check | phase | fires when |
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
| env-disk-free | plan | free space under `min_free_disk_gb`; UNAVAILABLE above 1 PB reported ([D-004](FINDINGS.md#d-004)) |
| env-gpu-visible | plan | FAIL only with `require_gpu`; otherwise n/a or UNAVAILABLE |
| env-model-revision-pinned | plan | WARN on floating refs; FAIL with `require_pinned_revision` |
| canary-exit | canary | non-zero exit, timeout, or error end event |
| canary-telemetry | canary | no step events: the trainer does not speak the protocol |
| canary-progress | canary | fewer steps than the canary target |
| canary-finite-loss | canary | any NaN or inf loss |
| canary-loss-collapse | canary | WARN when loss reaches the collapse floor, 1e-4 or the trainer's reported resolution ([D-001](FINDINGS.md#d-001), [D-005](FINDINGS.md#d-005)) |
| canary-loss-divergence | canary | FAIL when loss rises past `max_loss_blowup_factor` (10x) its opening level ([D-006](FINDINGS.md#d-006)) |
| canary-loss-trend | canary | WARN when loss did not fall across the canary |
| canary-step-time | canary | WARN when step-time CV exceeds `step_time_cv_warn`; n/a below 50 ms/step |
| canary-loader-wait | canary | WARN when data loading exceeds `loader_wait_warn_share` of step time |
| canary-memory | canary | reports peak memory; UNAVAILABLE if the trainer has none |
| checkpoint-write | checkpoint | no checkpoint event, missing file, or empty file |
| checkpoint-restore | checkpoint | fresh process could not restore, or did not say it did |
| checkpoint-resume | checkpoint | first step after restore is not checkpoint step + 1 |
| econ-runtime | economics | projection exceeds `max_hours` |
| econ-cost | economics | projection exceeds `max_cost_usd`; FAIL if a limit is declared with no rate |

Every threshold lives in one place, [config.py](src/moons_dont_talk/config.py),
and `mdt init` writes a commented template covering all of them.

## Receipts

A receipt is JSON: the verdict, every finding, coverage, the canary summary,
the economics projection, a snapshot of the config, and fingerprints: SHA-256
of each data file, a canonical hash of the config, git HEAD plus a hash of the
dirty diff (or the script hash without git), and a hash of the installed Python
distributions. The receipt's own hash is its id.

`mdt verify` recomputes everything:

| status | meaning |
|---|---|
| **VALID** | nothing bound has changed |
| **STALE** | only the Python environment changed |
| **INVALID** | data, config, or code changed; config drift is reported field by field |
| **TAMPERED** | the receipt body no longer matches its hash |

## Before you trust it

**The corpus is self-planted.** `python -m pytest` runs
[tests/corpus.py](tests/corpus.py): 22 jobs with exactly one thing wrong each,
plus a clean control, and reports **defect recall** (22 of 22) and **false
blocks** (0 of 1) as separate numbers, because "we catch everything" and "we
block nothing good" are different claims. Those defects were planted by the
same hands that wrote the checks, so recall says nothing about failures nobody
here imagined. The live tests are the counterweight: four of the six D entries
came from running the gate on ground it was not written for.

**A canary is a canary.** Twenty steps say the recipe starts, checkpoints,
restores, and does not explode. They do not say it converges, and a run that
fails at step 40,000 passes every check here. Timing and cost projections are
only meaningful on the hardware that will run the job.

**Approximations are labeled.** Sequence length is words times 1.3 until a
tokenizer is wired in. Peak memory and loader wait are whatever the trainer
reports, and the finding says UNAVAILABLE when it reports nothing. Multi-device
jobs are **not tested**.

**Environment variables pass through to your trainer unchanged** (it may need
its own tokens) and are never written to telemetry or receipts. Receipts hold
paths, hashes, and config values; treat them like logs.

## Docs

- **[FINDINGS.md](FINDINGS.md)**: what it found, in real training runs and in itself; permanent ids, nothing deleted
- **[CHANGELOG.md](CHANGELOG.md)**: every release
- **[examples/](examples/)**: the toy job, the live `Trainer` job, the Modal GPU job
- **[src/moons_dont_talk/protocol.py](src/moons_dont_talk/protocol.py)**: the whole trainer contract in one docstring

## Lineage

Sibling of [dinostomp](https://github.com/collapseindex/dinostomp) (dataset
and eval validity). Same method: negative-tested checks, honest coverage, a
public ledger of the tool's own defects. Different cargo: dinostomp inspects
what goes on the pallet, moons-dont-talk inspects the truck before it leaves.

## Citing, contributing, license

`CITATION.cff` carries the citation metadata; when citing a result, quote the
receipt id with the version. The entry fee for a new check is a planted defect
in the corpus that proves it fires, plus the clean control still passing.
[Apache-2.0](LICENSE).

<sub>Built by one person, unfunded. If it caught something before your GPUs
did, a bug report is worth more than money and is always free.</sub>
